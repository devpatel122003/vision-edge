"""VisionEdge inspection viewer (Streamlit).

    python inspect_cpu.py && python -m streamlit run viewer.py

Uses the same ``visionedge.inference.Engine`` as the CLI and the API. Uploaded
images are decoded in memory and never written to disk. Review notes live in
the browser session only until you download the report.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st

from visionedge import bundle, data, imageio, pipeline, render, synthetic
from visionedge.inference import Engine

ART = Path(os.environ.get("VISIONEDGE_ARTIFACTS", "artifacts"))
SOURCES = {
    "Synthetic v1 (original experiment)": Path("synthetic"),
    "Synthetic v2 (harder: position, rotation, lighting)": ART / "synthetic-v2",
    "Local folder (MVTec AD layout)": None,
    "Upload images": None,
}

st.set_page_config(page_title="VisionEdge inspection", layout="wide")


# ---------------------------------------------------------------- loading
def find_bundles() -> list[Path]:
    found = sorted(ART.glob("*.npz")) + sorted(Path(".").glob("*.npz"))
    out = []
    for p in found:
        try:
            bundle.read_meta(p)
            out.append(p)
        except Exception:  # not a bundle; ignore
            continue
    return out


@st.cache_resource(show_spinner="Loading model...")
def load_engine(path: str, mtime: float, weights: str | None) -> Engine:
    return Engine(Path(path), weights=weights or None)


@st.cache_data(show_spinner=False)
def bundle_meta(path: str, mtime: float) -> dict:
    return bundle.read_meta(Path(path))


@st.cache_data(show_spinner="Reading dataset...")
def load_dataset(root: str, legacy: bool, mtime: float) -> data.Dataset:
    return data.load_folder(Path(root), split_policy="legacy-v1" if legacy else "hash", n_val=None)


def mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def get_engine(path: Path, weights: str) -> Engine | None:
    try:
        return load_engine(str(path), mtime(path), weights)
    except Exception as exc:  # show the failure and let the user fix inputs, then retry
        st.error(f"Could not load {path.name}: {exc}")
        if st.button("Retry loading", key=f"retry-{path}"):
            load_engine.clear()
            st.rerun()
        return None


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Setup")
bundles = find_bundles()
if not bundles:
    st.title("VisionEdge inspection")
    st.warning("No model bundles found in ./artifacts.")
    st.markdown("Create the baseline bundle and synthetic data first, then reload this page:")
    st.code("python inspect_cpu.py", language="bash")
    st.stop()

labels = {}
for p in bundles:
    m = bundle_meta(str(p), mtime(p))
    labels[f"{p.name} · {m['kind']} · threshold {m['threshold']:.4g}"] = p
choices = list(labels)
# Default comparison: the pixel baseline (A) against the first learned detector (B).
kinds = {c: bundle_meta(str(labels[c]), mtime(labels[c]))["kind"] for c in choices}
default_a = next((i for i, c in enumerate(choices) if kinds[c] == "pixel"), 0)
default_b = [c for c in choices if kinds[c] != "pixel" and c != choices[default_a]][:1]
model_a = st.sidebar.selectbox("Model A", choices, index=default_a, help="The detector shown on the left.")
model_b = st.sidebar.selectbox(
    "Model B (compare)", ["(none)"] + choices, index=(choices.index(default_b[0]) + 1) if default_b else 0
)
needs_weights = any(
    bundle_meta(str(labels[c]), mtime(labels[c])).get("backbone")
    and not (bundle_meta(str(labels[c]), mtime(labels[c]))["backbone"] or {}).get("smoke_test_only")
    for c in [model_a, model_b]
    if c in labels
)
weights = ""
if needs_weights:
    default_w = os.environ.get("VISIONEDGE_WEIGHTS", "resnet18-f37072fd.pth")
    weights = st.sidebar.text_input(
        "Backbone weights path", default_w, help="torchvision resnet18-f37072fd.pth, kept outside the repository"
    )

source = st.sidebar.radio("Samples", list(SOURCES))
folder = SOURCES[source]
if source.startswith("Local folder"):
    folder_txt = st.sidebar.text_input("Category folder", placeholder="/data/mvtec_ad/bottle")
    folder = Path(folder_txt) if folder_txt else None

st.sidebar.header("Display")
scale_k = st.sidebar.slider(
    "Colour scale maximum (× frozen threshold)",
    1.0,
    5.0,
    2.0,
    0.5,
    help="Heatmap colours run from 0 to this value; the same scale is used in every panel.",
)
zoom_f = st.sidebar.slider("Zoom", 1.0, 8.0, 1.0, 0.5, help="Applied identically to all panels.")
zx = st.sidebar.slider("Zoom centre x", 0.0, 1.0, 0.5, 0.05, disabled=zoom_f == 1)
zy = st.sidebar.slider("Zoom centre y", 0.0, 1.0, 0.5, 0.05, disabled=zoom_f == 1)

st.sidebar.header("Threshold")
override_on = st.sidebar.checkbox(
    "Temporary override (this session only)",
    value=False,
    help="Does not change the bundle or the evaluation threshold.",
)
override_k = st.sidebar.slider("Override = frozen threshold ×", 0.5, 2.0, 1.0, 0.05, disabled=not override_on)

engines: dict[str, Engine] = {}
for key in [model_a] + ([model_b] if model_b != "(none)" and model_b != model_a else []):
    eng = get_engine(labels[key], weights)
    if eng is not None:
        engines[key] = eng
if not engines:
    st.stop()


# ---------------------------------------------------------------- samples
def dataset_or_none() -> data.Dataset | None:
    if folder is None:
        return None
    if not folder.is_dir():
        return None
    legacy = folder == Path("synthetic")
    return load_dataset(str(folder), legacy, mtime(folder / "test"))


ds = None
uploads: list[tuple[str, bytes]] = []
if source == "Upload images":
    files = st.sidebar.file_uploader(
        "PNG or JPEG",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="Processed in memory; nothing is saved.",
    )
    uploads = [(f.name, f.getvalue()) for f in files or []]
else:
    ds = dataset_or_none()
    if ds is None:
        st.title("VisionEdge inspection")
        if folder is None:
            st.info("Enter a local category folder in the sidebar (train/good, test/<defect>, ground_truth/<defect>).")
        else:
            st.warning(f"No samples at {folder}.")
            if folder == Path("synthetic"):
                st.code("python inspect_cpu.py", language="bash")
            if folder.parent == ART and st.button("Generate synthetic v2 now (about 2 s)"):
                with st.spinner("Generating..."):
                    synthetic.generate_v2(folder)
                st.rerun()
        st.stop()


def thr(eng: Engine) -> tuple[float, float | None]:
    return eng.threshold, (eng.threshold * override_k if override_on else None)


def verdict(score: float, t: float) -> str:
    return "FLAGGED for review" if score > t else "pass"


def panels(eng: Engine, x: np.ndarray, m: np.ndarray, mask: np.ndarray | None, has_gt: bool | None):
    vmax = eng.threshold * scale_k
    z = lambda im: render.zoom(im, zoom_f, zx, zy, out_size=256)  # noqa: E731
    imgs = [
        z(render.to_u8(x)),
        z(render.colorize(m, vmax)),
        z(render.mask_rgb(mask, eng.size)),
        z(render.outline(render.overlay(x, m, vmax), mask)),
    ]
    gt_caption = (
        "Ground truth mask"
        if mask is not None
        else "No mask: normal image"
        if has_gt is False
        else "Ground truth unavailable"
    )
    cols = st.columns(4)
    for c, im, cap in zip(cols, imgs, ["Original", "Heatmap", gt_caption, "Overlay (cyan = mask outline)"]):
        c.image(im, caption=cap, width="stretch")
    st.image(
        render.colorbar(vmax, eng.threshold),
        width="stretch",
        caption=f"Colour scale 0 to {vmax:.4g}; white tick = frozen threshold {eng.threshold:.4g}",
    )


def describe_score(eng: Engine, score: float):
    frozen, over = thr(eng)
    text = f"**Score {score:.4g}** · frozen threshold {frozen:.4g} → **{verdict(score, frozen)}**"
    if over is not None:
        text += f"  \nTemporary override {over:.4g} → {verdict(score, over)} *(not saved, not used in evaluation)*"
    st.markdown(text)


def sample_label(s: data.Sample) -> str:
    gt = "mask available" if s.mask else ("normal" if s.label == 0 else "no mask")
    return f"{s.id.split('/', 1)[-1]} ({'anomalous' if s.label else 'normal'}, {gt})"


def run_one(eng: Engine, s: data.Sample):
    r = eng.run_paths([s.abspath(ds.root)])
    mask = imageio.read_mask(s.maskpath(ds.root), eng.size) if s.mask else None
    return r, mask


# ---------------------------------------------------------------- page
st.title("VisionEdge inspection")
st.caption(
    "Anomaly heatmaps from simple and learned detectors on CPU. Synthetic samples are generated; "
    "results here are not an industrial approval or a real-world accuracy claim."
)
tabs = st.tabs(["Showcase", "Inspect", "Evaluation", "Review & report"])

with tabs[0]:
    if ds is None or ds.source != "synthetic-v1":
        st.info("The showcase uses the synthetic v1 set. Choose 'Synthetic v1' in the sidebar.")
    else:
        test = {s.id.split("/", 1)[-1]: s for s in ds.split("test")}
        story = [
            (
                "1 · A scratch",
                "test/scratch/0",
                "A bright scratch on the part. Both detectors should light up along the line.",
            ),
            (
                "2 · A lighting change on a good part",
                "test/good/0",
                "This part is normal but the whole image is 12 grey levels brighter. "
                "The pixel baseline compares raw intensities with a mean image, so it flags it.",
            ),
        ]
        for title, key, note in story:
            st.subheader(title)
            st.write(note)
            s = test.get(key)
            if s is None:
                st.warning(f"{key} is missing; regenerate with python inspect_cpu.py")
                continue
            for name, eng in engines.items():
                st.markdown(f"*{bundle_meta(str(labels[name]), mtime(labels[name]))['kind']}*")
                r, mask = run_one(eng, s)
                describe_score(eng, float(r.scores[0]))
                panels(eng, r.inputs[0], r.maps[0], mask, bool(s.label))
        if len(engines) < 2:
            st.info(
                "Add a learned detector for the side-by-side comparison: "
                "python inspect_cpu.py --weights /path/to/resnet18-f37072fd.pth"
            )

with tabs[1]:
    if uploads:
        names = [n for n, _ in uploads]
        pick = st.selectbox("Uploaded image", names)
        blob = dict(uploads)[pick]
        for name, eng in engines.items():
            st.markdown(f"**{bundle_meta(str(labels[name]), mtime(labels[name]))['kind']}**")
            try:
                r = eng.run_bytes([blob])
            except imageio.ImageError as exc:
                st.error(f"{pick}: {exc}")
                continue
            describe_score(eng, float(r.scores[0]))
            panels(eng, r.inputs[0], r.maps[0], None, None)
    elif source == "Upload images":
        st.info("Upload one or more PNG or JPEG images in the sidebar. Nothing is saved.")
    else:
        test = ds.split("test")
        pick = st.selectbox("Test sample", range(len(test)), format_func=lambda i: sample_label(test[i]))
        s = test[pick]
        for name, eng in engines.items():
            st.markdown(f"**{bundle_meta(str(labels[name]), mtime(labels[name]))['kind']}**")
            r, mask = run_one(eng, s)
            describe_score(eng, float(r.scores[0]))
            st.caption(
                f"Processing time {sum(r.timings.values()):.1f} ms "
                f"({', '.join(f'{k} {v:.1f}' for k, v in r.timings.items())})"
            )
            panels(eng, r.inputs[0], r.maps[0], mask, bool(s.label))


@st.cache_data(show_spinner="Evaluating the test split...")
def evaluate_cached(bundle_path: str, bmtime: float, root: str, version: str, legacy: bool, weights: str) -> dict:
    eng = load_engine(bundle_path, bmtime, weights)
    dset = load_dataset(root, legacy, mtime(Path(root) / "test"))
    row = pipeline.evaluate(eng, dset, batch=8, n_boot=500, keep_maps=True)
    return row


def fmt(v, reason=None):
    if v is None:
        return f"undefined ({reason})" if reason else "undefined"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


with tabs[2]:
    if ds is None:
        st.info("Evaluation needs a dataset with a test split (not uploads).")
    else:
        st.write(
            f"Dataset **{ds.name}** ({ds.source}), version `{ds.version}`: "
            f"{len(ds.split('test'))} test images. Thresholds are the frozen values from each bundle."
        )
        if st.button("Run evaluation", type="primary") or st.session_state.get("evaluated"):
            st.session_state["evaluated"] = True
            results = {}
            for name in engines:
                p = labels[name]
                try:
                    results[name] = evaluate_cached(
                        str(p), mtime(p), str(ds.root), ds.version, ds.source == "synthetic-v1", weights
                    )
                except Exception as exc:
                    st.error(f"Evaluation failed for {p.name}: {exc}")
            st.session_state["eval_results"] = {
                k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()
            }
            rows = []
            for r in results.values():
                ci = r["bootstrap"] or {}
                auc_ci = ci.get("image_auroc")
                rows.append(
                    {
                        "model": r["detector"],
                        "threshold (frozen)": f"{r['threshold']:.4g}",
                        "image AUROC": fmt(r["image_auroc"], r["image_auroc_undefined"]),
                        "AUROC 95% CI": f"{auc_ci['low']:.3f}–{auc_ci['high']:.3f}" if auc_ci else "undefined",
                        "pixel AUROC": fmt(r["pixel_auroc"], r["pixel_auroc_undefined"]),
                        "precision": fmt(r["precision"], "no images flagged"),
                        "recall": fmt(r["recall"], "no anomalous images"),
                        "false rejection rate": fmt(r["false_rejection_rate"], "no normal images"),
                        "TP / FP / TN / FN": f"{r['tp']} / {r['fp']} / {r['tn']} / {r['fn']}",
                    }
                )
            st.dataframe(rows, hide_index=True)
            if override_on:
                st.markdown("**Temporary override** (not the evaluation result):")
                from visionedge import metrics as _m

                orows = []
                for r in results.values():
                    t2 = r["threshold"] * override_k
                    labels_y = [s.label for s in ds.split("test")]
                    c = _m.classification(labels_y, r["_scores"], t2)
                    orows.append(
                        {
                            "model": r["detector"],
                            "override threshold": f"{t2:.4g}",
                            "TP / FP / TN / FN": f"{c['tp']} / {c['fp']} / {c['tn']} / {c['fn']}",
                        }
                    )
                st.dataframe(orows, hide_index=True)
            st.subheader("Failure analysis by defect type")
            for r in results.values():
                st.markdown(f"*{r['detector']}*")
                st.dataframe(
                    [
                        {
                            "defect": d,
                            "images": v["n"],
                            "flagged": v["flagged"],
                            "missed" if d != "good" else "false alarms": (v["n"] - v["flagged"])
                            if d != "good"
                            else v["flagged"],
                        }
                        for d, v in r["per_defect"].items()
                    ],
                    hide_index=True,
                )
            st.subheader("False-positive gallery (normal images flagged at the frozen threshold)")
            by_id = {s.id: s for s in ds.split("test")}
            for name, r in results.items():
                eng = engines[name]
                fps = r["false_positive_ids"]
                st.markdown(f"*{r['detector']}*: {len(fps)} false positive(s)")
                if not fps:
                    st.caption("None. (Empty gallery, not an error.)")
                    continue
                cols = st.columns(min(4, len(fps)))
                for i, sid in enumerate(fps[:12]):
                    k = r["_ids"].index(sid)
                    img = render.overlay(
                        pipeline.load_images([by_id[sid].abspath(ds.root)], eng.size)[0],
                        r["_maps"][k],
                        eng.threshold * scale_k,
                    )
                    cols[i % len(cols)].image(
                        render.zoom(img, 1, out_size=192),
                        width="stretch",
                        caption=f"{sid.split('/', 1)[-1]} · score {r['_scores'][k]:.4g}",
                    )
                fns = r["false_negative_ids"]
                st.caption(
                    f"Missed anomalies: {len(fns)}"
                    + (f" ({', '.join(i.split('/')[-1] for i in fns[:10])})" if fns else "")
                )
        else:
            st.caption("Press Run evaluation to score every test image with each selected model.")

with tabs[3]:
    notes = st.session_state.setdefault("notes", {})
    if ds is not None:
        test = ds.split("test")
        pick = st.selectbox(
            "Sample to review", range(len(test)), format_func=lambda i: sample_label(test[i]), key="review-pick"
        )
        sid = test[pick].id
        prev = notes.get(sid, {})
        options = ["not reviewed", "real defect", "false alarm", "unsure"]
        verdict_pick = st.radio(
            "Your judgement", options, index=options.index(prev.get("verdict", "not reviewed")), horizontal=True
        )
        note = st.text_area("Note", prev.get("note", ""), max_chars=500)
        if st.button("Save note in this session"):
            notes[sid] = {"verdict": verdict_pick, "note": note}
            st.success(f"Saved for {sid} (session only).")
    st.write(f"{len(notes)} reviewed sample(s) in this session.")
    report = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "dataset": None if ds is None else {"name": ds.name, "source": ds.source, "version": ds.version},
        "models": {n: e.version for n, e in engines.items()},
        "threshold_override": (
            {"active": True, "multiplier": override_k, "note": "temporary, not used for metrics"}
            if override_on
            else {"active": False}
        ),
        "evaluation": st.session_state.get("eval_results"),
        "review_notes": notes,
        "disclaimer": "Synthetic or user-supplied local data; no production inspection approval.",
    }
    st.download_button(
        "Download report (JSON)",
        json.dumps(report, indent=1, default=str),
        file_name="visionedge-report.json",
        mime="application/json",
    )
