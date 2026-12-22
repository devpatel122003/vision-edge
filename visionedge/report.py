"""Generate tables (and plots, if matplotlib is installed) from benchmark JSONL.

    python -m visionedge report            # rewrite generated blocks and plots
    python -m visionedge report --check    # exit 1 if BENCHMARKS.md / README.md are stale

Only text between ``<!-- BEGIN GENERATED: name -->`` and
``<!-- END GENERATED: name -->`` is replaced, so numbers in the docs are never
edited by hand. The latest run directory of each study under ``benchmarks/``
is used; its path is printed next to each table.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = {"BENCHMARKS.md": ROOT / "BENCHMARKS.md", "README.md": ROOT / "README.md"}
IMAGES = ROOT / "docs" / "images"
ORDER = ["pixel", "pixel-aligned", "patch-v1", "patchcore", "patchcore-ref", "padim", "autoencoder", "efficientad"]
COLORS = dict(zip(ORDER, ["#444444", "#999999", "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]))
MARKERS = dict(zip(ORDER, "oXsD^vP*"))


def latest(bench: Path, study: str) -> Path | None:
    runs = sorted(p for p in bench.glob(f"*-{study}") if (p / "results.jsonl").exists())
    return runs[-1] if runs else None


def rows(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]


def f3(v):
    return "undefined" if v is None else f"{v:.3f}"


def pct(v):
    return "undefined" if v is None else f"{100 * v:.1f}%"


def ci(b, key):
    if not b or not b.get(key):
        return ""
    return f" [{b[key]['low']:.3f}, {b[key]['high']:.3f}]"


def run_line(run: Path) -> str:
    meta = json.loads((run / "meta.json").read_text())
    rev = (meta.get("revision") or "unknown")[:10]
    dirty = " (dirty tree)" if meta.get("dirty") else ""
    hw = meta["hardware"]
    src = Path(os.path.relpath(run.resolve(), ROOT)).as_posix() + "/results.jsonl"
    return (
        f"Source: [`{src}`]({src}) · "
        f"revision `{rev}`{dirty} · seed {meta.get('seed')} · {hw['cpu']}, {hw['threads']} threads · "
        f"Python {hw['python']}, torch {meta['dependencies'].get('torch')}"
    )


def table(header: list[str], body: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def all_runs(bench: Path, study: str) -> list[Path]:
    return sorted(p for p in bench.glob(f"*-{study}") if (p / "results.jsonl").exists())


def merged_rows(runs: list[Path]) -> tuple[list[dict], list[Path]]:
    """Latest row per (dataset, detector) across runs, and the runs that contributed one."""
    best: dict[tuple, tuple[dict, Path]] = {}
    for run in runs:  # sorted oldest first, so later runs win
        for r in rows(run):
            best[(r.get("dataset"), r["detector"])] = (r, run)
    order = list(dict.fromkeys(r.get("dataset") for r, _ in best.values()))
    out = sorted(best.values(), key=lambda x: (order.index(x[0].get("dataset")), ORDER.index(x[0]["detector"])))
    used = sorted({run for _, run in out})
    return [r for r, _ in out], used


def merged_block(bench: Path, study: str, fn) -> str | None:
    runs = all_runs(bench, study)
    if not runs:
        return None
    rs, used = merged_rows(runs)
    return fn(rs, used)


def quality_block(run: Path) -> str:
    return quality_table(rows(run), [run])


def quality_table(rs: list[dict], runs: list[Path]) -> str:
    body, skipped = [], []
    for r in rs:
        if "skipped" in r:
            skipped.append(f"{r['dataset']}/{r['detector']}: {r['skipped']}")
            continue
        body.append(
            [
                r["dataset"],
                r["detector"],
                f3(r["image_auroc"]) + ci(r["bootstrap"], "image_auroc"),
                f3(r["pixel_auroc"]),
                f"{r['tp']}/{r['fp']}/{r['tn']}/{r['fn']}",
                pct(r["recall"]),
                pct(r["false_rejection_rate"]),
                f"{r['calibration']['rule']} (n={r['calibration']['n']})",
            ]
        )
    text = table(
        [
            "data",
            "detector",
            "image AUROC [95% CI]",
            "pixel AUROC",
            "TP/FP/TN/FN",
            "recall",
            "false rejection",
            "threshold rule",
        ],
        body,
    )
    if skipped:
        text += "\n\nSkipped: " + "; ".join(skipped)
    return text + "\n\n" + "\n\n".join(run_line(run) for run in runs)


def headline_block(run: Path) -> str:
    want = {
        ("synthetic-v1", "pixel"),
        ("synthetic-v1", "patch-v1"),
        ("synthetic-v2", "pixel"),
        ("synthetic-v2", "pixel-aligned"),
        ("synthetic-v2", "patch-v1"),
        ("synthetic-v2", "patchcore"),
    }
    body = []
    for r in rows(run):
        if "skipped" in r or (r["dataset"], r["detector"]) not in want:
            continue
        body.append(
            [
                r["dataset"],
                r["detector"],
                f3(r["image_auroc"]) + ci(r["bootstrap"], "image_auroc"),
                f"{r['tp']} of {r['n_anomalous']}",
                f"{r['fp']} of {r['n_normal']}",
            ]
        )
    return (
        table(["synthetic set", "detector", "image AUROC [95% CI]", "scratches flagged", "good parts flagged"], body)
        + "\n\n"
        + run_line(run)
    )


def calibration_block(run: Path) -> str:
    body = []
    rs = [r for r in rows(run) if "skipped" not in r]
    for r in rs:
        body.append(
            [
                r["detector"],
                str(r["n_cal"]),
                r["rule"],
                f"{pct(r['frr_mean'])} ({pct(r['frr_p5'])} to {pct(r['frr_p95'])})",
                f"{pct(r['recall_mean'])} ({pct(r['recall_p5'])} to {pct(r['recall_p95'])})",
                f"{pct(r['expected_frr'][0])} to {pct(r['expected_frr'][1])}",
            ]
        )
    n = rs[0] if rs else {}
    note = (
        f"{n.get('draws')} random calibration subsets per row drawn from a pool of {n.get('pool')} normal "
        f"images disjoint from training; every threshold is applied to the same {n.get('n_test_normal')} normal and "
        f"{n.get('n_test_anomalous')} scratched test images. Ranges are the 5th to 95th percentile over draws."
    )
    return (
        table(
            [
                "detector",
                "n cal",
                "rule",
                "false rejection: mean (5th to 95th pct)",
                "recall: mean (5th to 95th pct)",
                "theory (exchangeable)",
            ],
            body,
        )
        + "\n\n"
        + note
        + "\n\n"
        + run_line(run)
    )


def shift_block(run: Path) -> str:
    rs = [r for r in rows(run) if "skipped" not in r]
    dets = [d for d in ORDER if any(r["detector"] == d for r in rs)]
    blocks = []
    for factor in dict.fromkeys(r["factor"] for r in rs):
        body = []
        for level in dict.fromkeys(r["level"] for r in rs if r["factor"] == factor):
            cells = [level]
            for d in dets:
                r = next(x for x in rs if x["factor"] == factor and x["level"] == level and x["detector"] == d)
                cell = f"{f3(r['image_auroc'])} / {pct(r['false_rejection_rate'])} / {pct(r['recall'])}"
                if r.get("recal_n"):
                    cell += f" → {pct(r['recal_false_rejection_rate'])} / {pct(r['recal_recall'])}"
                cells.append(cell)
            body.append(cells)
        blocks.append(f"**{factor}**\n\n" + table(["level", *dets], body))
    n = rs[0]
    recal = (
        f" After the arrow: false rejection / recall once the threshold alone is recalibrated (conformal, 5%) "
        f"on {n['recal_n']} good images from the shifted condition that are not in the test set. The model is "
        "not refit, so AUROC does not change: recalibration fixes a moved score scale, not lost ranking."
        if n.get("recal_n")
        else ""
    )
    return (
        "Each cell: image AUROC / false rejection / recall at the frozen threshold. "
        f"{n['n_normal']} normal and {n['n_anomalous']} scratched images per level.{recal}\n\n"
        + "\n\n".join(blocks)
        + "\n\n"
        + run_line(run)
    )


def visa_summary_table(rs: list[dict], runs: list[Path]) -> str:
    """One row per VisA category: the pixel baselines, PatchCore, and the best detector by image AUROC."""
    rs = [r for r in rs if "skipped" not in r]
    cats = list(dict.fromkeys(r["dataset"] for r in rs))
    get = {(r["dataset"], r["detector"]): r for r in rs}
    body, cols = [], {"pixel": [], "pixel-aligned": [], "patchcore": [], "recall": [], "frr": []}
    for cat in cats:
        pix, ali, pc = get.get((cat, "pixel")), get.get((cat, "pixel-aligned")), get.get((cat, "patchcore"))
        best = max((r for r in rs if r["dataset"] == cat), key=lambda r: r["image_auroc"])
        body.append(
            [
                cat,
                f3(pix["image_auroc"]) if pix else "n/a",
                f3(ali["image_auroc"]) if ali else "n/a",
                f3(pc["image_auroc"]) if pc else "n/a",
                pct(pc["recall"]) if pc else "n/a",
                pct(pc["false_rejection_rate"]) if pc else "n/a",
                f"{best['detector']} ({f3(best['image_auroc'])})",
            ]
        )
        for key, r, field in (
            ("pixel", pix, "image_auroc"),
            ("pixel-aligned", ali, "image_auroc"),
            ("patchcore", pc, "image_auroc"),
            ("recall", pc, "recall"),
            ("frr", pc, "false_rejection_rate"),
        ):
            if r:
                cols[key].append(r[field])
    if len(cats) > 1:
        m = {k: float(np.mean(v)) for k, v in cols.items()}
        body.append(
            [
                f"**mean of {len(cats)}**",
                f3(m["pixel"]),
                f3(m["pixel-aligned"]),
                f3(m["patchcore"]),
                pct(m["recall"]),
                pct(m["frr"]),
                "",
            ]
        )
    return (
        table(
            [
                "category",
                "pixel AUROC",
                "pixel-aligned AUROC",
                "PatchCore AUROC",
                "PatchCore recall",
                "PatchCore false rejection",
                "best image AUROC",
            ],
            body,
        )
        + "\n\nRecall and false rejection at the conformal 5% threshold. Every detector, with confidence "
        "intervals: [BENCHMARKS.md section 7](BENCHMARKS.md#7-real-images-visa).\n\n"
        + "\n\n".join(run_line(run) for run in runs)
    )


def drift_block(run: Path) -> str:
    return drift_table(rows(run), [run])


def drift_table(rs: list[dict], runs: list[Path]) -> str:
    rs = [r for r in rs if "skipped" not in r]
    body = [
        [
            r["dataset"],
            r["detector"],
            f3(r["drift_auc"]),
            f"{r['cal_median']:.4g} → {r['test_normal_median']:.4g}",
            pct(r["frr_frozen"]),
            pct(r["frr_recal"]),
            pct(r["recall_frozen"]),
            pct(r["recall_recal"]),
        ]
        for r in rs
    ]
    folds = [k for r in rs for k in r["fold_sizes"]]
    fold_text = f"{min(folds)}" if min(folds) == max(folds) else f"{min(folds)} to {max(folds)}"
    return (
        table(
            [
                "data",
                "detector",
                "drift AUC",
                "median score: calibration → test normal",
                "false rejection: frozen",
                "false rejection: recalibrated",
                "recall: frozen",
                "recall: recalibrated",
            ],
            body,
        )
        + "\n\nDrift AUC: probability that a test-split normal image scores above a calibration normal image "
        "(0.5 = same distribution). Recalibrated: conformal 5% threshold fitted on half of the test normals "
        f"(split by a hash of the file name, {fold_text} images per half) and evaluated on the other half "
        "and all anomalous images, then the halves swapped and the two results averaged. The model is unchanged.\n\n"
        + "\n\n".join(run_line(run) for run in runs)
    )


def seeds_block(run: Path) -> str:
    rs = [r for r in rows(run) if "skipped" not in r]
    seeds = sorted({r["seed"] for r in rs})
    body = []
    for d in [d for d in ORDER if any(r["detector"] == d for r in rs)]:
        cells = [d]
        for key in ("image_auroc", "recall", "false_rejection_rate"):
            v = np.array([r[key] for r in rs if r["detector"] == d and r[key] is not None], float)
            fmt = f3 if key == "image_auroc" else pct
            cells.append(
                f"{fmt(v.mean())} ± {fmt(v.std(ddof=1)) if len(v) > 1 else 'n/a'} ({fmt(v.min())} to {fmt(v.max())})"
            )
        body.append(cells)
    n = rs[0]
    return (
        table(
            ["detector", "image AUROC: mean ± sd (min to max)", "recall", "false rejection"],
            body,
        )
        + f"\n\n{len(seeds)} seeds ({', '.join(map(str, seeds))}); each draws a new synthetic-v2 set "
        f"({n['n_normal']} normal and {n['n_anomalous']} scratched test images) and refits every detector with "
        "that seed. Same pretrained backbone throughout.\n\n" + run_line(run)
    )


def visaseeds_block(bench: Path) -> str | None:
    """Seed spread on VisA: seed 7 from the main VisA runs, other seeds from visaseeds runs."""
    seed_runs = all_runs(bench, "visaseeds")
    if not seed_runs:
        return None
    best: dict[tuple, dict] = {}
    used = []
    for run in all_runs(bench, "visa"):
        seed = json.loads((run / "meta.json").read_text())["seed"]
        for r in rows(run):
            if "skipped" not in r:
                best[(r["dataset"], r["detector"], seed)] = r
        used.append(run)
    for run in seed_runs:
        for r in rows(run):
            if "skipped" not in r:
                best[(r["dataset"], r["detector"], r["seed"])] = r
        used.append(run)
    cats = list(dict.fromkeys(r["dataset"] for run in seed_runs for r in rows(run)))
    seeds = sorted({k[2] for k in best if k[0] in cats})
    body = []
    for cat in cats:
        for d in ORDER:
            rs = [best[k] for k in sorted(best) if k[0] == cat and k[1] == d]
            if len(rs) < 2:
                continue
            cells = [cat, d, str(len(rs))]
            for key in ("image_auroc", "recall", "false_rejection_rate"):
                v = np.array([r[key] for r in rs if r[key] is not None], float)
                fmt = f3 if key == "image_auroc" else pct
                cells.append(f"{fmt(v.mean())} ± {fmt(v.std(ddof=1))} ({fmt(v.min())} to {fmt(v.max())})")
            body.append(cells)
    used = [run for run in used if any(r.get("dataset") in cats for r in rows(run))]
    return (
        table(
            ["data", "detector", "seeds", "image AUROC: mean ± sd (min to max)", "recall", "false rejection"],
            body,
        )
        + f"\n\nSeeds {', '.join(map(str, seeds))}. The test images are the same for every seed; a seed changes "
        "which training images are held out for calibration and each detector's own randomness. Same "
        "pretrained backbone throughout.\n\n" + "\n\n".join(run_line(run) for run in used)
    )


def bench_block(run: Path) -> str:
    rs = [r for r in rows(run) if "skipped" not in r]
    body = []
    key = lambda r: (ORDER.index(r["detector"]), r["size"], r["bank"] or 0, r.get("backend", "torch"), r["batch"])  # noqa: E731
    for r in sorted(rs, key=key):
        st = r["stage_p50_ms"]
        body.append(
            [
                r["detector"] + (" (ONNX Runtime)" if r.get("backend") == "onnx" else ""),
                str(r["size"]),
                str(r["bank"] or "-"),
                str(r["batch"]),
                f"{r['p50_ms']:.2f}",
                "n/a" if r["p95_ms"] is None else f"{r['p95_ms']:.2f}",
                "n/a" if r["p99_ms"] is None else f"{r['p99_ms']:.2f}",
                " / ".join(f"{st[k]:.2f}" for k in ("decode", "transform", "embed", "search", "post", "render")),
                f"{r['images_per_sec_mean']:.1f} ± {r['images_per_sec_std'] or 0:.1f}",
                f"{r['peak_rss_mib_max']:.0f}",
                f"{r['state_bytes'] / 1024:.0f}",
                f3(r["image_auroc"]),
                f"{r['samples']} ({r['repeats']}×)",
            ]
        )
    pairs = []
    for r in rs:
        if r.get("backend") != "onnx":
            continue
        t = next(
            (
                x
                for x in rs
                if x.get("backend", "torch") == "torch"
                and all(x[k] == r[k] for k in ("detector", "size", "bank", "batch"))
            ),
            None,
        )
        if t:
            pairs.append(
                f"{r['detector']} {r['size']} px batch {r['batch']}: p50 {t['p50_ms']:.2f} → {r['p50_ms']:.2f} ms "
                f"(embed {t['stage_p50_ms']['embed']:.2f} → {r['stage_p50_ms']['embed']:.2f} ms)"
            )
    onnx_note = ("\n\nPyTorch → ONNX Runtime, same bundle and images:\n\n- " + "\n- ".join(pairs)) if pairs else ""
    checks = json.loads((run / "checks.json").read_text())
    fail = f"{len(checks['failures'])} failed subprocess runs" if checks["failures"] else "no failed runs"
    return (
        table(
            [
                "detector",
                "px",
                "bank",
                "batch",
                "p50 ms",
                "p95 ms",
                "p99 ms",
                "stage p50 ms: decode / transform / embed / search / post / render",
                "images/s (mean ± sd over repeats)",
                "peak RSS MiB",
                "model KiB",
                "AUROC",
                "samples",
            ],
            body,
        )
        + onnx_note
        + f"\n\nLatency is per batch. p95 needs at least 20 samples, p99 at least 100. {fail}.\n\n"
        + run_line(run)
    )


def onnx_block(run: Path) -> str:
    body = []
    for r in rows(run):
        if "skipped" in r:
            body.append([r["dataset"], r["detector"], "skipped: " + r["skipped"], "", "", "", ""])
        elif not r["exported"]:
            body.append([r["dataset"], r["detector"], "not exported: " + r["reason"], "", "", "", ""])
        else:
            body.append(
                [
                    r["dataset"],
                    r["detector"],
                    f"{r['max_feature_error']:.2e}",
                    f"{r['max_heatmap_error']:.2e}",
                    f"{r['heatmap_peak_same_pixel']} of {r['n_images']}",
                    f"{r['max_score_change']:.2e}",
                    str(r["classification_disagreements"]),
                ]
            )
    return (
        table(
            [
                "data",
                "detector",
                "max feature error",
                "max heatmap error",
                "same peak pixel",
                "max score change",
                "decision disagreements",
            ],
            body,
        )
        + "\n\nPyTorch versus ONNX Runtime (opset 17) on the same images and memory bank. Timing: section 5."
        + "\n\n"
        + run_line(run)
    )


def legacy_block() -> str:
    p = ROOT / "benchmarks/legacy-v1/results.jsonl"
    body = []
    for r in rows(p.parent):
        if "method" not in r:
            continue
        body.append(
            [
                r["method"],
                str(r["batch"]),
                f3(r["image_auc"]),
                f3(r["pixel_auc"]),
                ", ".join(r["false_positives"]),
                f"{r['images_sec']:.1f}",
            ]
        )
    return table(["method (v1 name)", "batch", "image AUROC", "pixel AUROC", "false positives", "images/s"], body)


def plots(bench: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["matplotlib not installed: plots skipped"]
    IMAGES.mkdir(parents=True, exist_ok=True)
    made = []
    colors, markers = COLORS, MARKERS
    run = latest(bench, "shift")
    if run:
        rs = [r for r in rows(run) if "skipped" not in r]
        factors = list(dict.fromkeys(r["factor"] for r in rs))
        fig, axes = plt.subplots(2, len(factors), figsize=(3.2 * len(factors), 5.6), sharey="row")
        for j, fac in enumerate(factors):
            levels = list(dict.fromkeys(r["level"] for r in rs if r["factor"] == fac))
            for d in ORDER:
                sel = [
                    next((r for r in rs if r["factor"] == fac and r["level"] == lv and r["detector"] == d), None)
                    for lv in levels
                ]
                if not any(sel):
                    continue
                kw = dict(color=colors[d], marker=markers[d], label=d, lw=1.5, ms=5)
                axes[0, j].plot(range(len(levels)), [s["image_auroc"] if s else None for s in sel], **kw)
                axes[1, j].plot(range(len(levels)), [s["false_rejection_rate"] if s else None for s in sel], **kw)
            for i in (0, 1):
                axes[i, j].set_xticks(range(len(levels)), [lv.split("=")[1] for lv in levels], fontsize=8)
                axes[i, j].grid(alpha=0.3)
            axes[0, j].set_title(fac)
            axes[1, j].set_xlabel(levels[0].split("=")[0])
        axes[0, 0].set_ylabel("image AUROC")
        axes[1, 0].set_ylabel("false rejection rate\n(frozen threshold)")
        axes[0, -1].legend(fontsize=7, loc="lower left")
        fig.suptitle("One nuisance factor at a time (synthetic v2, 20 normal + 20 scratched per level)", fontsize=10)
        fig.tight_layout()
        fig.savefig(IMAGES / "shift.png", dpi=110)
        plt.close(fig)
        made.append("docs/images/shift.png")
    run = latest(bench, "calibration")
    if run:
        rs = [r for r in rows(run) if "skipped" not in r and r["rule"] == "conformal"]
        dets = [d for d in ORDER if any(r["detector"] == d for r in rs)]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for k, d in enumerate(dets):
            for r in (r for r in rs if r["detector"] == d):
                x = [6, 19, 40].index(r["n_cal"]) if r["n_cal"] in (6, 19, 40) else r["n_cal"]
                xx = x + (k - len(dets) / 2) * 0.1
                ax.errorbar(
                    xx,
                    r["frr_mean"],
                    yerr=[[max(0.0, r["frr_mean"] - r["frr_p5"])], [max(0.0, r["frr_p95"] - r["frr_mean"])]],
                    color=colors[d],
                    marker=markers[d],
                    capsize=3,
                    label=d if r["n_cal"] == 6 else None,
                )
        ax.axhline(0.05, color="#888", ls="--", lw=1)
        ax.text(2.35, 0.055, "target 5%", fontsize=8, color="#555")
        ax.set_xticks([0, 1, 2], ["6", "19", "40"])
        ax.set_xlabel("normal calibration images")
        ax.set_ylabel("false rejection on test normals")
        ax.set_title("Threshold stability (conformal rule, 5th to 95th percentile over draws)", fontsize=10)
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(IMAGES / "calibration.png", dpi=110)
        plt.close(fig)
        made.append("docs/images/calibration.png")
    run = latest(bench, "bench-full")
    if run:
        rs = [r for r in rows(run) if "skipped" not in r and r["batch"] == 8]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for size, mk in ((128, "o"), (224, "s")):
            sel = sorted((r for r in rs if r["detector"] == "patchcore" and r["size"] == size), key=lambda r: r["bank"])
            if sel:
                axes[0].plot([r["bank"] for r in sel], [r["image_auroc"] for r in sel], marker=mk, label=f"{size}px")
                axes[1].plot([r["bank"] for r in sel], [r["p50_ms"] / 8 for r in sel], marker=mk, label=f"{size}px")
        for ax, yl in zip(axes, ["image AUROC", "p50 ms per image (batch 8)"]):
            ax.set_xscale("log", base=2)
            ax.set_xlabel("PatchCore memory bank (patches)")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Quality and latency versus memory bank size (synthetic v2)", fontsize=10)
        fig.tight_layout()
        fig.savefig(IMAGES / "bank.png", dpi=110)
        plt.close(fig)
        made.append("docs/images/bank.png")
    return made


def blocks(bench: Path) -> dict[str, str]:
    out = {"legacy": legacy_block()}
    for name, study, fn in (
        ("quality", "quality", quality_block),
        ("headline", "quality", headline_block),
        ("calibration", "calibration", calibration_block),
        ("shift", "shift", shift_block),
        ("seeds", "seeds", seeds_block),
        ("bench", "bench-full", bench_block),
        ("onnx", "onnx", onnx_block),
    ):
        run = latest(bench, study)
        out[name] = fn(run) if run else f"Pending: no `{study}` run under benchmarks/ yet."
    # Real-data studies may be split over several runs (one per group of categories).
    for name, study, fn in (
        ("visa", "visa", quality_table),
        ("visasummary", "visa", visa_summary_table),
        ("drift", "drift", drift_table),
        ("efficientad", "efficientad", quality_table),
    ):
        text = merged_block(bench, study, fn)
        out[name] = text or f"Pending: no `{study}` run under benchmarks/ yet."
    out["visaseeds"] = visaseeds_block(bench) or "Pending: no `visaseeds` run under benchmarks/ yet."
    return out


def apply(text: str, gen: dict[str, str]) -> str:
    def sub(m):
        name = m.group(1)
        return (
            f"<!-- BEGIN GENERATED: {name} -->\n{gen[name]}\n<!-- END GENERATED: {name} -->"
            if name in gen
            else m.group(0)
        )

    return re.sub(r"<!-- BEGIN GENERATED: (\w+) -->.*?<!-- END GENERATED: \1 -->", sub, text, flags=re.S)


def main(bench: Path = ROOT / "benchmarks", check: bool = False) -> int:
    bench = Path(bench).resolve()
    gen = blocks(bench)
    stale = []
    for name, path in DOCS.items():
        if not path.exists():
            continue
        old = path.read_text()
        new = apply(old, gen)
        if new != old:
            stale.append(name)
            if not check:
                path.write_text(new)
    if check:
        if stale:
            print("stale generated blocks in: " + ", ".join(stale))
            return 1
        print("generated blocks up to date")
        return 0
    for line in plots(Path(bench)):
        print(line)
    print("updated: " + (", ".join(stale) or "nothing"))
    return 0
