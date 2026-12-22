"""CLI, viewer and benchmark smoke tests (synthetic data, pixel baseline, no downloads)."""

import json
import shutil
import types

import pytest
from conftest import ROOT, needs_torch


def test_inspect_cpu_default_command(in_tmp, capsys):
    import inspect_cpu

    assert inspect_cpu.main([]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["data"]["val"] == 6
    assert [r["batch"] for r in rows[1:]] == [1, 8]
    assert rows[1]["false_positives"] == ["0.png"] and rows[1]["recall"] == 1.0
    assert (in_tmp / "artifacts/pixel.npz").exists() and (in_tmp / "artifacts/manifest.json").exists()
    assert not (in_tmp / "manifest.json").exists()  # tracked evidence is no longer overwritten


def test_inspect_cpu_missing_weights_message(in_tmp, capsys):
    import inspect_cpu

    assert inspect_cpu.main(["--weights", "nowhere.pth"]) == 2
    assert "curl -L" in capsys.readouterr().err


def test_cli_fit_score_evaluate(in_tmp, capsys):
    from visionedge.cli import main

    assert main(["generate", "v2", "--out", "d", "--seed", "2"]) == 0
    assert main(["fit", "--data", "d", "--detector", "pixel", "--out", "b.npz"]) == 0
    assert main(["score", "--bundle", "b.npz", "d/test/good/000.png", "d/test/scratch/000.png"]) == 0
    assert main(["evaluate", "--data", "d", "--bundle", "b.npz", "--n-boot", "20"]) == 0
    out = capsys.readouterr().out
    assert '"model_version": "pixel@' in out and '"image_auroc"' in out
    assert main(["fit", "--data", "missing", "--out", "x.npz"]) == 2


def test_viewer_smoke(in_tmp):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import inspect_cpu

    inspect_cpu.main([])
    shutil.copy(ROOT / "viewer.py", in_tmp / "viewer.py")
    at = AppTest.from_file(str(in_tmp / "viewer.py"), default_timeout=120).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "FLAGGED for review" in text  # the lighting false alarm is shown with a text label
    at.button[0].click().run()  # Run evaluation
    assert not at.exception
    assert any("false positive" in m.value for m in at.markdown)


def test_viewer_empty_state(in_tmp):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    shutil.copy(ROOT / "viewer.py", in_tmp / "viewer.py")
    at = AppTest.from_file(str(in_tmp / "viewer.py"), default_timeout=60).run()
    assert not at.exception
    assert any("No model bundles" in w.value for w in at.warning)


def test_bench_smoke(in_tmp, monkeypatch):
    from visionedge import bench

    args = types.SimpleNamespace(
        profile="smoke",
        repeats=2,
        root=str(in_tmp / "runs"),
        seed=1,
        weights=None,
        random_backbone=0,
        threads=1,
        timeout=300,
    )
    monkeypatch.setitem(bench.PROFILES, "smoke", (("pixel",), (64,), (16,), (1, 8), 2, 4))
    out = bench.run(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert {r["batch"] for r in rows} == {1, 8}
    b1 = next(r for r in rows if r["batch"] == 1)
    assert b1["repeats"] == 2 and b1["samples"] == 16 and b1["p99_ms"] is None
    assert set(b1["stage_p50_ms"]) == set(bench.STAGES)
    meta = json.loads((out / "meta.json").read_text())
    for key in ("revision", "dirty", "hardware", "dependencies", "command", "seed", "warmup_batches"):
        assert key in meta
    assert json.loads((out / "checks.json").read_text())["all_configs_have_all_repeats"]


@needs_torch
def test_quality_study_records_skips(in_tmp):
    from visionedge import studies

    args = types.SimpleNamespace(
        root=str(in_tmp / "runs"),
        seed=1,
        size=64,
        workdir=None,
        synthetic=["v1"],
        mvtec=None,
        mvtec_categories=[],
        visa=None,
        visa_categories=[],
        detectors=["pixel", "patch-v1"],
        weights=None,
        random_backbone=None,
        alpha=0.05,
        n_boot=20,
        conformal_v1=False,
    )
    out = studies.quality(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert rows[0]["detector"] == "pixel" and rows[1]["skipped"] == "pretrained ResNet-18 weights not supplied"


def test_command_line_has_no_local_paths():
    from visionedge.experiments import command_line

    cmd = command_line(["/x/visionedge/__main__.py", "bench", "--weights", "/home/me/w/resnet18-f37072fd.pth"])
    assert cmd == "python -m visionedge bench --weights resnet18-f37072fd.pth"


def test_report_accepts_relative_benchmarks_path(monkeypatch):
    from visionedge import report

    monkeypatch.chdir(ROOT)
    assert report.main("benchmarks", check=True) == 0


def test_child_peak_memory_is_not_inherited():
    import subprocess
    import sys

    import numpy as np

    from visionedge.experiments import peak_rss_kib

    big = np.ones(150_000_000 // 8)  # ~150 MB in the parent
    assert peak_rss_kib() > 140_000
    code = "from visionedge.experiments import peak_rss_kib; print(peak_rss_kib())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert int(out.stdout) < 140_000  # a fresh child does not report the parent's peak
    del big


@needs_torch
def test_viewer_defaults_compare_pixel_with_learned(in_tmp):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from visionedge import data, pipeline, synthetic

    ds = data.load_folder(synthetic.generate_v1(in_tmp / "synthetic"), split_policy="legacy-v1")
    for kind, cfg in (("pixel", {}), ("patch-v1", {"budget": 32, "random_init_seed": 0})):
        det, cal = pipeline.fit(ds, kind, **cfg)
        pipeline.save(in_tmp / "artifacts" / f"{kind}.npz", det, cal, ds)
    shutil.copy(ROOT / "viewer.py", in_tmp / "viewer.py")
    at = AppTest.from_file(str(in_tmp / "viewer.py"), default_timeout=120).run()
    assert not at.exception
    assert "pixel" in at.sidebar.selectbox[0].value and "patch-v1" in at.sidebar.selectbox[1].value


def test_shift_study_recalibration_is_threshold_only(in_tmp):
    from visionedge import report, studies

    args = types.SimpleNamespace(
        root=str(in_tmp / "runs"),
        seed=1,
        size=128,
        factors=["position"],
        detectors=["pixel", "pixel-aligned"],
        weights=None,
        random_backbone=None,
        alpha=0.05,
        n_boot=0,
        n_shift=6,
        n_recal=19,
    )
    out = studies.shift_study(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert {r["detector"] for r in rows} == {"pixel", "pixel-aligned"}
    for r in rows:
        assert r["recal_n"] == 19 and r["recal_warning"] is None
        assert r["recal_threshold"] != r["threshold"]
    recal = sorted((out / "_data" / "recal" / "position" / "1" / "test" / "good").glob("*.png"))
    test = sorted((out / "_data" / "shift" / "position" / "1" / "test" / "good").glob("*.png"))
    assert not {p.read_bytes() for p in recal} & {p.read_bytes() for p in test}
    assert "→" in report.shift_block(out)


def test_every_detector_has_a_plot_style():
    from visionedge import report

    assert set(report.COLORS) == set(report.MARKERS) == set(report.ORDER)


@needs_torch
def test_bench_times_onnx_backend(in_tmp, monkeypatch):
    pytest.importorskip("onnxruntime")
    from visionedge import bench, report

    args = types.SimpleNamespace(
        profile="smoke",
        repeats=1,
        root=str(in_tmp / "runs"),
        seed=1,
        weights=None,
        random_backbone=0,
        threads=1,
        timeout=300,
    )
    monkeypatch.setitem(bench.PROFILES, "smoke", (("padim",), (64,), (16,), (1,), 1, 4))
    out = bench.run(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["backend"] for r in rows) == ["onnx", "torch"]
    torch_row, onnx_row = sorted(rows, key=lambda r: r["backend"] == "onnx")
    assert onnx_row["image_auroc"] == pytest.approx(torch_row["image_auroc"], abs=1e-6)
    assert "ONNX Runtime" in report.bench_block(out)


def test_seeds_study_refits_per_seed(in_tmp):
    from visionedge import report, studies

    args = types.SimpleNamespace(
        root=str(in_tmp / "runs"),
        seeds=[3, 4],
        size=64,
        detectors=["pixel"],
        weights=None,
        random_backbone=None,
    )
    out = studies.seeds_study(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in rows] == [3, 4]
    assert rows[0]["dataset_version"] != rows[1]["dataset_version"]
    assert "2 seeds (3, 4)" in report.seeds_block(out)


def _visa_fixture(root, shift_test_normals: float):
    """A VisA-format folder built from synthetic v2 images; test normals optionally brightened."""
    import csv

    import cv2
    import numpy as np

    from visionedge import synthetic

    src = synthetic.generate_v2(root.parent / "v2src", seed=5, n_train=40, n_test_good=16, n_test_scratch=8)
    rows = []
    for split, label, folder in (
        ("train", "normal", "train/good"),
        ("test", "normal", "test/good"),
        ("test", "anomaly", "test/scratch"),
    ):
        for p in sorted((src / folder).glob("*.png")):
            rel = f"part/Data/Images/{'Normal' if label == 'normal' else 'Anomaly'}/{split}-{p.stem}.png"
            img = cv2.imread(str(p))
            if split == "test" and label == "normal":
                img = np.clip(img.astype(float) + shift_test_normals, 0, 255).astype(np.uint8)
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / rel), img)
            rows.append({"object": "part", "split": split, "label": label, "image": rel, "mask": ""})
    (root / "split_csv").mkdir(parents=True)
    with (root / "split_csv/1cls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["object", "split", "label", "image", "mask"])
        w.writeheader()
        w.writerows(rows)
    return root


def test_drift_study_detects_and_recalibrates(in_tmp):
    from visionedge import report, studies

    root = _visa_fixture(in_tmp / "visa", shift_test_normals=25)
    args = types.SimpleNamespace(
        root=str(in_tmp / "runs"),
        seed=0,
        size=64,
        visa=str(root),
        visa_categories=["part"],
        detectors=["pixel"],
        bundles=None,
        weights=None,
        random_backbone=None,
        alpha=0.05,
    )
    out = studies.drift_study(args)
    (r,) = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert r["drift_auc"] > 0.9 and r["frr_frozen"] > 0.5
    assert r["frr_recal"] < r["frr_frozen"]
    assert sum(r["fold_sizes"]) == r["n_test_normal"] == 16
    assert "Drift AUC" in report.drift_block(out)


def test_drift_study_reuses_matching_bundles(in_tmp):
    from visionedge import studies

    root = _visa_fixture(in_tmp / "visa", shift_test_normals=0)
    common = dict(seed=0, size=64, detectors=["pixel"], weights=None, random_backbone=None, alpha=0.05)
    q = studies.quality(
        types.SimpleNamespace(
            root=str(in_tmp / "runs"),
            workdir=None,
            synthetic=[],
            mvtec=None,
            mvtec_categories=[],
            visa=str(root),
            visa_categories=["part"],
            n_boot=0,
            conformal_v1=False,
            label="visa",
            **common,
        )
    )
    d = studies.drift_study(
        types.SimpleNamespace(
            root=str(in_tmp / "runs"), visa=str(root), visa_categories=["part"], bundles=str(q / "_bundles"), **common
        )
    )
    (r,) = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    assert r["bundle_reused"] == "part-pixel.npz"
    assert not (d / "_bundles").exists()


def test_visa_seeds_merge_with_main_run(in_tmp):
    from visionedge import report, studies

    root = _visa_fixture(in_tmp / "visa", shift_test_normals=0)
    common = dict(size=64, detectors=["pixel"], weights=None, random_backbone=None, alpha=0.05)
    studies.quality(
        types.SimpleNamespace(
            root=str(in_tmp / "runs"),
            workdir=None,
            synthetic=[],
            mvtec=None,
            mvtec_categories=[],
            visa=str(root),
            visa_categories=["part"],
            n_boot=0,
            conformal_v1=False,
            label="visa",
            seed=0,
            **common,
        )
    )
    out = studies.seeds_study(
        types.SimpleNamespace(
            root=str(in_tmp / "runs"), seeds=[1, 2], visa=str(root), visa_categories=["part"], **common
        )
    )
    rs = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in rs] == [1, 2] and all(r["dataset"] == "part" for r in rs)
    assert len({r["dataset_version"] for r in rs}) == 2  # the calibration split follows the seed
    text = report.visaseeds_block(in_tmp / "runs")
    assert "| part | pixel | 3 |" in text and "Seeds 0, 1, 2." in text
    summary = report.blocks(in_tmp / "runs")["visasummary"]
    assert "| part | " in summary and "pixel (" in summary  # only pixel ran, so it is the best detector


def test_mlflow_export_round_trip(in_tmp, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from visionedge import studies
    from visionedge.experiments import Run

    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # a local folder store is enough for this check
    mlflow.set_tracking_uri((in_tmp / "mlruns").as_uri())
    args = types.SimpleNamespace(
        root=str(in_tmp / "runs"), seeds=[3, 4], size=64, detectors=["pixel"], weights=None, random_backbone=None
    )
    out = studies.seeds_study(args)
    run = Run.__new__(Run)
    run.dir, run.meta = out, json.loads((out / "meta.json").read_text())
    logged = run.export_mlflow()
    (r,) = mlflow.search_runs(search_all_experiments=True, output_format="list")
    assert r.data.params["study"] == "seeds" and r.data.params["revision"] == run.meta["revision"]
    assert {"pixel/3/image_auroc", "pixel/4/image_auroc"} <= set(r.data.metrics)
    assert r.data.metrics == pytest.approx(logged)
    names = {a.path for a in mlflow.MlflowClient().list_artifacts(r.info.run_id)}
    assert names == {"checks.json", "meta.json", "results.jsonl"}


def test_visa_table_merges_runs_and_cites_each(in_tmp):
    from visionedge import report

    src = sorted((ROOT / "benchmarks").glob("*-visa"))[0]
    row = json.loads((src / "results.jsonl").read_text().splitlines()[0])
    bench = in_tmp / "benchmarks"
    for name, cats in (("20260101T000000Z-visa", ["candle", "pcb1"]), ("20260102T000000Z-visa", ["pcb1", "cashew"])):
        d = bench / name
        d.mkdir(parents=True)
        shutil.copy(src / "meta.json", d / "meta.json")
        lines = [
            json.dumps({**row, "dataset": c, "detector": "pixel", "image_auroc": 0.5 + i / 10})
            for i, c in enumerate(cats)
        ]
        (d / "results.jsonl").write_text("\n".join(lines))
    text = report.blocks(bench)["visa"]
    data_rows = [line for line in text.splitlines() if line.startswith("| ") and "| pixel |" in line]
    assert [r.split(" | ")[0] for r in data_rows] == ["| candle", "| pcb1", "| cashew"]
    assert "| pcb1 | pixel | 0.500" in text  # the later run wins for pcb1
    assert text.count("Source:") == 2
