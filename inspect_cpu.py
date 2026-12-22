"""Original command-line entry point, kept compatible.

    python inspect_cpu.py                         # synthetic v1 data + pixel baseline
    python inspect_cpu.py --weights resnet18-f37072fd.pth --export   # + patch-v1 and ONNX parity
    python inspect_cpu.py --category /path/to/mvtec/bottle --weights ...

It reproduces the first published experiment exactly: synthetic v1 data,
the legacy split (first 1/5 of sorted training files held out for
calibration) and the legacy 95th-percentile threshold. Generated data goes to
./synthetic and bundles, manifest and ONNX files to ./artifacts (both
git-ignored). The newer experiments live in ``python -m visionedge``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from visionedge import data, features, pipeline, synthetic
from visionedge.onnx_parity import parity


def legacy_row(r: dict) -> dict:
    """Map a v2 evaluation record onto the field names of the original results.jsonl."""
    t = r["timing"]
    return {
        "dataset": r["dataset"],
        "method": r["detector"],
        "threshold": r["threshold"],
        "batch": r["batch"],
        "image_auc": r["image_auroc"],
        "pixel_auc": r["pixel_auroc"],
        "precision": r["precision"],
        "recall": r["recall"],
        "false_positives": [i.rsplit("/", 1)[-1] + ".png" for i in r["false_positive_ids"]],
        "stage_ms": t["stage_ms_p50"],
        "stage_ms_p95": t["stage_ms_p95"],
        "batch_ms": [t["batch_ms_p50"], t["batch_ms_p95"]],
        "images_sec": t["images_per_sec"],
        "peak_kib": r["peak_rss_kib"],
        "bank_bytes": r["state_bytes"],
        "fp": r["fp"],
        "tn": r["tn"],
        "tp": r["tp"],
        "fn": r["fn"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", type=Path, help="local MVTec AD category folder, e.g. /data/mvtec/bottle")
    p.add_argument("--weights", help=f"path to {features.RESNET18_FILE}; enables the patch-v1 detector")
    p.add_argument("--budget", type=int, default=512, help="patch-v1 memory bank size")
    p.add_argument("--batch", type=int, default=8, help="batch size for fitting")
    p.add_argument("--export", action="store_true", help="export the feature extractor to ONNX and check parity")
    p.add_argument("--out", type=Path, default=Path("artifacts"), help="where bundles and the manifest go")
    a = p.parse_args(argv)

    root = a.category or Path("synthetic")
    if not a.category:
        synthetic.generate_v1(root)
        ds = data.load_folder(root, split_policy="legacy-v1")
    else:
        ds = data.load_folder(root, split_policy="hash", seed=0)
    try:
        report = data.validate(ds)
    except data.DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    ds.write_manifest(a.out / "manifest.json")
    print(json.dumps({"data": report}), flush=True)

    kinds = ["pixel"] + (["patch-v1"] if a.weights else [])
    for kind in kinds:
        cfg = {"budget": a.budget, "seed": 42} if kind == "patch-v1" else {}
        try:
            det, cal = pipeline.fit(ds, kind, weights=a.weights, batch=a.batch, rule="percentile95-legacy", **cfg)
        except (features.WeightsError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        meta = pipeline.save(a.out / f"{kind}.npz", det, cal, ds)
        eng = pipeline.engine_from(det, meta)
        for n in (1, 8):
            print(json.dumps(legacy_row(pipeline.evaluate(eng, ds, batch=n, n_boot=0))), flush=True)
        if kind != "pixel" and a.export:
            print(json.dumps(parity(det, ds, a.out / "features.onnx")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
