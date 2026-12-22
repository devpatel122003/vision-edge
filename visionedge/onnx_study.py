"""ONNX Runtime parity study: export each backbone detector and compare on identical images.

    python -m visionedge onnx --weights resnet18-f37072fd.pth --root benchmarks

For v1 and v2 and each exportable detector, records feature error, heatmap
difference, heatmap peak agreement, score change and classification
disagreements at the frozen threshold. Detectors without an exportable
backbone are recorded with the reason. No timing comparison is made here.
"""

from __future__ import annotations

from pathlib import Path

from . import data, pipeline, synthetic
from .experiments import Run
from .onnx_parity import parity
from .studies import DETECTOR_CFG, available


def run(args) -> Path:
    rn = Run("onnx", Path(args.root), seed=args.seed, extra={"study": "onnx", "opset": 17})
    work = rn.dir / "_data"
    sets = [
        (
            "synthetic-v1",
            data.load_folder(synthetic.generate_v1(work / "synthetic-v1"), split_policy="legacy-v1"),
            "percentile95-legacy",
        ),
        (
            "synthetic-v2",
            data.load_folder(synthetic.generate_v2(work / "synthetic-v2", seed=args.seed), n_val=20, seed=args.seed),
            "conformal",
        ),
    ]
    for name, ds, rule in sets:
        data.validate(ds)
        for kind in args.detectors:
            reason = available(kind, args.weights, args.random_backbone)
            if reason:
                rn.log({"dataset": name, "detector": kind, "skipped": reason})
                continue
            det, _ = pipeline.fit(
                ds,
                kind,
                size=args.size,
                weights=args.weights,
                random_init_seed=args.random_backbone,
                rule=rule,
                **DETECTOR_CFG.get(kind, {}),
            )
            rec = parity(det, ds, rn.dir / "_bundles" / f"{name}-{kind}.onnx")
            if rec.get("exported"):
                rec["onnx"].pop("path", None)  # local path; the hash identifies the file
            rn.log({"dataset": name, "dataset_version": ds.version, **rec})
            print(f"onnx {name} {kind}: {rec.get('classification_disagreements', rec.get('reason'))}", flush=True)
    rn.checks({"same_images_and_bank_for_both_backends": True, "timing_compared": False})
    return rn.dir
