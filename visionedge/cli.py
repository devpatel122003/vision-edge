"""``python -m visionedge <command>``

generate   write synthetic data (v1, v2 or one-factor shift sets)
fit        fit and calibrate a detector on a dataset folder, save a bundle
evaluate   evaluate a bundle on a dataset's test split
score      batch inference on image files (JSON lines on stdout)
export     export a bundle's feature extractor to ONNX and report parity
serve      local FastAPI service
quality | calibration | shift | bench    experiments written to run directories
report     regenerate tables and plots from committed benchmark results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import bundle, data, features, imageio, synthetic


def _common(p):
    p.add_argument("--weights", help=f"path to {features.RESNET18_FILE} (or set VISIONEDGE_WEIGHTS)")
    p.add_argument(
        "--random-backbone",
        type=int,
        metavar="SEED",
        help="random-init backbone; smoke tests only, results are not meaningful",
    )
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=7)


def _dataset(args) -> data.Dataset:
    if args.visa:
        return data.load_visa(Path(args.visa), args.category, seed=args.seed)
    policy = "legacy-v1" if args.legacy_split else "hash"
    return data.load_folder(
        Path(args.data), category=args.category, split_policy=policy, val_fraction=args.val_fraction, seed=args.seed
    )


def _data_args(p):
    p.add_argument("--data", help="dataset folder (MVTec AD layout)")
    p.add_argument("--visa", help="VisA root (uses split_csv/1cls.csv)")
    p.add_argument("--category")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--legacy-split", action="store_true", help="v1 rule: first 1/5 of sorted train files")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m visionedge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("kind", choices=["v1", "v2", "shift"])
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--factor", choices=sorted(synthetic.SHIFT_LEVELS))

    f = sub.add_parser("fit")
    _common(f)
    _data_args(f)
    f.add_argument("--detector", default="pixel")
    f.add_argument("--budget", type=int)
    f.add_argument("--rule", default="conformal", choices=["conformal", "percentile95-legacy"])
    f.add_argument("--alpha", type=float, default=0.05)
    f.add_argument("--out", type=Path, required=True)

    e = sub.add_parser("evaluate")
    _data_args(e)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--bundle", type=Path, required=True)
    e.add_argument("--weights")
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--n-boot", type=int, default=1000)

    s = sub.add_parser("score")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--weights")
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("files", nargs="+", type=Path)

    x = sub.add_parser("export")
    _data_args(x)
    x.add_argument("--seed", type=int, default=7)
    x.add_argument("--bundle", type=Path, required=True)
    x.add_argument("--weights")
    x.add_argument("--out", type=Path, default=Path("artifacts/features.onnx"))

    v = sub.add_parser("serve")
    v.add_argument("--bundle", type=Path, required=True)
    v.add_argument("--weights")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)

    for name in ("quality", "calibration", "shift", "seeds", "drift", "bench", "onnx"):
        q = sub.add_parser(name)
        _common(q)
        q.add_argument("--root", default="runs", help="parent folder for the run directory")
        q.add_argument(
            "--detectors",
            nargs="+",
            default=["pixel", "pixel-aligned", "patch-v1", "patchcore", "patchcore-ref", "padim", "autoencoder"],
        )
        q.add_argument("--alpha", type=float, default=0.05)
        q.add_argument("--n-boot", type=int, default=1000)
        q.add_argument("--mlflow", action="store_true", help="also log the run to MLflow if installed")
        if name == "quality":
            q.add_argument("--synthetic", nargs="*", default=["v1", "v2"], choices=["v1", "v2"])
            q.add_argument("--mvtec", help="MVTec AD root containing category folders")
            q.add_argument("--mvtec-categories", nargs="*", default=[])
            q.add_argument("--visa", help="VisA root")
            q.add_argument("--visa-categories", nargs="*", default=[])
            q.add_argument("--workdir", help="where synthetic data is generated (default: inside the run)")
            q.add_argument("--conformal-v1", action="store_true", help="use the conformal rule on v1 too")
            q.add_argument("--label", default="quality", help="run directory suffix, e.g. visa for real-data runs")
        if name == "calibration":
            q.add_argument("--sizes", nargs="+", type=int, default=[6, 19, 40])
            q.add_argument("--draws", type=int, default=500)
        if name == "drift":
            q.add_argument("--visa", required=True, help="VisA root")
            q.add_argument("--visa-categories", nargs="+", required=True)
            q.add_argument("--bundles", help="reuse bundles from a quality --label visa run (its _bundles folder)")
        if name == "seeds":
            q.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 9, 10, 11])
            q.add_argument("--visa", help="VisA root: run the seeds on real images instead of synthetic v2")
            q.add_argument("--visa-categories", nargs="+", default=["candle", "capsules", "pcb1"])
        if name == "shift":
            q.add_argument("--factors", nargs="+", default=sorted(synthetic.SHIFT_LEVELS))
            q.add_argument("--n-shift", type=int, default=40)
            q.add_argument(
                "--n-recal", type=int, default=40, help="good images per shifted level for recalibration (0 = off)"
            )
        if name == "bench":
            q.add_argument("--profile", choices=["smoke", "full"], default="smoke")
            q.add_argument("--repeats", type=int)
            q.add_argument("--threads", type=int, default=2)
            q.add_argument("--timeout", type=int, default=900, help="seconds per subprocess")

    r = sub.add_parser("report")
    r.add_argument("--benchmarks", type=Path, default=Path("benchmarks"))
    r.add_argument("--check", action="store_true", help="fail if generated docs are out of date")

    a = ap.parse_args(argv)
    try:
        return _dispatch(a)
    except (data.DataError, bundle.BundleError, features.WeightsError, imageio.ImageError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _dispatch(a) -> int:
    from . import pipeline

    if a.cmd == "generate":
        if a.kind == "v1":
            synthetic.generate_v1(a.out, seed=a.seed if a.seed != 7 else 42)
        elif a.kind == "v2":
            synthetic.generate_v2(a.out, seed=a.seed)
        else:
            if not a.factor:
                raise SystemExit("--factor is required for shift")
            synthetic.generate_shift(a.out, a.factor, seed=a.seed)
        print(a.out)
        return 0
    if a.cmd == "fit":
        ds = _dataset(a)
        print(json.dumps(data.validate(ds)))
        cfg = {"budget": a.budget} if a.budget else {}
        det, cal = pipeline.fit(
            ds,
            a.detector,
            size=a.size,
            weights=a.weights,
            random_init_seed=a.random_backbone,
            rule=a.rule,
            alpha=a.alpha,
            **cfg,
        )
        meta = pipeline.save(a.out, det, cal, ds)
        print(
            json.dumps(
                {
                    "bundle": str(a.out),
                    "threshold": meta["threshold"],
                    "calibration": {k: v for k, v in cal.items() if k != "val_scores"},
                }
            )
        )
        return 0
    if a.cmd == "evaluate":
        from .inference import Engine

        ds = _dataset(a)
        row = pipeline.evaluate(Engine(a.bundle, weights=a.weights), ds, batch=a.batch, n_boot=a.n_boot)
        print(json.dumps(row, indent=1))
        return 0
    if a.cmd == "score":
        from .inference import Engine, batches

        eng = Engine(a.bundle, weights=a.weights)
        for group in batches(a.files, a.batch):
            r = eng.run_paths(group)
            for row in r.rows([str(p) for p in group]):
                print(json.dumps({**row, "model_version": eng.version["model_version"]}))
        return 0
    if a.cmd == "export":
        from .inference import Engine
        from .onnx_parity import parity

        eng = Engine(a.bundle, weights=a.weights)
        print(json.dumps(parity(eng.detector, _dataset(a), a.out), indent=1))
        return 0
    if a.cmd == "serve":
        from .api import serve

        serve(a.bundle, a.weights, a.host, a.port)
        return 0
    if a.cmd in ("quality", "calibration", "shift", "seeds", "drift", "bench", "onnx"):
        from . import bench, onnx_study, studies

        fn = {
            "onnx": onnx_study.run,
            "quality": studies.quality,
            "calibration": studies.calibration_study,
            "shift": studies.shift_study,
            "seeds": studies.seeds_study,
            "drift": studies.drift_study,
            "bench": bench.run,
        }[a.cmd]
        out = fn(a)
        print(f"run directory: {out}")
        if a.mlflow:
            from .experiments import Run

            run = Run.__new__(Run)
            run.dir, run.meta = Path(out), json.loads((Path(out) / "meta.json").read_text())
            run.export_mlflow()
        return 0
    if a.cmd == "report":
        from . import report

        return report.main(a.benchmarks, check=a.check)
    return 1
