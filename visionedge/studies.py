"""Experiments: detector quality, calibration size and one-factor distribution shifts.

Each study writes to an isolated run directory (see ``experiments.Run``).
Detectors whose optional dependencies or weights are missing are recorded as
skipped with the reason instead of silently dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import calibration, data, features, metrics, pipeline, synthetic
from .experiments import Run

DEFAULT_DETECTORS = ("pixel", "pixel-aligned", "patch-v1", "patchcore", "patchcore-ref", "padim", "autoencoder")
DETECTOR_CFG = {
    "patch-v1": {"budget": 512, "seed": 42},
    "patchcore": {"budget": 1024},
    "patchcore-ref": {"budget": 1024},
    "padim": {"dims": 100},
    "autoencoder": {"epochs": 40},
    "efficientad": {"steps": 1000},  # 1.4% of the paper's 70,000; a CPU step takes seconds
}


def available(kind: str, weights: str | None, random_init_seed: int | None) -> str | None:
    """Return None if the detector can run, else the reason it is skipped."""
    from . import detectors

    cls = detectors.get(kind)
    if cls.needs_torch:
        try:
            features.require_torch()
        except RuntimeError:
            return "PyTorch not installed"
    if cls.needs_backbone and random_init_seed is None:
        try:
            features.check_weights(weights)
        except features.WeightsError:
            return "pretrained ResNet-18 weights not supplied"
    if kind == "efficientad":
        from .detectors.efficientad import missing_inputs

        return missing_inputs()
    if kind == "patchcore-ref":
        try:
            import anomalib  # noqa: F401
        except ImportError:
            return "anomalib not installed (requirements-reference.txt)"
    return None


def datasets_from_args(args, workdir: Path) -> list[data.Dataset]:
    out = []
    for name in args.synthetic:
        if name == "v1":
            out.append(data.load_folder(synthetic.generate_v1(workdir / "synthetic-v1"), split_policy="legacy-v1"))
        elif name == "v2":
            root = synthetic.generate_v2(workdir / "synthetic-v2", seed=args.seed)
            out.append(data.load_folder(root, split_policy="hash", n_val=20, seed=args.seed))
    for cat in args.mvtec_categories:
        out.append(data.load_folder(Path(args.mvtec) / cat, category=cat, source="mvtec_ad", seed=args.seed))
    for cat in args.visa_categories:
        out.append(data.load_visa(Path(args.visa), cat, seed=args.seed))
    return out


def quality(args) -> Path:
    label = getattr(args, "label", None) or "quality"
    run = Run(label, Path(args.root), seed=args.seed, extra={"study": "quality", "size": args.size})
    work = Path(args.workdir) if args.workdir else run.dir / "_data"
    checks = {"datasets": [], "skipped": []}
    for ds in datasets_from_args(args, work):
        report = data.validate(ds)
        ds.write_manifest(run.dir / f"manifest-{ds.name}.json")
        checks["datasets"].append(report)
        rule = "percentile95-legacy" if ds.split_policy == "legacy-v1" and not args.conformal_v1 else "conformal"
        for kind in args.detectors:
            reason = available(kind, args.weights, args.random_backbone)
            if reason:
                checks["skipped"].append({"dataset": ds.name, "detector": kind, "reason": reason})
                run.log({"dataset": ds.name, "detector": kind, "skipped": reason})
                continue
            cfg = dict(DETECTOR_CFG.get(kind, {}))
            det, cal = pipeline.fit(
                ds,
                kind,
                size=args.size,
                weights=args.weights,
                random_init_seed=args.random_backbone,
                rule=rule,
                alpha=args.alpha,
                **cfg,
            )
            bpath = run.dir / "_bundles" / f"{ds.name}-{kind}.npz"
            meta = pipeline.save(bpath, det, cal, ds)
            row = pipeline.evaluate(pipeline.engine_from(det, meta), ds, batch=8, n_boot=args.n_boot)
            row.update(
                {
                    "calibration": {k: v for k, v in cal.items() if k != "val_scores"},
                    "config": meta["config"],
                    "describe": meta["describe"],
                    "backbone": meta["backbone"],
                    "fit_seconds": meta["fit_seconds"],
                }
            )
            run.log(row)
            print(
                json.dumps(
                    {k: row[k] for k in ("dataset", "detector", "image_auroc", "pixel_auroc", "fp", "fn", "threshold")}
                ),
                flush=True,
            )
    run.checks(checks)
    return run.dir


def calibration_study(args) -> Path:
    """How much does the threshold, and so the false rejection rate, move with n calibration images?

    One detector fit on a fixed training set; calibration subsets of size n are
    drawn repeatedly from a disjoint pool of normal images; each threshold is
    applied to the same test set.
    """
    run = Run("calibration", Path(args.root), seed=args.seed, extra={"study": "calibration"})
    root = synthetic.generate_v2(run.dir / "_data" / "synthetic-v2-cal", seed=args.seed, n_train=120)
    ds = data.load_folder(root, split_policy="hash", n_val=40, seed=args.seed)
    data.validate(ds)
    ds.write_manifest(run.dir / "manifest.json")
    rng = np.random.default_rng(args.seed)
    for kind in args.detectors:
        reason = available(kind, args.weights, args.random_backbone)
        if reason:
            run.log({"detector": kind, "skipped": reason})
            continue
        det, cal = pipeline.fit(
            ds,
            kind,
            size=args.size,
            weights=args.weights,
            random_init_seed=args.random_backbone,
            **DETECTOR_CFG.get(kind, {}),
        )
        pool = np.array(cal["val_scores"])
        meta = pipeline.save(run.dir / "_bundles" / f"{kind}.npz", det, cal, ds)
        ev = pipeline.evaluate(pipeline.engine_from(det, meta), ds, n_boot=0, keep_maps=True)
        test = ds.split("test")
        y = np.array([s.label for s in test])
        scores = ev["_scores"]
        for n in args.sizes:
            for rule in ("percentile95-legacy", "conformal"):
                frr, rec = [], []
                for _ in range(args.draws):
                    sub = rng.choice(pool, size=min(n, len(pool)), replace=False)
                    thr = calibration.calibrate(sub, rule=rule, alpha=args.alpha)["threshold"]
                    c = metrics.classification(y, scores, thr)
                    frr.append(c["false_rejection_rate"])
                    rec.append(c["recall"])
                c0 = calibration.calibrate(pool[:n], rule=rule, alpha=args.alpha)
                run.log(
                    {
                        "detector": kind,
                        "n_cal": n,
                        "rule": rule,
                        "draws": args.draws,
                        "pool": len(pool),
                        "n_test_normal": int((y == 0).sum()),
                        "n_test_anomalous": int(y.sum()),
                        "frr_mean": float(np.mean(frr)),
                        "frr_p5": float(np.percentile(frr, 5)),
                        "frr_p95": float(np.percentile(frr, 95)),
                        "recall_mean": float(np.mean(rec)),
                        "recall_p5": float(np.percentile(rec, 5)),
                        "recall_p95": float(np.percentile(rec, 95)),
                        "expected_frr": c0["expected_frr"],
                        "warning": c0["warning"],
                    }
                )
        print(f"calibration study: {kind} done", flush=True)
    run.checks({"pool_disjoint_from_train": True, "test_labels_used_for_threshold": False})
    return run.dir


def shift_study(args) -> Path:
    run = Run("shift", Path(args.root), seed=args.seed, extra={"study": "shift", "factors": args.factors})
    work = run.dir / "_data"
    train_root = synthetic.generate_v2(work / "synthetic-v2", seed=args.seed)
    ds = data.load_folder(train_root, split_policy="hash", n_val=20, seed=args.seed)
    data.validate(ds)
    ds.write_manifest(run.dir / "manifest-train.json")
    fitted = {}
    for kind in args.detectors:
        reason = available(kind, args.weights, args.random_backbone)
        if reason:
            run.log({"detector": kind, "skipped": reason})
            continue
        det, cal = pipeline.fit(
            ds,
            kind,
            size=args.size,
            weights=args.weights,
            random_init_seed=args.random_backbone,
            **DETECTOR_CFG.get(kind, {}),
        )
        meta = pipeline.save(run.dir / "_bundles" / f"{kind}.npz", det, cal, ds)
        fitted[kind] = pipeline.engine_from(det, meta)
    for factor in args.factors:
        recal = {}
        if args.n_recal:
            # A separate draw from the same shifted condition: good parts only, a
            # different seed, so no recalibration image is also a test image.
            for level, folder in synthetic.generate_shift(
                work / "recal", factor, seed=args.seed + 200, n_good=args.n_recal, n_scratch=0
            ):
                recal[level] = sorted((folder / "test" / "good").glob("*.png"))
        for level, folder in synthetic.generate_shift(
            work / "shift", factor, seed=args.seed + 100, n_good=args.n_shift, n_scratch=args.n_shift
        ):
            tds = data.load_folder(folder, category=f"{factor}", split_policy="hash")
            recal_paths = recal.get(level, [])
            y = np.array([s.label for s in tds.split("test")])
            for eng in fitted.values():
                row = pipeline.evaluate(eng, tds, batch=8, n_boot=args.n_boot, warmup=False, keep_maps=True)
                extra = {}
                if recal_paths:
                    # Same model, new threshold: the conformal rule applied to good parts
                    # captured under the new condition (never the test images).
                    rs = np.concatenate(
                        [
                            eng.run_arrays(pipeline.load_images(recal_paths[i : i + 8], eng.size)).scores
                            for i in range(0, len(recal_paths), 8)
                        ]
                    )
                    c = calibration.calibrate(rs, rule="conformal", alpha=args.alpha)
                    m = metrics.classification(y, row["_scores"], c["threshold"])
                    extra = {
                        "recal_n": len(recal_paths),
                        "recal_threshold": c["threshold"],
                        "recal_false_rejection_rate": m["false_rejection_rate"],
                        "recal_recall": m["recall"],
                        "recal_warning": c["warning"],
                    }
                keep = (
                    "detector",
                    "threshold",
                    "image_auroc",
                    "pixel_auroc",
                    "tp",
                    "fp",
                    "tn",
                    "fn",
                    "n_normal",
                    "n_anomalous",
                    "false_rejection_rate",
                    "recall",
                    "precision",
                    "bootstrap",
                )
                run.log(
                    {
                        "factor": factor,
                        "level": level,
                        "dataset_version": tds.version,
                        **{k: row[k] for k in keep},
                        **extra,
                    }
                )
            print(f"shift {factor} {level} done", flush=True)
    run.checks(
        {
            "one_factor_at_a_time": True,
            "thresholds_frozen_from_nominal_val": True,
            "recalibration_images_disjoint_from_test": True,
            "recalibration_changes_threshold_only": True,
        }
    )
    return run.dir


def seeds_study(args) -> Path:
    """How much do the synthetic-v2 results move with the seed?

    For each seed, a fresh synthetic-v2 set is drawn (new nuisance and scratch
    parameters) and every detector is refit with that seed (coreset start,
    random feature subsets, autoencoder initialisation). The pretrained backbone
    is the same throughout. Thresholds are calibrated per seed on that seed's
    normal validation images.
    """
    visa = getattr(args, "visa", None)
    if visa:
        return _visa_seeds(args)
    run = Run("seeds", Path(args.root), seed=args.seeds[0], extra={"study": "seeds", "seeds": args.seeds})
    for seed in args.seeds:
        root = synthetic.generate_v2(run.dir / "_data" / f"synthetic-v2-{seed}", seed=seed)
        ds = data.load_folder(root, split_policy="hash", n_val=20, seed=seed)
        data.validate(ds)
        for kind in args.detectors:
            reason = available(kind, args.weights, args.random_backbone)
            if reason:
                if seed == args.seeds[0]:
                    run.log({"detector": kind, "skipped": reason})
                continue
            cfg = {**DETECTOR_CFG.get(kind, {}), "seed": seed}
            det, cal = pipeline.fit(
                ds, kind, size=args.size, weights=args.weights, random_init_seed=args.random_backbone, **cfg
            )
            meta = pipeline.save(run.dir / "_bundles" / f"{seed}-{kind}.npz", det, cal, ds)
            row = pipeline.evaluate(pipeline.engine_from(det, meta), ds, batch=8, n_boot=0, warmup=False)
            keep = (
                "detector",
                "image_auroc",
                "pixel_auroc",
                "false_rejection_rate",
                "recall",
                "n_normal",
                "n_anomalous",
            )
            run.log({"seed": seed, "dataset_version": ds.version, **{k: row[k] for k in keep}})
        print(f"seed {seed} done", flush=True)
    run.checks({"fresh_data_per_seed": True, "detector_seed_follows_data_seed": True, "backbone_fixed": True})
    return run.dir


def _visa_seeds(args) -> Path:
    """Seed spread on real VisA images.

    The VisA images and test split are fixed. What a seed changes is which
    training images are reserved for calibration (hash split), and each
    detector's own randomness (coreset start, PaDiM feature subset,
    autoencoder initialisation). Seed 7 is the main VisA run; run the other
    seeds here and the report merges them.
    """
    run = Run(
        "visaseeds",
        Path(args.root),
        seed=args.seeds[0],
        extra={"study": "visaseeds", "seeds": args.seeds, "size": args.size},
    )
    keep = ("detector", "image_auroc", "pixel_auroc", "false_rejection_rate", "recall", "n_normal", "n_anomalous")
    for seed in args.seeds:
        for cat in args.visa_categories:
            ds = data.load_visa(Path(args.visa), cat, seed=seed)
            data.validate(ds)
            for kind in args.detectors:
                reason = available(kind, args.weights, args.random_backbone)
                if reason:
                    run.log({"seed": seed, "dataset": cat, "detector": kind, "skipped": reason})
                    continue
                cfg = {**DETECTOR_CFG.get(kind, {}), "seed": seed}
                det, cal = pipeline.fit(
                    ds, kind, size=args.size, weights=args.weights, random_init_seed=args.random_backbone, **cfg
                )
                meta = pipeline.save(run.dir / "_bundles" / f"{seed}-{cat}-{kind}.npz", det, cal, ds)
                row = pipeline.evaluate(pipeline.engine_from(det, meta), ds, batch=8, n_boot=0, warmup=False)
                run.log(
                    {
                        "seed": seed,
                        "dataset": cat,
                        "dataset_version": ds.version,
                        "n_calibration": cal["n"],
                        **{k: row[k] for k in keep},
                    }
                )
            print(f"seed {seed} {cat} done", flush=True)
    run.checks({"test_split_fixed": True, "calibration_split_follows_seed": True, "backbone_fixed": True})
    return run.dir


def _half(sample_id: str, seed: int) -> int:
    """Stable 0/1 assignment of a test image to one of two recalibration folds."""
    import hashlib

    return hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[0] & 1


def drift_study(args) -> Path:
    """Do the test-split good images score like the calibration images?

    For each VisA category and detector: compare the bundle's calibration
    scores (normal images reserved from the train split) with the scores of
    the test split's normal images. ``drift_auc`` is the probability that a
    test normal scores above a calibration normal (0.5 means no difference).
    Then recalibrate with the conformal rule on one half of the test normals
    and measure false rejection on the other half, both ways round. If the
    false rejection rate returns to about the target, the excess was a moved
    score scale between the two splits, not a weak detector.

    Bundles from an earlier ``quality --label visa`` run are reused when
    ``--bundles`` points at them and their dataset version matches; otherwise
    each detector is fitted here.
    """
    run = Run("drift", Path(args.root), seed=args.seed, extra={"study": "drift", "size": args.size})
    for cat in args.visa_categories:
        ds = data.load_visa(Path(args.visa), cat, seed=args.seed)
        data.validate(ds)
        ds.write_manifest(run.dir / f"manifest-{cat}.json")
        test = ds.split("test")
        ids = [s.id for s in test]
        y = np.array([s.label for s in test])
        fold = np.array([_half(i, args.seed) for i in ids])
        for kind in args.detectors:
            reason = available(kind, args.weights, args.random_backbone)
            if reason:
                run.log({"dataset": cat, "detector": kind, "skipped": reason})
                continue
            reused = None
            if args.bundles:
                cand = Path(args.bundles) / f"{cat}-{kind}.npz"
                if cand.exists():
                    eng = pipeline.Engine(cand, weights=args.weights)
                    if eng.meta.get("dataset_version") == ds.version:
                        reused, meta = cand.name, eng.meta
            if reused is None:
                det, cal = pipeline.fit(
                    ds,
                    kind,
                    size=args.size,
                    weights=args.weights,
                    random_init_seed=args.random_backbone,
                    alpha=args.alpha,
                    **DETECTOR_CFG.get(kind, {}),
                )
                meta = pipeline.save(run.dir / "_bundles" / f"{cat}-{kind}.npz", det, cal, ds)
                eng = pipeline.engine_from(det, meta)
            val = np.asarray(meta["calibration"]["val_scores"], float)
            ev = pipeline.evaluate(eng, ds, batch=8, n_boot=0, keep_maps=True, warmup=False)
            assert ev["_ids"] == ids
            scores = ev["_scores"]
            normal = scores[y == 0]
            frozen = metrics.classification(y, scores, eng.threshold)
            frr, rec, thr = [], [], []
            for k in (0, 1):
                recal = (y == 0) & (fold == k)
                held = ((y == 0) & (fold != k)) | (y == 1)
                c = calibration.calibrate(scores[recal], rule="conformal", alpha=args.alpha)
                m = metrics.classification(y[held], scores[held], c["threshold"])
                frr.append(m["false_rejection_rate"])
                rec.append(m["recall"])
                thr.append(c["threshold"])
            run.log(
                {
                    "dataset": cat,
                    "dataset_version": ds.version,
                    "detector": kind,
                    "bundle_reused": reused,
                    "n_cal": len(val),
                    "n_test_normal": int((y == 0).sum()),
                    "n_test_anomalous": int(y.sum()),
                    "drift_auc": metrics.auroc(np.r_[np.zeros(len(val)), np.ones(len(normal))], np.r_[val, normal]),
                    "cal_median": float(np.median(val)),
                    "test_normal_median": float(np.median(normal)),
                    "threshold": eng.threshold,
                    "frr_frozen": frozen["false_rejection_rate"],
                    "recall_frozen": frozen["recall"],
                    "recal_thresholds": thr,
                    "frr_recal": float(np.mean(frr)),
                    "recall_recal": float(np.mean(rec)),
                    "fold_sizes": [int(((y == 0) & (fold == k)).sum()) for k in (0, 1)],
                }
            )
            print(f"drift {cat} {kind} done", flush=True)
    run.checks(
        {
            "recalibration_uses_test_normals_only": True,
            "two_fold_recalibration_held_out_evaluation": True,
            "anomalous_images_never_used_for_thresholds": True,
        }
    )
    return run.dir
