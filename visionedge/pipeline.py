"""Fit, calibrate and evaluate detectors on a validated dataset."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import bundle, calibration, data, detectors, features, imageio, metrics
from .experiments import peak_rss_kib
from .inference import Engine, batches


def load_images(paths: list[Path], size: int) -> np.ndarray:
    return np.stack([imageio.read(p, size) for p in paths])


def image_batches(paths: list[Path], size: int, n: int):
    for group in batches(paths, n):
        yield load_images(group, size)


def build(kind: str, size: int = 128, weights: str | None = None, random_init_seed: int | None = None, **cfg):
    det = detectors.create(kind, size=size, **cfg)
    if det.needs_backbone:
        resnet, prov = features.load_resnet18(weights, random_init_seed=random_init_seed)
        det.attach(resnet, prov)
    return det


def fit(
    ds: data.Dataset,
    kind: str,
    size: int = 128,
    weights: str | None = None,
    random_init_seed: int | None = None,
    batch: int = 8,
    rule: str = "conformal",
    alpha: float = 0.05,
    **cfg,
):
    """Fit on the train split, calibrate on the val split. Test data is never read here."""
    det = build(kind, size, weights, random_init_seed, **cfg)
    t0 = time.perf_counter()
    det.fit(image_batches(ds.paths("train"), size, batch))
    fit_s = time.perf_counter() - t0
    val_scores = np.concatenate([det.score_batch(x) for x in image_batches(ds.paths("val"), size, batch)])
    cal = calibration.calibrate(val_scores, rule=rule, alpha=alpha)
    cal["val_scores"] = [float(v) for v in val_scores]
    det.threshold = cal["threshold"]
    det.fit_seconds = fit_s
    return det, cal


def save(path: Path, det, cal: dict, ds: data.Dataset, extra: dict | None = None) -> dict:
    return bundle.save(
        path,
        det,
        cal,
        {
            "dataset": ds.name,
            "dataset_version": ds.version,
            "split_policy": ds.split_policy,
            "fit_seconds": getattr(det, "fit_seconds", None),
            **(extra or {}),
        },
    )


def engine_from(det, meta: dict) -> Engine:
    """An Engine around an in-memory detector, so evaluation uses the serving path."""
    eng = Engine.__new__(Engine)
    eng.detector, eng.meta = det, meta
    eng.size, eng.threshold = det.size, float(meta["threshold"])
    eng.limits, eng.backend = imageio.DEFAULT_LIMITS, "torch"
    return eng


def summarise_times(times: list[dict], n_images: int) -> dict:
    keys = [k for k in ("decode", "transform", "embed", "search", "post") if any(k in t for t in times)]
    arr = np.array([[t.get(k, 0.0) for k in keys] for t in times])
    total = arr.sum(1)
    return {
        "stages": keys,
        "stage_ms_p50": dict(zip(keys, np.percentile(arr, 50, axis=0).tolist())),
        "stage_ms_p95": dict(zip(keys, np.percentile(arr, 95, axis=0).tolist())),
        "batch_ms_p50": float(np.percentile(total, 50)),
        "batch_ms_p95": float(np.percentile(total, 95)),
        "n_batches": len(times),
        "images_per_sec": n_images * 1000 / float(total.sum()),
    }


def evaluate(
    engine: Engine, ds: data.Dataset, batch: int = 8, n_boot: int = 1000, keep_maps: bool = False, warmup: bool = True
) -> dict:
    test = ds.split("test")
    paths = [s.abspath(ds.root) for s in test]
    labels = np.array([s.label for s in test])
    if warmup:
        engine.run_paths(paths[:batch])
    scores, maps, times = [], [], []
    for group in batches(paths, batch):
        r = engine.run_paths(group)
        scores.append(r.scores)
        maps.append(r.maps)
        times.append(r.timings)
    scores = np.concatenate(scores)
    maps = np.concatenate(maps)
    masks = [imageio.read_mask(s.maskpath(ds.root), engine.size) if s.mask else None for s in test]
    img_auc = metrics.auroc(labels, scores)
    pix_auc, pix_reason = metrics.pixel_auroc(masks, maps, labels)
    cls = metrics.classification(labels, scores, engine.threshold)
    flagged = scores > engine.threshold
    per_defect = {}
    for d in sorted({s.defect for s in test}):
        idx = [i for i, s in enumerate(test) if s.defect == d]
        per_defect[d] = {"n": len(idx), "flagged": int(flagged[idx].sum())}
    out = {
        "dataset": ds.name,
        "dataset_version": ds.version,
        "source": ds.source,
        "detector": engine.meta["kind"],
        "batch": batch,
        "threshold": engine.threshold,
        "calibration_rule": engine.meta.get("calibration", {}).get("rule"),
        "n_val": engine.meta.get("calibration", {}).get("n"),
        "image_auroc": img_auc,
        "image_auroc_undefined": None if img_auc is not None else "test split has a single class",
        "pixel_auroc": pix_auc,
        "pixel_auroc_undefined": pix_reason,
        **cls,
        "false_positive_ids": [s.id for s, f in zip(test, flagged) if f and s.label == 0],
        "false_negative_ids": [s.id for s, f in zip(test, flagged) if not f and s.label == 1],
        "per_defect": per_defect,
        "bootstrap": metrics.bootstrap(labels, scores, engine.threshold, n_boot=n_boot) if n_boot else None,
        "timing": summarise_times(times, len(paths)),
        "peak_rss_kib": peak_rss_kib(),  # whole-process high-water mark so far
        "state_bytes": engine.detector.bank_bytes(),
        "smoke_test_only": bool((engine.meta.get("backbone") or {}).get("smoke_test_only")),
    }
    if keep_maps:
        out["_scores"], out["_maps"], out["_ids"] = scores, maps, [s.id for s in test]
    return out
