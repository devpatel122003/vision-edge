"""Evaluation metrics with explicit undefined values.

A metric that cannot be computed from the data (AUROC on a single class,
precision with no positive predictions, pixel AUROC with missing masks) is
reported as ``None`` with a reason, never as 0 or 1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _ratio(a: int, b: int):
    return None if b == 0 else a / b


def classification(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels, bool)
    pred = np.asarray(scores) > threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    tn = int(np.sum(~pred & ~y))
    fn = int(np.sum(~pred & y))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_normal": tn + fp,
        "n_anomalous": tp + fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        # inspection terms: good parts rejected, bad parts escaping
        "false_rejection_rate": _ratio(fp, fp + tn),
        "escape_rate": _ratio(fn, fn + tp),
    }


def pixel_auroc(masks: list[np.ndarray | None], maps: np.ndarray, labels) -> tuple[float | None, str | None]:
    """Pixel AUROC over all test images; normal images count as all-zero masks.

    Returns (value, reason_if_undefined).
    """
    if any(m is None and y for m, y in zip(masks, labels)):
        return None, "ground-truth mask missing for at least one anomalous image"
    if not any(labels):
        return None, "no anomalous images"
    gt = np.concatenate([(np.zeros(mp.shape, bool) if m is None else m).ravel() for m, mp in zip(masks, maps)])
    if gt.all() or not gt.any():
        return None, "masks contain a single class"
    return float(roc_auc_score(gt, maps.ravel())), None


def bootstrap(labels, scores, threshold: float, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile intervals from resampling whole images with replacement.

    Resampling is stratified by label so each replicate keeps the original
    class counts; replicates where a metric is undefined are dropped and the
    number kept is reported.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(labels, bool)
    s = np.asarray(scores, float)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    vals: dict[str, list[float]] = {"image_auroc": [], "recall": [], "false_rejection_rate": [], "precision": []}
    for _ in range(n_boot):
        idx = np.r_[
            rng.choice(pos, len(pos)) if len(pos) else [], rng.choice(neg, len(neg)) if len(neg) else []
        ].astype(int)
        a = auroc(y[idx], s[idx])
        c = classification(y[idx], s[idx], threshold)
        for k, v in (
            ("image_auroc", a),
            ("recall", c["recall"]),
            ("false_rejection_rate", c["false_rejection_rate"]),
            ("precision", c["precision"]),
        ):
            if v is not None:
                vals[k].append(v)
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {
        k: (
            {"low": float(np.percentile(v, q[0])), "high": float(np.percentile(v, q[1])), "kept": len(v)} if v else None
        )
        for k, v in vals.items()
    } | {"n_boot": n_boot, "level": level, "seed": seed}
