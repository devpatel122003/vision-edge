"""Threshold selection from held-out normal images only.

The functions here take normal calibration scores and nothing else, so test
labels cannot influence the threshold by construction.

Two rules:

``conformal`` (default). With n calibration scores and a target false
rejection rate alpha, use the k-th smallest score, k = ceil((n + 1)(1 - alpha)).
If calibration and future normal scores are exchangeable, the chance that a
new normal image scores above the k-th order statistic is (n + 1 - k)/(n + 1),
which is at most alpha. When k > n the target cannot be met with this many
images; the maximum is used and the guaranteed rate is 1/(n + 1).

``percentile95-legacy``. The v1 rule, ``np.percentile(scores, 95)``. With
n = 6 it interpolates between the 5th and 6th smallest scores, so the expected
false rejection rate of a new normal image lies between 1/7 and 2/7
(14.3% to 28.6%), not 5%.
"""

from __future__ import annotations

import math

import numpy as np


def min_calibration_size(alpha: float) -> int:
    """Smallest n for which the conformal rule can guarantee rate <= alpha."""
    return math.ceil(1 / alpha) - 1


def expected_frr_bounds(n: int, threshold_rank: float) -> tuple[float, float]:
    """Expected false rejection rate for a threshold at a (possibly fractional) 1-indexed rank."""
    lo_rank, hi_rank = math.floor(threshold_rank), math.ceil(threshold_rank)
    return ((n + 1 - hi_rank) / (n + 1), (n + 1 - lo_rank) / (n + 1))


def calibrate(normal_scores, rule: str = "conformal", alpha: float = 0.05) -> dict:
    s = np.sort(np.asarray(normal_scores, np.float64))
    n = len(s)
    if n == 0:
        raise ValueError("calibration needs at least one normal validation score")
    if not np.all(np.isfinite(s)):
        raise ValueError("calibration scores contain NaN or infinity")
    out = {"rule": rule, "n": n, "alpha": alpha, "warning": None}
    if rule == "conformal":
        k = math.ceil((n + 1) * (1 - alpha))
        if k > n:
            k = n
            out["warning"] = (
                f"{n} calibration images cannot support a {alpha:.0%} false rejection target; "
                f"need at least {min_calibration_size(alpha)}. Using the maximum: "
                f"expected rate {1 / (n + 1):.1%}."
            )
        out["threshold"] = float(s[k - 1])
        out["rank"] = k
    elif rule == "percentile95-legacy":
        out["threshold"] = float(np.percentile(s, 95))
        out["rank"] = 1 + 0.95 * (n - 1)
        if n < min_calibration_size(0.05):
            out["warning"] = (
                f"legacy 95th percentile of {n} scores: expected false rejection between "
                f"{expected_frr_bounds(n, out['rank'])[0]:.1%} and {expected_frr_bounds(n, out['rank'])[1]:.1%}"
            )
    else:
        raise ValueError(f"unknown calibration rule {rule}")
    out["expected_frr"] = expected_frr_bounds(n, out["rank"])
    return out
