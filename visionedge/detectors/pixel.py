"""Mean-image pixel residual baseline (unchanged from v1).

The model is the per-pixel mean of the normal training images. The map is the
absolute difference from that mean, averaged over RGB. It has no notion of
alignment or illumination, which is exactly what the shift study probes.
"""

from __future__ import annotations

import numpy as np

from .base import Detector, timed


class PixelMean(Detector):
    kind = "pixel"

    def fit(self, batches):
        total, count = None, 0
        for x in batches:
            total = x.sum(0) + (0 if total is None else total)
            count += len(x)
        if not count:
            raise ValueError("no normal training images")
        self.mean = (total / count).astype(np.float32)
        return self

    def _raw_maps(self, x, t):
        with timed(t, "search"):
            return np.mean(np.abs(x - self.mean), axis=3)

    def describe(self):
        return {"features": "raw RGB at input resolution", "memory": "one mean image"}

    def state(self):
        return {"mean": self.mean}

    def load_state(self, arrays):
        self.mean = np.asarray(arrays["mean"], np.float32)
        return self
