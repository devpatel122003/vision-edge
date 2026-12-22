"""PaDiM (Defard et al., 2020) on ResNet-18.

layer1..layer3 features (no pooling) are upsampled with nearest neighbour to
layer1's grid and concatenated (448 channels), a seeded random subset of
``dims`` channels is kept, and a Gaussian is fitted at every grid position.
The map is the Mahalanobis distance to that position's Gaussian.
"""

from __future__ import annotations

import numpy as np

from .. import features
from .base import Detector, timed


class PaDiM(Detector):
    kind = "padim"
    needs_backbone = True
    needs_torch = True

    def __init__(self, size=128, seed=0, dims=100, eps=0.01, **cfg):
        super().__init__(size=size, seed=seed, dims=int(dims), eps=float(eps), **cfg)
        self.dims, self.eps = int(dims), float(eps)

    def feature_net(self, resnet):
        return features.make_feature_net(resnet, ("layer1", "layer2", "layer3"), pool=1, upsample="nearest")

    def fit(self, batches):
        s1 = s2 = None
        n = 0
        for x in batches:
            y = self.embed(x)
            if s1 is None:
                rng = np.random.default_rng(self.seed)
                self.idx = np.sort(rng.choice(y.shape[-1], self.dims, replace=False))
            y = y[..., self.idx].astype(np.float64)  # N,h,w,d
            s1 = y.sum(0) + (0 if s1 is None else s1)
            s2 = np.einsum("nhwi,nhwj->hwij", y, y) + (0 if s2 is None else s2)
            n += len(y)
        if n < 2:
            raise ValueError("PaDiM needs at least two normal training images")
        mean = s1 / n
        cov = (s2 - n * np.einsum("hwi,hwj->hwij", mean, mean)) / (n - 1)
        cov += self.eps * np.eye(self.dims)
        self.mean = mean.astype(np.float32)
        self.inv_cov = np.linalg.inv(cov).astype(np.float32)
        return self

    def _raw_maps(self, x, t):
        with timed(t, "embed"):
            y = self.embed(x)[..., self.idx]
        with timed(t, "search"):
            d = y - self.mean
            m = np.einsum("nhwi,hwij,nhwj->nhw", d, self.inv_cov, d, optimize=True)
            return np.sqrt(np.maximum(m, 0))

    def describe(self):
        return {
            "layers": ["layer1", "layer2", "layer3"],
            "dims": self.dims,
            "eps": self.eps,
            "memory": "per-position mean and inverse covariance",
        }

    def state(self):
        return {"mean": self.mean, "inv_cov": self.inv_cov, "idx": self.idx}

    def load_state(self, arrays):
        self.mean = np.asarray(arrays["mean"], np.float32)
        self.inv_cov = np.asarray(arrays["inv_cov"], np.float32)
        self.idx = np.asarray(arrays["idx"])
        return self
