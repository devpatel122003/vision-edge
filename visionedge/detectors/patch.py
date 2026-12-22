"""Patch nearest-neighbour detectors on frozen ResNet-18 features.

``PatchV1`` is the original simplified method, kept exactly: layer2 only,
3x3 average pooling, a seeded uniform random subset of training patches as the
memory bank, exact nearest-neighbour distance.

``PatchCore`` follows the PatchCore paper (Roth et al., 2022) more closely:
layer2 and layer3 with 3x3 local aggregation, layer3 upsampled to layer2's
grid, and a greedy k-center coreset chosen on a random projection. Image score
is the maximum of the smoothed map, like the other detectors here; the
paper's neighbourhood re-weighting is left to the pinned reference
(``patchcore-ref``).
"""

from __future__ import annotations

import numpy as np

from .. import features
from .base import Detector, timed


def nn_distance(queries: np.ndarray, bank: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Exact Euclidean distance from each query row to its nearest bank row."""
    import torch

    z = torch.from_numpy(np.ascontiguousarray(queries, np.float32))
    b = torch.from_numpy(np.ascontiguousarray(bank, np.float32))
    return torch.cat([torch.cdist(q, b).min(1).values for q in z.split(chunk)]).numpy()


class _PatchBase(Detector):
    needs_backbone = True
    needs_torch = True

    def _raw_maps(self, x, t):
        with timed(t, "embed"):
            y = self.embed(x)
        with timed(t, "search"):
            d = nn_distance(y.reshape(-1, y.shape[-1]), self.bank)
        return d.reshape(y.shape[:3])

    def state(self):
        return {"bank": self.bank}

    def load_state(self, arrays):
        self.bank = np.asarray(arrays["bank"], np.float32)
        return self


class PatchV1(_PatchBase):
    kind = "patch-v1"

    def __init__(self, size=128, seed=42, budget=512, **cfg):
        super().__init__(size=size, seed=seed, budget=int(budget), **cfg)
        self.budget = int(budget)

    def feature_net(self, resnet):
        return features.make_feature_net(resnet, ("layer2",), pool=3)

    def fit(self, batches):
        rng = np.random.default_rng(self.seed)
        bank, keys = None, np.array([])
        for x in batches:
            y = self.embed(x)
            flat = y.reshape(-1, y.shape[-1])
            k = np.r_[keys, rng.random(len(flat))]
            take = k.argsort()[: self.budget]
            keys = k[take]
            bank = (flat if bank is None else np.vstack([bank, flat]))[take]
        if bank is None:
            raise ValueError("no normal training images")
        self.bank = bank.astype(np.float32)
        return self

    def describe(self):
        return {"layers": ["layer2"], "pool": 3, "coreset": "seeded uniform random subset", "budget": self.budget}


def greedy_coreset(feats: np.ndarray, budget: int, seed: int, proj_dim: int = 128) -> np.ndarray:
    """Indices of a greedy k-center coreset computed on a random Gaussian projection."""
    import torch

    n = len(feats)
    if budget >= n:
        return np.arange(n)
    g = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(feats, np.float32))
    if x.shape[1] > proj_dim:
        r = torch.randn(x.shape[1], proj_dim, generator=g) / proj_dim**0.5
        x = x @ r
    first = int(torch.randint(n, (1,), generator=g))
    chosen = [first]
    dist = torch.cdist(x, x[first : first + 1]).squeeze(1)
    for _ in range(budget - 1):
        nxt = int(torch.argmax(dist))
        chosen.append(nxt)
        dist = torch.minimum(dist, torch.cdist(x, x[nxt : nxt + 1]).squeeze(1))
    return np.array(chosen)


class PatchCore(_PatchBase):
    kind = "patchcore"

    def __init__(self, size=128, seed=0, budget=1024, layers=("layer2", "layer3"), **cfg):
        super().__init__(size=size, seed=seed, budget=int(budget), layers=list(layers), **cfg)
        self.budget = int(budget)
        self.layers = tuple(layers)

    def feature_net(self, resnet):
        return features.make_feature_net(resnet, self.layers, pool=3)

    def fit(self, batches):
        flat = [self.embed(x) for x in batches]
        if not flat:
            raise ValueError("no normal training images")
        allf = np.concatenate([f.reshape(-1, f.shape[-1]) for f in flat])
        self.n_patches = len(allf)
        self.bank = allf[greedy_coreset(allf, self.budget, self.seed)].astype(np.float32)
        return self

    def describe(self):
        return {
            "layers": list(self.layers),
            "pool": 3,
            "coreset": "greedy k-center on 128-d projection",
            "budget": self.budget,
            "train_patches": getattr(self, "n_patches", None),
        }
