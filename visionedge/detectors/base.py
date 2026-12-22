"""The detector contract.

Every detector implements:

- ``fit(batches)``: learn from an iterable of normal image batches (N,H,W,3 float32 in [0,1])
- ``score_batch(x)``: one anomaly score per image (higher is more anomalous)
- ``heatmap(x)``: an (N,size,size) map aligned with the resized input
- ``state()`` / ``load_state(arrays)``: numpy arrays for the bundle, so ``save``
  and ``load`` (in ``visionedge.bundle``) round-trip exactly

``predict`` returns scores, heatmaps and per-stage timings in milliseconds so
that the same call serves evaluation, the API, the viewer and benchmarks.
The threshold is deliberately not part of a detector: it comes from
``visionedge.calibration`` and is stored next to the detector in the bundle.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import cv2
import numpy as np


def postprocess(maps: np.ndarray, size: int, ksize: int = 7, sigma: float = 2.0) -> np.ndarray:
    """Resize maps to the input size (bilinear) and smooth them. Matches the v1 code."""
    out = []
    for m in maps:
        m = m.astype(np.float32, copy=False)
        if m.shape != (size, size):
            m = cv2.resize(m, (size, size))
        out.append(cv2.GaussianBlur(m, (ksize, ksize), sigma) if ksize else m)
    return np.stack(out)


class Detector:
    kind = "base"
    needs_backbone = False
    needs_torch = False

    def __init__(self, size: int = 128, seed: int = 0, **cfg):
        self.size = int(size)
        self.seed = int(seed)
        self.cfg = cfg
        self.embedder = None
        self.backbone_provenance: dict | None = None

    # -- configuration -------------------------------------------------
    def config(self) -> dict:
        return {"kind": self.kind, "size": self.size, "seed": self.seed, **self.cfg}

    def describe(self) -> dict:
        """Extra metadata for the bundle (feature layers, coreset, budget...)."""
        return {}

    # -- backbone ------------------------------------------------------
    def feature_net(self, resnet):
        raise NotImplementedError

    def attach(self, resnet, provenance: dict, backend: str = "torch", onnx_path=None):
        from .. import features

        net = self.feature_net(resnet)
        self.torch_net = net
        if backend == "onnx":
            if onnx_path is None:
                raise ValueError("onnx backend needs an exported model path")
            self.embedder = features.Embedder(features.onnx_session(onnx_path), "onnx")
        else:
            self.embedder = features.Embedder(net, "torch")
        self.backbone_provenance = provenance
        return self

    def embed(self, x: np.ndarray) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError(f"{self.kind} needs a backbone; call attach() first")
        return self.embedder(x)

    # -- contract --------------------------------------------------------
    def fit(self, batches: Iterable[np.ndarray]) -> Detector:
        raise NotImplementedError

    def _raw_maps(self, x: np.ndarray, t: dict) -> np.ndarray:
        """Return (N,h,w) maps before resizing/smoothing; fill t['embed'], t['search'] in ms."""
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        t = {"embed": 0.0, "search": 0.0}
        raw = self._raw_maps(np.asarray(x, np.float32), t)
        start = time.perf_counter()
        maps = postprocess(raw, self.size)
        scores = maps.max(axis=(1, 2))
        t["post"] = 1000 * (time.perf_counter() - start)
        return scores, maps, t

    def score_batch(self, x: np.ndarray) -> np.ndarray:
        return self.predict(x)[0]

    def heatmap(self, x: np.ndarray) -> np.ndarray:
        return self.predict(x)[1]

    def state(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def load_state(self, arrays: dict[str, np.ndarray]) -> Detector:
        raise NotImplementedError

    def bank_bytes(self) -> int:
        return int(sum(a.nbytes for a in self.state().values()))


def timed(t: dict, key: str):
    """Context manager adding elapsed milliseconds to t[key]."""

    class _T:
        def __enter__(self):
            self.s = time.perf_counter()

        def __exit__(self, *exc):
            t[key] = t.get(key, 0.0) + 1000 * (time.perf_counter() - self.s)

    return _T()
