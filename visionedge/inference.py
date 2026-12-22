"""The one inference path.

``Engine`` wraps a loaded bundle. The batch CLI, the FastAPI service, the
Streamlit viewer and the benchmark all call ``Engine.run`` so that decoding,
resizing, scoring, thresholding and timing are identical everywhere.

Stage timings (milliseconds, per batch):
decode -> transform (resize and scale) -> embed -> search -> post (resize maps and smooth)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bundle, imageio

STAGES = ("decode", "transform", "embed", "search", "post")


@dataclass
class Result:
    scores: np.ndarray
    maps: np.ndarray
    flagged: np.ndarray
    threshold: float
    timings: dict = field(default_factory=dict)
    inputs: np.ndarray | None = None  # resized model inputs, for rendering

    def rows(self, names=None) -> list[dict]:
        names = names or [str(i) for i in range(len(self.scores))]
        return [
            {"name": n, "score": float(s), "threshold": self.threshold, "anomalous": bool(f)}
            for n, s, f in zip(names, self.scores, self.flagged)
        ]


class Engine:
    def __init__(
        self,
        bundle_path: Path,
        weights: str | None = None,
        backend: str = "torch",
        onnx_path=None,
        limits: imageio.Limits = imageio.DEFAULT_LIMITS,
    ):
        self.detector, self.meta = bundle.load(bundle_path, weights=weights, backend=backend, onnx_path=onnx_path)
        self.size = self.detector.size
        self.threshold = float(self.meta["threshold"])
        self.limits = limits
        self.backend = backend

    @property
    def version(self) -> dict:
        m = self.meta
        return {
            "model_version": bundle.version_string(m),
            "kind": m["kind"],
            "bundle_sha256": m.get("bundle_sha256"),
            "threshold": self.threshold,
            "calibration_rule": m.get("calibration", {}).get("rule"),
            "size": self.size,
            "backend": self.backend,
            "smoke_test_only": bool((m.get("backbone") or {}).get("smoke_test_only")),
        }

    def run_arrays(self, x: np.ndarray, timings: dict | None = None) -> Result:
        scores, maps, t = self.detector.predict(x)
        t = {**(timings or {}), **t}
        return Result(scores, maps, scores > self.threshold, self.threshold, t, x)

    def run_bytes(self, blobs: list[bytes]) -> Result:
        start = time.perf_counter()
        decoded = [imageio.decode_bytes(b, self.limits) for b in blobs]
        mid = time.perf_counter()
        x = np.stack([imageio.to_model_input(d, self.size) for d in decoded])
        end = time.perf_counter()
        return self.run_arrays(x, {"decode": 1000 * (mid - start), "transform": 1000 * (end - mid)})

    def run_paths(self, paths: list[Path]) -> Result:
        start = time.perf_counter()
        blobs = [imageio.read_bytes(p, self.limits) for p in paths]
        read_ms = 1000 * (time.perf_counter() - start)
        r = self.run_bytes(blobs)
        r.timings["decode"] += read_ms  # file read counts as decode
        return r


def batches(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]
