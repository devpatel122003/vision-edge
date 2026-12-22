"""Pixel residual after registration and intensity normalization.

This exists to test one claim from the shift study: that the pixel baseline
fails under small shifts, rotations and lighting changes because it has no
notion of alignment or illumination, not because pixel differencing is
hopeless. Each image is aligned to the mean training image with OpenCV's ECC
algorithm (a Euclidean warp: rotation plus translation, found by iterative
optimisation), then both are normalized to zero mean and unit variance before
differencing. Pixels that the warp moved in from outside the frame get a
residual of zero.

ECC is a local optimiser: it starts from the identity warp, so it recovers
small motions and can fail on large ones (90 or 180 degree turns). When it
does not converge, the unaligned image is used and the failure is counted.
"""

from __future__ import annotations

import cv2
import numpy as np

from .base import Detector, timed


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)


def _normalize(img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    v = img if valid is None else img[valid]
    return (img - v.mean()) / (v.std() + 1e-6)


class PixelAligned(Detector):
    kind = "pixel-aligned"

    def __init__(self, size: int = 128, seed: int = 0, iterations: int = 100, eps: float = 1e-5, **cfg):
        super().__init__(size=size, seed=seed, iterations=int(iterations), eps=float(eps), **cfg)
        self.iterations = int(iterations)
        self.eps = float(eps)
        self.failures = 0

    def _align(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the aligned image and a mask of pixels that came from inside the frame."""
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.iterations, self.eps)
        h, w = img.shape[:2]
        try:
            _, warp = cv2.findTransformECC(self.template_gray, _gray(img), warp, cv2.MOTION_EUCLIDEAN, crit, None, 5)
        except cv2.error:
            self.failures += 1
            return img, np.ones((h, w), bool)
        flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        out = cv2.warpAffine(img, warp, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(np.ones((h, w), np.float32), warp, (w, h), flags=flags) > 0.999
        return out, valid

    def _prepare(self, img: np.ndarray, align: bool) -> tuple[np.ndarray, np.ndarray]:
        out, valid = self._align(img) if align else (img, np.ones(img.shape[:2], bool))
        return _normalize(out, valid), valid

    def fit(self, batches):
        imgs = [im for x in batches for im in x]
        if not imgs:
            raise ValueError("no normal training images")
        # First pass: plain mean as the registration target. Second pass: re-align
        # the training images to it so that the template itself is sharper.
        self.mean = np.mean(imgs, axis=0).astype(np.float32)
        self.template_gray = _gray(self.mean)
        aligned = [self._align(im)[0] for im in imgs]
        self.mean = np.mean(aligned, axis=0).astype(np.float32)
        self.template_gray = _gray(self.mean)
        self.template = _normalize(self.mean)
        self.failures = 0
        return self

    def _raw_maps(self, x, t):
        maps = []
        with timed(t, "search"):
            for img in x:
                z, valid = self._prepare(img, align=True)
                m = np.mean(np.abs(z - self.template), axis=2)
                m[~valid] = 0.0
                maps.append(m)
        return np.stack(maps).astype(np.float32)

    def describe(self):
        return {
            "features": "raw RGB, ECC Euclidean alignment to the mean image, per-image z-score",
            "memory": "one mean image",
            "iterations": self.iterations,
        }

    def state(self):
        return {"mean": self.mean}

    def load_state(self, arrays):
        self.mean = np.asarray(arrays["mean"], np.float32)
        self.template_gray = _gray(self.mean)
        self.template = _normalize(self.mean)
        return self
