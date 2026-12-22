"""Rendering helpers shared by the viewer, the benchmark and the figure script.

Heatmaps use the perceptually ordered *inferno* map on a fixed, explicit scale
(0 to ``vmax``) so colours mean the same score in every panel. Decisions are
always written as text as well as shown in colour.
"""

from __future__ import annotations

import cv2
import numpy as np


def colorize(m: np.ndarray, vmax: float) -> np.ndarray:
    """(H,W) float map -> (H,W,3) uint8 RGB on the scale [0, vmax]."""
    v = np.clip(m / max(vmax, 1e-12), 0, 1)
    return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].copy()


def to_u8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).astype(np.uint8)


def overlay(img: np.ndarray, m: np.ndarray, vmax: float, alpha: float = 0.45) -> np.ndarray:
    return cv2.addWeighted(to_u8(img), 1 - alpha, colorize(m, vmax), alpha, 0)


def mask_rgb(mask: np.ndarray | None, size: int) -> np.ndarray:
    if mask is None:
        return np.full((size, size, 3), 40, np.uint8)
    return np.where(mask[..., None], np.uint8(255), np.uint8(0)).repeat(3, 2)


def outline(img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Draw the ground-truth mask contour in cyan on top of an RGB image."""
    out = to_u8(img).copy()
    if mask is not None and mask.any():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, (0, 255, 255), 1)
    return out


def zoom(img: np.ndarray, factor: float, cx: float = 0.5, cy: float = 0.5, out_size: int | None = None) -> np.ndarray:
    """Crop the same window from any panel and enlarge it with nearest neighbour (pixels stay visible)."""
    h, w = img.shape[:2]
    out_size = out_size or max(h, w) * 2
    if factor <= 1:
        return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    cw, ch = max(2, int(w / factor)), max(2, int(h / factor))
    x0 = int(np.clip(cx * w - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy * h - ch / 2, 0, h - ch))
    return cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (out_size, out_size), interpolation=cv2.INTER_NEAREST)


def colorbar(vmax: float, threshold: float | None, width: int = 512, height: int = 18) -> np.ndarray:
    """Horizontal scale bar; the threshold position is marked with a white tick."""
    bar = colorize(np.tile(np.linspace(0, vmax, width, dtype=np.float32), (height, 1)), vmax)
    if threshold is not None and 0 <= threshold <= vmax:
        x = int(threshold / vmax * (width - 1))
        bar[:, max(0, x - 1) : x + 2] = 255
    return bar


def label(img: np.ndarray, text: str, scale: float = 0.4) -> np.ndarray:
    """Write a caption on a dark strip below an image (used for static figures)."""
    img = to_u8(img)
    strip = np.full((int(22 * scale / 0.4), img.shape[1], 3), 20, np.uint8)
    cv2.putText(strip, text, (4, int(15 * scale / 0.4)), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1,
                cv2.LINE_AA)
    return np.vstack([img, strip])
