"""Validated image decoding shared by every entry point.

Limits are checked before the full decode so that an oversized or malformed
upload is rejected cheaply. All functions return float32 RGB in [0, 1].
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class ImageError(ValueError):
    """Raised for any input image that fails validation or decoding."""


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 12_000_000
    max_pixels: int = 16_000_000
    min_side: int = 16
    max_side: int = 8192
    formats: tuple[str, ...] = ("PNG", "JPEG")


DEFAULT_LIMITS = Limits()


def probe(data: bytes, limits: Limits = DEFAULT_LIMITS) -> tuple[int, int, str]:
    """Return (width, height, format) after checking limits, without a full decode."""
    if len(data) == 0:
        raise ImageError("empty file")
    if len(data) > limits.max_bytes:
        raise ImageError(f"file is {len(data)} bytes; limit is {limits.max_bytes}")
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height, fmt = im.width, im.height, im.format
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageError("not a readable PNG or JPEG image") from exc
    if fmt not in limits.formats:
        raise ImageError(f"format {fmt} not allowed; use {', '.join(limits.formats)}")
    if min(width, height) < limits.min_side or max(width, height) > limits.max_side:
        raise ImageError(
            f"image is {width}x{height}; each side must be within "
            f"{limits.min_side}..{limits.max_side} pixels"
        )
    if width * height > limits.max_pixels:
        raise ImageError(f"image has {width * height} pixels; limit is {limits.max_pixels}")
    return width, height, fmt


def decode_bytes(data: bytes, limits: Limits = DEFAULT_LIMITS) -> np.ndarray:
    """Decode to uint8 RGB at the native resolution."""
    probe(data, limits)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ImageError("decoder failed on a file that passed the header check")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def to_model_input(rgb_u8: np.ndarray, size: int) -> np.ndarray:
    """Resize uint8 RGB to size x size and scale to float32 [0, 1].

    cv2.resize with the default bilinear filter matches the original v1 code,
    which resized in BGR space; resizing is per channel so channel order does
    not change the result.
    """
    return cv2.resize(rgb_u8, (size, size)) / np.float32(255)


def read_bytes(path: Path, limits: Limits = DEFAULT_LIMITS) -> bytes:
    path = Path(path)
    size = path.stat().st_size
    if size > limits.max_bytes:
        raise ImageError(f"{path.name} is {size} bytes; limit is {limits.max_bytes}")
    return path.read_bytes()


def read(path: Path, size: int = 128, limits: Limits = DEFAULT_LIMITS) -> np.ndarray:
    """Read, validate and resize one image file."""
    return to_model_input(decode_bytes(read_bytes(path, limits), limits), size)


def read_mask(path: Path, size: int) -> np.ndarray:
    """Read a binary ground-truth mask and resize with nearest neighbour."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ImageError(f"cannot read mask {path}")
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def native_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.width, im.height
