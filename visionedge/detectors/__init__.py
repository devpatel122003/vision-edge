"""Detector registry."""

from __future__ import annotations

from .aligned import PixelAligned
from .base import Detector, postprocess
from .pixel import PixelMean


def _registry() -> dict[str, type[Detector]]:
    from .autoencoder import AutoEncoder
    from .padim import PaDiM
    from .patch import PatchCore, PatchV1
    from .reference import ReferencePatchCore

    return {
        "pixel": PixelMean,
        "pixel-aligned": PixelAligned,
        "patch-v1": PatchV1,
        "patchcore": PatchCore,
        "patchcore-ref": ReferencePatchCore,
        "padim": PaDiM,
        "autoencoder": AutoEncoder,
    }


KINDS = ("pixel", "pixel-aligned", "patch-v1", "patchcore", "patchcore-ref", "padim", "autoencoder")
NOT_IMPLEMENTED = {"efficientad": "optional experiment not implemented; see BENCHMARKS.md, Pending"}


def get(kind: str) -> type[Detector]:
    if kind in NOT_IMPLEMENTED:
        raise NotImplementedError(f"{kind}: {NOT_IMPLEMENTED[kind]}")
    reg = _registry()
    if kind not in reg:
        raise ValueError(f"unknown detector {kind!r}; choose from {', '.join(KINDS)}")
    return reg[kind]


def create(kind: str, **cfg) -> Detector:
    return get(kind)(**cfg)


__all__ = ["Detector", "PixelAligned", "PixelMean", "KINDS", "create", "get", "postprocess"]
