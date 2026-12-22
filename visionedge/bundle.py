"""Versioned model bundles (``.npz``, loaded with ``allow_pickle=False``).

A bundle holds the detector state arrays under ``state/<name>`` and one JSON
metadata record under ``__meta__``: format version, detector kind and
configuration, resolution, preprocessing, seed, backbone weight provenance,
feature layers, coreset and memory budget, device, threshold and how it was
calibrated, dataset version and code revision.

Format 1 bundles written by the original ``inspect_cpu.py`` (keys ``method``,
``bank``, ``threshold``...) still load: ``pixel`` maps to the pixel detector
and ``patchcore`` to ``patch-v1``, the method that produced them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import __version__, detectors, features

FORMAT = 2
PREPROCESS = (
    "decode PNG/JPEG -> RGB -> bilinear resize to size x size -> /255; ImageNet mean/std for backbone detectors"
)


class BundleError(ValueError):
    pass


def save(path: Path, det, calibration: dict, extra: dict | None = None) -> dict:
    meta = {
        "format": FORMAT,
        "kind": det.kind,
        "config": det.config(),
        "describe": det.describe(),
        "size": det.size,
        "seed": det.seed,
        "preprocess": PREPROCESS,
        "backbone": det.backbone_provenance,
        "device": "cpu",
        "threshold": float(calibration["threshold"]),
        "calibration": calibration,
        "code_version": __version__,
        **(extra or {}),
    }
    arrays = {f"state/{k}": np.asarray(v) for k, v in det.state().items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)
    return meta


def read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if "__meta__" in z:
            return json.loads(str(z["__meta__"]))
        if "method" in z:
            return _legacy_meta(z)
    raise BundleError(f"{path} is not a VisionEdge bundle")


def _legacy_meta(z) -> dict:
    method = str(z["method"])
    kind = {"pixel": "pixel", "patchcore": "patch-v1"}.get(method)
    if kind is None:
        raise BundleError(f"unknown legacy method {method}")
    return {
        "format": int(z["format"]) if "format" in z else 1,
        "kind": kind,
        "config": {
            "kind": kind,
            "size": int(z["size"]),
            "seed": 42,
            **({"budget": int(len(z["bank"]))} if kind == "patch-v1" else {}),
        },
        "size": int(z["size"]),
        "threshold": float(z["threshold"]),
        "calibration": {"rule": "percentile95-legacy", "threshold": float(z["threshold"])},
        "backbone": None
        if kind == "pixel"
        else {"weights": features.RESNET18_FILE, "sha256": features.RESNET18_SHA256, "smoke_test_only": False},
        "revision": str(z["revision"]) if "revision" in z else None,
        "legacy": True,
    }


def load(path: Path, weights: str | None = None, backend: str = "torch", onnx_path=None):
    """Return (detector, meta). Raises BundleError if the bundle cannot be used as given."""
    path = Path(path)
    if not path.is_file():
        raise BundleError(f"bundle {path} not found; train one with inspect_cpu.py or python -m visionedge fit")
    meta = read_meta(path)
    if meta["format"] not in (1, FORMAT):
        raise BundleError(f"bundle format {meta['format']} is not supported (this code reads 1 and {FORMAT})")
    cfg = dict(meta["config"])
    kind = cfg.pop("kind")
    if kind != meta["kind"]:
        raise BundleError("bundle metadata is inconsistent")
    det = detectors.create(kind, **cfg)
    with np.load(path, allow_pickle=False) as z:
        if meta.get("legacy"):
            arrays = {"mean" if kind == "pixel" else "bank": z["bank"]}
        else:
            arrays = {k[len("state/") :]: z[k] for k in z.files if k.startswith("state/")}
    if det.needs_backbone:
        prov = meta.get("backbone") or {}
        if prov.get("smoke_test_only"):
            seed = int(str(prov["weights"]).rsplit(" ", 1)[-1])
            resnet, p = features.load_resnet18(None, random_init_seed=seed)
        else:
            try:
                resnet, p = features.load_resnet18(weights)
            except features.WeightsError as exc:
                raise BundleError(str(exc)) from exc
            if prov.get("sha256") and prov["sha256"] != p["sha256"]:
                raise BundleError("bundle was fitted with different backbone weights")
        det.attach(resnet, p, backend=backend, onnx_path=onnx_path)
    det.load_state(arrays)
    det.threshold = float(meta["threshold"])
    meta["bundle_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return det, meta


def version_string(meta: dict) -> str:
    """Short human-readable model version for API responses and the viewer."""
    sig = meta.get("bundle_sha256", "")[:12]
    return f"{meta['kind']}@{meta.get('code_version', 'v1')}" + (f"+{sig}" if sig else "")
