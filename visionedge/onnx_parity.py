"""Export a detector's feature extractor to ONNX Runtime and compare on identical inputs.

The comparison reports, on the same test images and the same memory bank:
maximum and mean absolute feature error, maximum heatmap difference, the
heatmap peak location agreement, maximum score change and the number of
classification disagreements at the frozen threshold. No speedup is claimed
here; timing lives in the benchmark.

Detectors without a backbone (pixel, autoencoder) and the anomalib reference
are reported as not exported, with the reason.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from . import features, pipeline


def parity(det, ds, onnx_path: Path, batch: int = 8) -> dict:
    if not det.needs_backbone or det.kind == "patchcore-ref":
        return {
            "detector": det.kind,
            "exported": False,
            "reason": "no backbone to export" if not det.needs_backbone else "anomalib module not exported",
        }
    rec = features.export_onnx(det.torch_net, Path(onnx_path), det.size)
    onnx_det = copy.copy(det)
    onnx_det.embedder = features.Embedder(features.onnx_session(onnx_path), "onnx")
    paths = ds.paths("test")
    feat_err, feat_mean, map_err, score_err, disagree, peak_same = [], [], [], [], 0, 0
    for x in pipeline.image_batches(paths, det.size, batch):
        ft, fo = det.embed(x), onnx_det.embed(x)
        feat_err.append(float(np.abs(ft - fo).max()))
        feat_mean.append(float(np.abs(ft - fo).mean()))
        st, mt, _ = det.predict(x)
        so, mo, _ = onnx_det.predict(x)
        map_err.append(float(np.abs(mt - mo).max()))
        score_err.append(float(np.abs(st - so).max()))
        disagree += int(np.sum((st > det.threshold) != (so > det.threshold)))
        peak_same += int(sum(np.argmax(a) == np.argmax(b) for a, b in zip(mt, mo)))
    return {
        "detector": det.kind,
        "exported": True,
        "onnx": rec,
        "n_images": len(paths),
        "max_feature_error": max(feat_err),
        "mean_feature_error": float(np.mean(feat_mean)),
        "max_heatmap_error": max(map_err),
        "heatmap_peak_same_pixel": peak_same,
        "max_score_change": max(score_err),
        "classification_disagreements": disagree,
        "unsupported_operations": [],
    }
