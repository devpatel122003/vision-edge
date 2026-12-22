"""Detector contract: fit, score_batch, heatmap, save/load round trip, ONNX parity.

Backbone detectors use a seeded random-init ResNet-18 so CI never downloads
weights; these tests check code paths and determinism, not accuracy.
"""

import json

import numpy as np
import pytest
from conftest import HAS_ANOMALIB, needs_torch

from visionedge import bundle, data, detectors, features, pipeline
from visionedge.inference import Engine

KINDS = ["pixel", "pixel-aligned", "patch-v1", "patchcore", "padim", "autoencoder"]
NO_BACKBONE = ("pixel", "pixel-aligned", "autoencoder")
CFG = {
    "patch-v1": {"budget": 64, "seed": 42},
    "patchcore": {"budget": 64},
    "padim": {"dims": 20},
    "autoencoder": {"epochs": 2},
    "patchcore-ref": {"budget": 64},
}


@pytest.fixture(scope="module")
def ds(v2_small):
    d = data.load_folder(v2_small, n_val=6)
    data.validate(d)
    return d


def _fit(ds, kind):
    return pipeline.fit(ds, kind, random_init_seed=0 if kind not in NO_BACKBONE else None, **CFG.get(kind, {}))


@needs_torch
@pytest.mark.parametrize("kind", KINDS + (["patchcore-ref"] if HAS_ANOMALIB else []))
def test_round_trip(ds, kind, tmp_path):
    det, cal = _fit(ds, kind)
    x = pipeline.load_images(ds.paths("test")[:5], 128)
    scores = det.score_batch(x)
    maps = det.heatmap(x)
    assert scores.shape == (5,) and maps.shape == (5, 128, 128) and np.isfinite(maps).all()
    meta = pipeline.save(tmp_path / f"{kind}.npz", det, cal, ds)
    assert meta["backbone"] is None or meta["backbone"]["smoke_test_only"]
    eng = Engine(tmp_path / f"{kind}.npz")
    np.testing.assert_allclose(eng.run_arrays(x).scores, scores, rtol=1e-5, atol=1e-6)
    assert eng.version["smoke_test_only"] == (kind not in NO_BACKBONE)
    for key in (
        "seed",
        "size",
        "preprocess",
        "device",
        "threshold",
        "calibration",
        "dataset_version",
        "code_version",
        "describe",
    ):
        assert key in meta


@needs_torch
def test_fit_is_deterministic(ds):
    a = _fit(ds, "patchcore")[0].bank
    b = _fit(ds, "patchcore")[0].bank
    np.testing.assert_array_equal(a, b)
    assert len(a) == 64


@needs_torch
@pytest.mark.skipif(not HAS_ANOMALIB, reason="anomalib not installed")
def test_reference_is_deterministic(ds):
    a = _fit(ds, "patchcore-ref")[0].state()["memory_bank"]
    b = _fit(ds, "patchcore-ref")[0].state()["memory_bank"]
    np.testing.assert_array_equal(a, b)


@needs_torch
def test_greedy_coreset_properties():
    from visionedge.detectors.patch import greedy_coreset

    x = np.random.default_rng(0).normal(size=(500, 200)).astype(np.float32)
    idx = greedy_coreset(x, 50, seed=1)
    assert len(set(idx.tolist())) == 50
    assert list(greedy_coreset(x[:10], 50, seed=1)) == list(range(10))


@needs_torch
def test_onnx_parity(ds, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from visionedge.onnx_parity import parity

    det, _ = _fit(ds, "patchcore")
    rep = parity(det, ds, tmp_path / "f.onnx")
    assert rep["exported"] and rep["classification_disagreements"] == 0
    assert rep["max_feature_error"] < 1e-3 and rep["n_images"] == 16
    eng_det, _ = _fit(ds, "pixel")
    assert parity(eng_det, ds, tmp_path / "x.onnx")["exported"] is False


def test_bundle_needs_matching_weights(ds, tmp_path):
    det, cal = pipeline.fit(ds, "pixel")
    pipeline.save(tmp_path / "p.npz", det, cal, ds)
    with np.load(tmp_path / "p.npz") as z:
        meta = json.loads(str(z["__meta__"]))
        arrays = {k: z[k] for k in z.files if k != "__meta__"}
    meta.update(
        kind="patch-v1",
        config={"kind": "patch-v1", "size": 128, "seed": 42, "budget": 4},
        backbone={"weights": features.RESNET18_FILE, "sha256": features.RESNET18_SHA256, "smoke_test_only": False},
    )
    np.savez(tmp_path / "fake.npz", __meta__=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(bundle.BundleError, match="curl -L"):
        bundle.load(tmp_path / "fake.npz", weights=str(tmp_path / "missing.pth"))


def test_wrong_weights_file_rejected(tmp_path):
    p = tmp_path / "resnet18-f37072fd.pth"
    p.write_bytes(b"not the weights")
    with pytest.raises(features.WeightsError, match="expected"):
        features.check_weights(str(p))
    with pytest.raises(features.WeightsError, match="Download"):
        features.check_weights(None)


def test_registry():
    assert "efficientad" in detectors.KINDS
    with pytest.raises(ValueError):
        detectors.get("nope")
    with pytest.raises(bundle.BundleError, match="not found"):
        bundle.load("does-not-exist.npz")


def test_alignment_undoes_small_shift_and_lighting(ds):
    """A good part moved 4 px and dimmed by 20% should still look normal after alignment."""
    import cv2

    train = pipeline.load_images(ds.paths("train"), 128)
    plain = detectors.create("pixel").fit([train])
    aligned = detectors.create("pixel-aligned").fit([train])
    good = pipeline.load_images([s.abspath(ds.root) for s in ds.split("test") if s.label == 0][:4], 128)
    moved = np.stack(
        [cv2.warpAffine(g, np.float32([[1, 0, 4], [0, 1, 0]]), (128, 128), borderMode=cv2.BORDER_REFLECT) for g in good]
    )
    moved = np.clip(moved * 0.8, 0, 1)
    ratio_plain = plain.score_batch(moved).mean() / plain.score_batch(good).mean()
    ratio_aligned = aligned.score_batch(moved).mean() / aligned.score_batch(good).mean()
    assert ratio_aligned < 1.5 < ratio_plain
    assert aligned.failures == 0


def test_alignment_failure_falls_back(ds):
    det = detectors.create("pixel-aligned").fit([pipeline.load_images(ds.paths("train"), 128)])
    flat = np.full((1, 128, 128, 3), 0.5, np.float32)  # no texture: ECC cannot converge
    scores = det.score_batch(flat)
    assert np.isfinite(scores).all() and det.failures == 1


def test_efficientad_reports_missing_inputs(monkeypatch):
    from visionedge import studies

    monkeypatch.delenv("VISIONEDGE_EFFICIENTAD_TEACHER", raising=False)
    reason = studies.available("efficientad", None, None)
    assert reason and ("anomalib" in reason or "VISIONEDGE_EFFICIENTAD_TEACHER" in reason)


@needs_torch
@pytest.mark.skipif(not HAS_ANOMALIB, reason="anomalib not installed")
def test_efficientad_fit_round_trip(ds, tmp_path, monkeypatch):
    """Two training steps with a random teacher and generated ImageNette stand-ins: code paths only."""
    import cv2
    import torch
    from anomalib.models.image.efficient_ad.torch_model import SmallPatchDescriptionNetwork

    torch.manual_seed(0)
    teacher = tmp_path / "teacher.pth"
    torch.save(SmallPatchDescriptionNetwork(out_channels=384).state_dict(), teacher)
    net = tmp_path / "imagenette" / "n0"
    net.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(4):
        cv2.imwrite(str(net / f"{i}.JPEG"), rng.integers(0, 255, (80, 80, 3), dtype=np.uint8))
    monkeypatch.setenv("VISIONEDGE_EFFICIENTAD_TEACHER", str(teacher))
    monkeypatch.setenv("VISIONEDGE_IMAGENETTE", str(tmp_path / "imagenette"))
    det, cal = pipeline.fit(ds, "efficientad", steps=2, pool=4)
    assert det.describe()["shortened_training"] and det.describe()["steps"] == 2
    meta = pipeline.save(tmp_path / "e.npz", det, cal, ds)
    monkeypatch.delenv("VISIONEDGE_EFFICIENTAD_TEACHER")  # loading needs no external files
    det2, _ = bundle.load(tmp_path / "e.npz")
    x = pipeline.load_images(ds.paths("test")[:2], det.size)
    assert np.array_equal(det.score_batch(x), det2.score_batch(x))
    assert det.heatmap(x).shape == (2, det.size, det.size)
    assert meta["describe"]["teacher_sha256"]
