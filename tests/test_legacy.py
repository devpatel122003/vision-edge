"""Characterization tests: the original v1 behaviour must keep working."""

import hashlib
import json

import numpy as np
import pytest
from conftest import ROOT

from visionedge import bundle, data, imageio, pipeline, synthetic
from visionedge.inference import Engine

# Values from benchmarks/legacy-v1/results.jsonl (first published run).
V1_PIXEL_THRESHOLD = 0.02194218337535858


def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.png")):
        h.update(p.relative_to(root).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def test_v1_generation_is_deterministic(tmp_path):
    a = synthetic.generate_v1(tmp_path / "a")
    b = synthetic.generate_v1(tmp_path / "b")
    assert tree_hash(a) == tree_hash(b)


def test_v1_split_matches_committed_manifest(v1):
    legacy = json.loads((ROOT / "benchmarks/legacy-v1/manifest.json").read_text())
    rel = lambda split: [s.path for s in v1.split(split)]  # noqa: E731
    assert [rel("train"), rel("val"), rel("test")] == legacy
    report = data.validate(v1)
    assert (report["train"], report["val"], report["test_normal"], report["test_anomalous"]) == (24, 6, 10, 10)


def test_v1_pixel_result_reproduces(v1, tmp_path):
    det, cal = pipeline.fit(v1, "pixel", rule="percentile95-legacy")
    assert cal["threshold"] == pytest.approx(V1_PIXEL_THRESHOLD, rel=1e-6)
    meta = pipeline.save(tmp_path / "pixel.npz", det, cal, v1)
    row = pipeline.evaluate(pipeline.engine_from(det, meta), v1, n_boot=0)
    assert row["image_auroc"] == 1.0
    assert row["false_positive_ids"] == ["synthetic/test/good/0"]  # the brightened good part
    assert (row["tp"], row["fn"]) == (10, 0)


def test_saved_bundle_reproduces_scores(v1, tmp_path):
    det, cal = pipeline.fit(v1, "pixel")
    pipeline.save(tmp_path / "m.npz", det, cal, v1)
    paths = v1.paths("test")
    s1, m1, _ = det.predict(pipeline.load_images(paths, 128))
    r = Engine(tmp_path / "m.npz").run_paths(paths)
    assert r.maps.shape == (20, 128, 128) == m1.shape
    np.testing.assert_allclose(r.scores, s1, atol=1e-6)


def test_format1_bundle_still_loads(v1, tmp_path):
    det, cal = pipeline.fit(v1, "pixel", rule="percentile95-legacy")
    # exactly the keys the original inspect_cpu.py wrote
    np.savez(
        tmp_path / "pixel.npz",
        method="pixel",
        bank=det.mean,
        revision="pixel-1",
        size=128,
        preprocess="RGB /255; ImageNet normalization for patchcore",
        format=1,
        threshold=cal["threshold"],
    )
    eng = Engine(tmp_path / "pixel.npz")
    assert eng.meta["legacy"] and eng.meta["kind"] == "pixel"
    x = pipeline.load_images(v1.paths("test"), 128)
    np.testing.assert_allclose(eng.run_arrays(x).scores, det.score_batch(x), atol=1e-6)


def test_invalid_image_rejected(v1):
    p = v1.paths("test")[0]
    p.write_bytes(b"invalid")
    with pytest.raises(imageio.ImageError):
        imageio.read(p)


def test_unknown_bundle_format_rejected(tmp_path):
    np.savez(tmp_path / "x.npz", __meta__=np.array(json.dumps({"format": 99, "kind": "pixel", "config": {}})))
    with pytest.raises(bundle.BundleError, match="format 99"):
        bundle.load(tmp_path / "x.npz")
