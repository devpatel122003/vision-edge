import csv
import json
import shutil

import cv2
import numpy as np
import pytest

from visionedge import calibration, data, imageio, metrics, pipeline, synthetic


def test_v2_deterministic_and_recorded(tmp_path):
    a = synthetic.generate_v2(tmp_path / "a", seed=5, n_train=6, n_test_good=2, n_test_scratch=3)
    b = synthetic.generate_v2(tmp_path / "b", seed=5, n_train=6, n_test_good=2, n_test_scratch=3)
    for p in a.rglob("*.png"):
        assert p.read_bytes() == (b / p.relative_to(a)).read_bytes()
    rec = json.loads((a / "synthetic_params.json").read_text())
    assert rec["generator"] == "synthetic-v2" and len(rec["images"]) == 11
    angles = {round(v["angle"], 3) for v in rec["images"].values()}
    assert len(angles) > 5  # nuisance factors really vary
    c = synthetic.generate_v2(tmp_path / "c", seed=6, n_train=6, n_test_good=2, n_test_scratch=3)
    assert (a / "train/good/000.png").read_bytes() != (c / "train/good/000.png").read_bytes()


def test_v2_masks_lie_on_the_part(v2_small):
    for m in (v2_small / "ground_truth/scratch").glob("*.png"):
        mask = cv2.imread(str(m), 0) > 0
        assert mask.any()
        img = cv2.imread(str(v2_small / "test/scratch" / m.name.replace("_mask", "")))
        assert img.shape[:2] == mask.shape


def test_shift_varies_one_factor(tmp_path):
    out = synthetic.generate_shift(tmp_path, "rotation", n_good=3, n_scratch=3)
    assert [name for name, _ in out] == [n for n, _ in synthetic.SHIFT_LEVELS["rotation"]]
    for _name, folder in out:
        rec = json.loads((folder / "synthetic_params.json").read_text())
        angles = {v["angle"] for v in rec["images"].values()}
        assert len(angles) == 1  # the varied factor is fixed at its level
        gains = {v["gain"] for v in rec["images"].values()}
        assert all(0.95 <= g <= 1.05 for g in gains)  # others keep the training distribution
    with pytest.raises(ValueError):
        synthetic.generate_shift(tmp_path, "humidity")


def test_splits_disjoint_and_stable(v2_small):
    ds = data.load_folder(v2_small, n_val=6, seed=1)
    rep = data.validate(ds)
    assert rep["val"] == 6 and rep["train"] == 18
    ids = {k: {s.id for s in ds.split(k)} for k in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"]) and not (ids["train"] & ids["test"])
    again = data.load_folder(v2_small, n_val=6, seed=1)
    assert ds.version == again.version
    assert {s.id for s in again.split("val")} == ids["val"]


def test_duplicate_across_splits_detected(tmp_path, v2_small):
    root = tmp_path / "dup"
    shutil.copytree(v2_small, root)
    shutil.copy(root / "train/good/000.png", root / "test/good/999.png")
    with pytest.raises(data.DataError, match="more than one split"):
        data.validate(data.load_folder(root, n_val=4))


def test_empty_normal_split(tmp_path):
    (tmp_path / "x/train/good").mkdir(parents=True)
    (tmp_path / "x/test/good").mkdir(parents=True)
    with pytest.raises(data.DataError, match="empty normal training split"):
        data.validate(data.load_folder(tmp_path / "x"))


def test_empty_calibration_split(tmp_path, v2_small):
    root = tmp_path / "one"
    shutil.copytree(v2_small, root)
    for p in sorted((root / "train/good").glob("*.png"))[1:]:
        p.unlink()
    with pytest.raises(data.DataError, match="calibration"):
        data.validate(data.load_folder(root))


def test_missing_dataset_folder(tmp_path):
    with pytest.raises(data.DataError, match="does not exist"):
        data.load_folder(tmp_path / "nope")


def test_mismatched_mask_dimensions(tmp_path, v2_small):
    root = tmp_path / "mm"
    shutil.copytree(v2_small, root)
    m = root / "ground_truth/scratch/000_mask.png"
    cv2.imwrite(str(m), np.zeros((64, 64), np.uint8))
    with pytest.raises(data.DataError, match="mask size"):
        data.validate(data.load_folder(root, n_val=4))


def test_missing_masks_make_pixel_auroc_undefined(tmp_path, v2_small):
    root = tmp_path / "nomask"
    shutil.copytree(v2_small, root)
    (root / "ground_truth/scratch/001_mask.png").unlink()
    ds = data.load_folder(root, n_val=4)
    assert data.validate(ds)["missing_masks"] == ["nomask/test/scratch/001"]
    det, cal = pipeline.fit(ds, "pixel")
    row = pipeline.evaluate(pipeline.engine_from(det, pipeline.save(tmp_path / "b.npz", det, cal, ds)), ds, n_boot=0)
    assert row["pixel_auroc"] is None and "mask missing" in row["pixel_auroc_undefined"]
    assert row["image_auroc"] is not None


def test_single_class_test_split(tmp_path, v2_small):
    root = tmp_path / "single"
    shutil.copytree(v2_small, root)
    shutil.rmtree(root / "test/scratch")
    ds = data.load_folder(root, n_val=4)
    assert data.validate(ds)["single_class_test"]
    det, cal = pipeline.fit(ds, "pixel")
    row = pipeline.evaluate(pipeline.engine_from(det, pipeline.save(tmp_path / "b.npz", det, cal, ds)), ds, n_boot=50)
    assert row["image_auroc"] is None and row["image_auroc_undefined"]
    assert row["recall"] is None and row["pixel_auroc"] is None
    assert row["bootstrap"]["image_auroc"] is None


def test_calibration_never_reads_test_images(v2_small, monkeypatch):
    ds = data.load_folder(v2_small, n_val=6)
    seen = []
    real = imageio.read

    def spy(path, *a, **k):
        seen.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(imageio, "read", spy)
    pipeline.fit(ds, "pixel")
    assert seen and not any("/test/" in p for p in seen)


def test_relabelling_test_images_cannot_move_threshold(tmp_path, v2_small):
    root = tmp_path / "relabel"
    shutil.copytree(v2_small, root)
    t1 = pipeline.fit(data.load_folder(root, n_val=6), "pixel")[1]["threshold"]
    for p in (root / "test/scratch").glob("*.png"):  # swap test labels wholesale
        p.rename(root / "test/good" / f"s{p.name}")
    t2 = pipeline.fit(data.load_folder(root, n_val=6), "pixel")[1]["threshold"]
    assert t1 == t2


def test_calibration_rules():
    c = calibration.calibrate(np.arange(6.0), rule="conformal", alpha=0.05)
    assert c["threshold"] == 5.0 and c["warning"] and "19" in c["warning"]
    assert c["expected_frr"] == (1 / 7, 1 / 7)
    legacy = calibration.calibrate(np.arange(6.0), rule="percentile95-legacy")
    assert legacy["threshold"] == pytest.approx(4.75)
    assert legacy["expected_frr"] == pytest.approx((1 / 7, 2 / 7))
    c40 = calibration.calibrate(np.arange(40.0), rule="conformal", alpha=0.05)
    assert c40["rank"] == 39 and c40["warning"] is None and c40["expected_frr"][1] <= 0.05
    assert calibration.min_calibration_size(0.05) == 19
    with pytest.raises(ValueError):
        calibration.calibrate([], rule="conformal")
    with pytest.raises(ValueError):
        calibration.calibrate([1.0, float("nan")])


def test_metrics_undefined_values():
    c = metrics.classification([0, 0, 1], [0.1, 0.2, 0.3], threshold=1.0)
    assert c["precision"] is None and c["recall"] == 0 and c["false_rejection_rate"] == 0
    assert metrics.auroc([1, 1], [0.2, 0.3]) is None
    b1 = metrics.bootstrap([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.5, n_boot=200, seed=3)
    b2 = metrics.bootstrap([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.5, n_boot=200, seed=3)
    assert b1 == b2 and b1["image_auroc"]["low"] <= b1["image_auroc"]["high"]


def test_image_limits(tmp_path):
    ok, buf = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(imageio.ImageError, match="each side"):
        imageio.decode_bytes(buf.tobytes())
    with pytest.raises(imageio.ImageError, match="empty"):
        imageio.decode_bytes(b"")
    small = imageio.Limits(max_bytes=10)
    ok, buf = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(imageio.ImageError, match="limit"):
        imageio.decode_bytes(buf.tobytes(), small)
    ok, bmp = cv2.imencode(".bmp", np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(imageio.ImageError, match="format"):
        imageio.decode_bytes(bmp.tobytes())
    truncated = buf.tobytes()[:40]
    with pytest.raises(imageio.ImageError):
        imageio.decode_bytes(truncated)


def test_visa_adapter(tmp_path):
    root = tmp_path / "visa"
    rows = []
    rng = np.random.default_rng(0)
    for split, label, n in (("train", "normal", 6), ("test", "normal", 2), ("test", "anomaly", 2)):
        for i in range(n):
            img = f"candle/Data/Images/{'Normal' if label == 'normal' else 'Anomaly'}/{split}{i}.JPG"
            (root / img).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / img), rng.integers(0, 255, (40, 40, 3), dtype=np.uint8))
            mask = ""
            if label == "anomaly":
                mask = f"candle/Data/Masks/Anomaly/{split}{i}.png"
                (root / mask).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / mask), np.zeros((40, 40), np.uint8))
            rows.append({"object": "candle", "split": split, "label": label, "image": img, "mask": mask})
    (root / "split_csv").mkdir()
    with (root / "split_csv/1cls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["object", "split", "label", "image", "mask"])
        w.writeheader()
        w.writerows(rows)
    ds = data.load_visa(root, "candle")
    rep = data.validate(ds)
    assert (rep["train"], rep["val"], rep["test_normal"], rep["test_anomalous"]) == (5, 1, 2, 2)
    assert rep["missing_masks"] == []
    with pytest.raises(data.DataError):
        data.load_visa(root, "pcb1")
