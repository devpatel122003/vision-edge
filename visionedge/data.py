"""Dataset adapters, manifests and split validation.

Every adapter returns a list of ``Sample`` records with stable IDs (the path
inside the dataset without its extension, prefixed by category), the split,
the label, a content hash and the mask path. ``validate`` then checks the
contract that every experiment relies on: non-empty normal training and
calibration splits, disjoint IDs and image content across splits, normal-only
calibration and aligned mask sizes.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from . import imageio

IMAGE_EXT = {".png", ".jpg", ".jpeg"}
MANIFEST_FORMAT = "visionedge-manifest/1"


class DataError(ValueError):
    """The dataset does not satisfy the split contract."""


@dataclass(frozen=True)
class Sample:
    id: str
    path: str  # relative to the dataset root
    category: str
    split: str  # train | val | test
    label: int  # 0 normal, 1 anomalous
    defect: str
    mask: str | None
    sha256: str
    source: str

    def abspath(self, root: Path) -> Path:
        return Path(root) / self.path

    def maskpath(self, root: Path) -> Path | None:
        return None if self.mask is None else Path(root) / self.mask


@dataclass
class Dataset:
    root: Path
    name: str
    source: str
    samples: list[Sample]
    split_policy: str

    def split(self, name: str) -> list[Sample]:
        return [s for s in self.samples if s.split == name]

    def paths(self, name: str) -> list[Path]:
        return [s.abspath(self.root) for s in self.split(name)]

    @property
    def version(self) -> str:
        """Short content hash over (id, split, sha256): the dataset version pointer."""
        h = hashlib.sha256()
        for s in sorted(self.samples, key=lambda s: s.id):
            h.update(f"{s.id}\t{s.split}\t{s.sha256}\n".encode())
        return h.hexdigest()[:16]

    def manifest(self) -> dict:
        counts = Counter((s.split, "anomalous" if s.label else "normal") for s in self.samples)
        return {
            "format": MANIFEST_FORMAT,
            "dataset": self.name,
            "source": self.source,
            "version": self.version,
            "split_policy": self.split_policy,
            "counts": {f"{a}/{b}": n for (a, b), n in sorted(counts.items())},
            "samples": [asdict(s) for s in self.samples],
        }

    def write_manifest(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.manifest(), indent=1))
        return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def _assign_val(ids: list[str], policy: str, val_fraction: float, n_val: int | None, seed: int):
    """Return the set of IDs reserved for calibration. Never looks at test data."""
    if not ids:
        return set()
    if policy == "legacy-v1":
        # Original rule: the first len // 5 files in sorted path order (min 1).
        ordered = sorted(ids)
        return set(ordered[: max(1, len(ordered) // 5)])
    if policy == "hash":
        k = n_val if n_val is not None else max(1, round(len(ids) * val_fraction))
        k = min(k, len(ids) - 1) if len(ids) > 1 else 0
        ranked = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        return set(ranked[:k])
    raise DataError(f"unknown split policy {policy}")


def load_folder(
    root: Path,
    category: str | None = None,
    source: str | None = None,
    split_policy: str = "hash",
    val_fraction: float = 0.2,
    n_val: int | None = None,
    seed: int = 0,
) -> Dataset:
    """MVTec AD style folder: train/good, test/<defect>, ground_truth/<defect>/<stem>_mask.png.

    Works for one MVTec AD category directory and for the synthetic folders.
    """
    root = Path(root)
    if not root.is_dir():
        raise DataError(f"dataset folder {root} does not exist")
    category = category or root.name
    if source is None:
        params = root / "synthetic_params.json"
        source = json.loads(params.read_text()).get("generator", "synthetic") if params.exists() else "local-folder"
    train_files = _images(root / "train" / "good")
    ids = {f"{category}/{p.relative_to(root).with_suffix('').as_posix()}": p for p in train_files}
    val_ids = _assign_val(list(ids), split_policy, val_fraction, n_val, seed)
    samples: list[Sample] = []
    for sid, p in ids.items():
        samples.append(
            Sample(
                sid,
                p.relative_to(root).as_posix(),
                category,
                "val" if sid in val_ids else "train",
                0,
                "good",
                None,
                sha256_file(p),
                source,
            )
        )
    test_root = root / "test"
    for defect_dir in sorted(d for d in test_root.iterdir() if d.is_dir()) if test_root.is_dir() else []:
        defect = defect_dir.name
        for p in _images(defect_dir):
            label = 0 if defect == "good" else 1
            mask = root / "ground_truth" / defect / f"{p.stem}_mask.png"
            rel_mask = mask.relative_to(root).as_posix() if (label and mask.exists()) else None
            sid = f"{category}/{p.relative_to(root).with_suffix('').as_posix()}"
            samples.append(
                Sample(
                    sid,
                    p.relative_to(root).as_posix(),
                    category,
                    "test",
                    label,
                    defect,
                    rel_mask,
                    sha256_file(p),
                    source,
                )
            )
    return Dataset(root, category, source, samples, split_policy)


def load_visa(
    root: Path, category: str, split_csv: str = "split_csv/1cls.csv", val_fraction: float = 0.2, seed: int = 0
) -> Dataset:
    """VisA using its published split CSV (columns: object, split, label, image, mask).

    The CSV's train split is normal-only; calibration images are reserved from it.
    """
    root = Path(root)
    table = root / split_csv
    if not table.exists():
        raise DataError(f"VisA split file {table} not found; see docs/DATASETS.md")
    rows = [r for r in csv.DictReader(table.open()) if r["object"] == category]
    if not rows:
        raise DataError(f"category {category} not in {table}")
    train_rows = [r for r in rows if r["split"] == "train"]
    if any(r["label"] != "normal" for r in train_rows):
        raise DataError("VisA train split contains anomalous rows; refusing to calibrate on them")
    sid = lambda r: f"{category}/{Path(r['image']).with_suffix('').as_posix()}"  # noqa: E731
    val_ids = _assign_val([sid(r) for r in train_rows], "hash", val_fraction, None, seed)
    samples = []
    for r in rows:
        label = 0 if r["label"] == "normal" else 1
        split = r["split"]
        if split == "train" and sid(r) in val_ids:
            split = "val"
        mask = r.get("mask") or None
        samples.append(
            Sample(
                sid(r),
                r["image"],
                category,
                split,
                label,
                "good" if label == 0 else "anomaly",
                mask if label and mask and (root / mask).exists() else None,
                sha256_file(root / r["image"]),
                "visa",
            )
        )
    return Dataset(root, category, "visa", samples, "visa-csv+hash")


def validate(ds: Dataset, check_mask_sizes: bool = True) -> dict:
    """Check the split contract. Raises DataError on violations; returns a report."""
    train, val, test = ds.split("train"), ds.split("val"), ds.split("test")
    if not [s for s in train if s.label == 0]:
        raise DataError("empty normal training split: at least one normal training image is required")
    if not val:
        raise DataError("empty calibration split: reserve normal validation images from training")
    if any(s.label != 0 for s in train + val):
        raise DataError("training and calibration splits must contain only normal images")
    if not test:
        raise DataError("empty test split")
    ids = [s.id for s in ds.samples]
    dup_ids = [i for i, n in Counter(ids).items() if n > 1]
    if dup_ids:
        raise DataError(f"duplicate sample IDs: {dup_ids[:5]}")
    by_hash: dict[str, set[str]] = {}
    for s in ds.samples:
        by_hash.setdefault(s.sha256, set()).add(s.split)
    cross = [h for h, splits in by_hash.items() if len(splits) > 1]
    if cross:
        names = [s.id for s in ds.samples if s.sha256 in set(cross)]
        raise DataError(f"identical image content appears in more than one split: {names[:6]}")
    hash_counts = Counter(s.sha256 for s in ds.samples)
    within = sum(1 for s in ds.samples if hash_counts[s.sha256] > 1)
    missing_masks = [s.id for s in test if s.label == 1 and s.mask is None]
    if check_mask_sizes:
        for s in test:
            if s.mask is None:
                continue
            if imageio.native_size(s.abspath(ds.root)) != imageio.native_size(s.maskpath(ds.root)):
                raise DataError(f"mask size does not match image size for {s.id}")
    labels = {s.label for s in test}
    return {
        "dataset": ds.name,
        "version": ds.version,
        "train": len(train),
        "val": len(val),
        "test_normal": sum(s.label == 0 for s in test),
        "test_anomalous": sum(s.label == 1 for s in test),
        "single_class_test": len(labels) == 1,
        "missing_masks": missing_masks,
        "within_split_duplicates": within,
    }
