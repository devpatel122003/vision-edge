# Datasets

VisionEdge never ships images, masks or weights from third parties. Everything
committed is either code, seeded synthetic data generated at run time, or
compact result files (IDs, hashes and metrics).

## Synthetic data (default, offline)

| Set | Generator | Contents | Purpose |
|---|---|---|---|
| v1 | `synthetic.generate_v1(seed=42)` | 30 train normals, 10 test normals, 10 scratches, 128 px | The original experiment, reproduced exactly. One test normal is 12 grey levels brighter. |
| v2 | `synthetic.generate_v2(seed=7)` | 80 train normals, 40 test normals, 40 scratches, 128 px | Harder: the part moves (0–2 px), rotates (±5°), the light gain (±5%), gradient and background vary, scratches vary in contrast (30–90), width (1–3 px) and length. |
| shift | `synthetic.generate_shift(factor)` | 20 normals + 20 scratches per level, 5 levels per factor | One nuisance factor at a time: lighting, position, rotation, background, severity. |

Every v2 and shift image has its full parameter record in
`synthetic_params.json`, so any sample can be regenerated or explained.

## MVTec AD (user supplied)

MVTec AD (Bergmann et al., CVPR 2019) is distributed by MVTec Software GmbH
under CC BY-NC-SA 4.0 (non-commercial use, attribution, share-alike). Read and
accept the terms on the [official download page](https://www.mvtec.com/company/research/datasets/mvtec-ad)
yourself, download it, and extract it outside this repository. Do not commit
any part of it.

Suggested categories: `bottle` first, then two that contrast with it, for
example `screw` (small part, random orientation, so alignment matters) and
`carpet` (texture, no fixed geometry).

```bash
python -m visionedge quality --weights /path/to/resnet18-f37072fd.pth \
  --synthetic --mvtec /data/mvtec_ad --mvtec-categories bottle screw carpet \
  --root runs
```

Calibration images are reserved from `train/good` by a seeded hash of the
image ID (20% by default), never from `test`.

**Status: not run.** No MVTec AD results exist in this repository yet.

## VisA (optional, user supplied)

VisA (Zou et al., ECCV 2022) is published by Amazon under CC BY 4.0. Download
it from the [official repository](https://github.com/amazon-science/spot-diff)
and use its `split_csv/1cls.csv`. The adapter reads that CSV, keeps the
published train/test split and reserves calibration images from the normal
train rows.

The archive (`VisA_20220922.tar`, 1,929,840,640 bytes) unpacks to one folder
per category plus `LICENSE-DATASET`. Put the split file next to them:

```bash
mkdir -p /data/VisA && tar -xf VisA_20220922.tar -C /data/VisA LICENSE-DATASET candle capsules pcb1
mkdir -p /data/VisA/split_csv
curl -L -o /data/VisA/split_csv/1cls.csv https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv
python -m visionedge quality --weights resnet18-f37072fd.pth --synthetic --visa /data/VisA \
    --visa-categories candle capsules pcb1 --size 224 --label visa --root runs
```

**Status: run in progress on candle, capsules and pcb1**; results will be
added to [BENCHMARKS.md section 7](../BENCHMARKS.md#7-real-images-visa-candle-capsules-pcb1).
Split sizes from `1cls.csv`: candle 900 train / 100 normal and 100 anomalous
test; capsules 542 / 60 / 100; pcb1 904 / 100 / 100. Only metrics, manifests
(file names and hashes) and run metadata are committed; no VisA image is.
Attribution: VisA, Amazon, CC BY 4.0.

## Pretrained weights

`resnet18-f37072fd.pth` is torchvision's ImageNet ResNet-18 checkpoint
(BSD-3-Clause code; ImageNet-trained weights). Download it once:

```bash
curl -L -o resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
```

The code checks its full SHA-256
(`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`) before
use. `.gitignore` excludes `*.pth`.
