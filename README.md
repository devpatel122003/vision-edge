# VisionEdge

**Visual anomaly detection on a CPU, with every threshold fixed before
testing: when does a learned detector beat a simple pixel baseline, and why
do good parts start getting rejected after a small camera change?**

VisionEdge compares eight anomaly detectors, from a mean-image pixel
difference to PatchCore and PaDiM on ResNet-18 features, on synthetic parts
where one nuisance factor (position, rotation, lighting, background, defect
contrast) can be turned up at a time, and on all 12 categories of the real
VisA dataset (EfficientAD, which needs long training, on three of them).
Every decision threshold is fixed from good images only, before any test
image is scored, and every number in this README is generated from a
committed run directory that records the code revision, seed, hardware and
dependency versions.

**In short**

- A plain pixel difference needs every part in exactly the same place.
  On real VisA photographs it averages AUROC 0.635; PatchCore averages 0.889.
- A small camera shift can make a good detector reject every good part while
  it still ranks parts almost perfectly. Recalibrating only the threshold on
  40 new good images fixes it.
- Six calibration images, as in the original script, make the false
  rejection rate anywhere from 2.5% to 32.5%, depending on which six. Use at
  least 19, ideally 40.
- On real data the 5% threshold holds on average (5.3% over 6,734 good
  images), but on any one batch of 100 good parts, 0% to 10% is normal.

**Contents:** [Why](#why-this-project) ·
[Terms](#terms-used-here) · [Results](#what-the-results-show) ·
[In practice](#what-this-means-in-practice) ·
[Viewer and API](#viewer-api-and-docker) · [Quick start](#quick-start) ·
[Reproduce](#reproduce-the-experiments) · [How it works](#how-it-works) ·
[Limitations](#limitations)

![Demo: the viewer comparing the pixel baseline with a patch-feature detector](docs/images/demo.gif)

*Unedited screen capture of the viewer ([MP4](docs/images/demo.mp4), 52 s),
recorded by `scripts/record_demo.py`. A scratch lights up both detectors; a
good part that is 12 grey levels brighter fools only the pixel baseline; the
evaluation tab shows per-defect counts and every false alarm.*

## Why this project

In visual inspection, defective parts are rare and varied, so detectors are
usually trained on good parts only and flag whatever looks different. Two
questions decide whether such a detector is usable, and benchmark tables
rarely answer them:

1. **Is a learned detector worth its cost?** A pixel difference against a
   mean image is tiny and fast. Deep feature detectors need a backbone,
   memory for a feature bank and, measured here, 7 to 24 times the
   latency. When does that pay off?
2. **Does the threshold survive the real world?** AUROC, the usual headline
   metric, ignores the threshold entirely. On a line, what matters is how
   many good parts get rejected at the threshold you actually deploy, and
   whether that holds when the camera moves a few pixels or the lighting
   changes.

This repository started as a single script (`inspect_cpu.py`, kept and still
runnable) that compared the pixel baseline with one patch detector on ten
synthetic images and declared them equal. Rebuilding it to answer the two
questions above meant controlled data, a frozen threshold, confidence
intervals and a study per nuisance factor.

## Terms used here

- **Anomaly detector:** trained on good parts only; it gives each image a
  score, and a high score means "looks unlike the good parts".
- **Threshold:** the score above which a part is rejected. It is set from
  **calibration images**, good images held out from training and never used
  for anything else.
- **Conformal threshold:** the rule used here. With n calibration images, it
  takes the k-th smallest score, k = ceil((n+1) x 0.95), which keeps the
  expected share of new good parts above it at no more than 5%. It needs at
  least 19 images for a 5% target.
- **False rejection:** the share of good parts rejected at the threshold.
  **Recall:** the share of defective parts rejected.
- **Image AUROC:** the chance that a random defective image scores higher
  than a random good one (0.5 = guessing, 1.0 = perfect). It ignores the
  threshold, which is why this project always reports false rejection and
  recall next to it. **Pixel AUROC** is the same per pixel against the
  defect mask, so it measures how well the heatmap points at the defect.
- **Drift AUC:** the chance that a good test image scores higher than a
  good calibration image; 0.5 means the two look the same to the model.

## What the results show

**1. Alignment decides whether the pixel baseline works.** On the original,
perfectly aligned images every detector catches all ten scratches. Let the
part move by up to 2 px and rotate by up to 5 degrees (synthetic v2) and the
pixel baseline's AUROC drops to 0.717, while the feature detectors stay at
0.999 to 1.000:

<!-- BEGIN GENERATED: headline -->
| synthetic set | detector | image AUROC [95% CI] | scratches flagged | good parts flagged |
|---|---|---|---|---|
| synthetic-v1 | pixel | 1.000 [1.000, 1.000] | 10 of 10 | 1 of 10 |
| synthetic-v1 | patch-v1 | 1.000 [1.000, 1.000] | 10 of 10 | 2 of 10 |
| synthetic-v2 | pixel | 0.717 [0.606, 0.829] | 11 of 40 | 3 of 40 |
| synthetic-v2 | pixel-aligned | 0.761 [0.651, 0.864] | 18 of 40 | 2 of 40 |
| synthetic-v2 | patch-v1 | 0.999 [0.996, 1.000] | 39 of 40 | 0 of 40 |
| synthetic-v2 | patchcore | 1.000 [1.000, 1.000] | 40 of 40 | 1 of 40 |

Source: [`benchmarks/20261222T040511Z-quality/results.jsonl`](benchmarks/20261222T040511Z-quality/results.jsonl) · revision `f0356ec329` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu
<!-- END GENERATED: headline -->

Registering each image to the mean image before differencing
(`pixel-aligned`) recovers part of the gap, and it is what lets the pixel
baseline survive small shifts: at a 4 px shift its false rejection is 5%
instead of 100%, and at a 15 degree rotation 0% instead of 100%. It cannot
undo 90 or 180 degree turns, and over five seeds it still averages AUROC
0.812 against 1.000 for PatchCore and PaDiM.

**2. Learned detectors keep their ranking under small shifts, but their
thresholds break.** Shift the part by 4 px and PatchCore still separates
good from scratched parts almost perfectly (AUROC 0.988), yet it rejects
**every** good part at its frozen threshold. A 15 degree rotation does the
same. Recalibrating only the threshold on 40 good images from the new
condition, with the model unchanged, brings false rejection back to 3% with
97% recall. The shift moved the score scale; it did not break the model.

![False rejection and AUROC as one factor changes](docs/images/shift.png)

**3. Six calibration images make the false rejection rate a lottery.** The
original script set its threshold at the 95th percentile of six good images.
Drawing many such six-image sets from the same pool and applying each to the
same test set, PatchCore's false rejection ranged from 2.5% to 32.5% (5th to
95th percentile of draws). With 40 images it was 2.5% every time. The
conformal rule used here also says up front when a set is too small: it needs
at least 19 images for a 5% target.

**4. On real images the same lessons hold, and the gaps get bigger.** All 12
VisA categories (real photographs at 224 px, conformal 5% threshold):

<!-- BEGIN GENERATED: visasummary -->
| category | pixel AUROC | pixel-aligned AUROC | PatchCore AUROC | PatchCore recall | PatchCore false rejection | best image AUROC |
|---|---|---|---|---|---|---|
| candle | 0.761 | 0.698 | 0.933 | 79.0% | 6.0% | patchcore (0.933) |
| capsules | 0.476 | 0.450 | 0.769 | 40.0% | 3.3% | autoencoder (0.803) |
| pcb1 | 0.761 | 0.830 | 0.895 | 74.0% | 9.0% | patchcore (0.895) |
| pcb2 | 0.746 | 0.886 | 0.888 | 68.0% | 6.0% | patchcore (0.888) |
| pcb3 | 0.612 | 0.746 | 0.881 | 63.0% | 6.9% | patchcore-ref (0.886) |
| pcb4 | 0.695 | 0.954 | 0.980 | 96.0% | 8.9% | patchcore (0.980) |
| cashew | 0.565 | 0.677 | 0.952 | 65.0% | 0.0% | patchcore (0.952) |
| macaroni1 | 0.730 | 0.668 | 0.808 | 37.0% | 2.0% | patchcore-ref (0.817) |
| macaroni2 | 0.527 | 0.433 | 0.713 | 22.0% | 3.0% | patchcore (0.713) |
| chewinggum | 0.556 | 0.726 | 0.984 | 92.0% | 0.0% | patchcore (0.984) |
| fryum | 0.686 | 0.667 | 0.875 | 60.0% | 0.0% | patchcore-ref (0.892) |
| pipe_fryum | 0.510 | 0.544 | 0.989 | 91.0% | 4.0% | patchcore (0.989) |
| **mean of 12** | 0.635 | 0.690 | 0.889 | 65.6% | 4.1% |  |

Recall and false rejection at the conformal 5% threshold. Every detector, with confidence intervals: [BENCHMARKS.md section 7](BENCHMARKS.md#7-real-images-visa).

Source: [`benchmarks/20261222T032944Z-visa/results.jsonl`](benchmarks/20261222T032944Z-visa/results.jsonl) · revision `3a9c881b62` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu

Source: [`benchmarks/20261222T053935Z-visa/results.jsonl`](benchmarks/20261222T053935Z-visa/results.jsonl) · revision `f8adb01d49` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu

Source: [`benchmarks/20261222T053938Z-visa/results.jsonl`](benchmarks/20261222T053938Z-visa/results.jsonl) · revision `f8adb01d49` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu
<!-- END GENERATED: visasummary -->

- **PatchCore is the most dependable choice.** It has the best image AUROC
  in 8 of 12 categories (anomalib's PatchCore in 3 more) and averages 0.889
  against 0.635 for the pixel baseline. Its recall still ranges from 22% on
  macaroni2 to 96% on pcb4, so "works on VisA" depends heavily on the part.
  Refit with 5 seeds on candle, capsules and pcb1, its AUROC moves by at
  most 0.06 but its recall by up to 16 points (pcb1: 58% to 74%).
- **Alignment helps only when there is one thing to align.** Registering
  before differencing lifts the pixel baseline on the four circuit boards
  (by 0.07 to 0.26 AUROC) and on chewing gum and cashew, but lowers it where
  the image holds several separate objects (capsules, macaroni, candles).
- **AUROC alone can mislead.** The autoencoder has the best capsules AUROC
  (0.803) but flags 3 of 100 defective images at its threshold. Feature
  detectors localise defects well (pixel AUROC mostly 0.93 to 0.99) even
  where their image-level decision is weak.
- **The 5% threshold holds on real data, but only on average.** Pooled over
  all 84 category-detector pairs, 5.3% of 6,734 good test images were
  rejected. Single pairs range from 0% to 14%, and only 3 of 84 fall outside
  what random sampling of 50 to 101 good test images would produce at a true
  5% rate. Comparing calibration and test scores directly (drift AUC 0.42 to
  0.63) shows at most a mild shift, mainly on pcb1, where PaDiM rejects 9%
  to 18% of good boards at each of 5 seeds. Otherwise, with 90 to 181
  calibration images the remaining spread is mostly sampling noise, and a line
  should judge false rejection over weeks, not over one batch of 100 parts.

## What this means in practice

- Use a pixel baseline only when parts are fixtured and lighting is
  controlled, and register images before differencing; with registration
  it still ran 2.4 to 8 times faster per image than the feature detectors
  here, in a fifth to a third of the memory.
- Prefer a patch-feature detector (PatchCore here) when position or
  appearance varies, but treat its threshold as something to maintain, not a
  constant.
- After any camera, fixture or lighting change, recapture a few dozen good
  parts and recalibrate the threshold before trusting the reject rate; this
  repository shows that this alone recovers the false rejection rate when
  the model's ranking is still intact.
- Calibrate on at least 19 good images for a 5% target (40 or more in
  practice), and report false rejection and recall at the deployed
  threshold, not only AUROC. Judge the reject rate over a few hundred good
  parts: on 50 to 100 parts, 0% to 10% is normal scatter around a true 5%.

## Viewer, API and Docker

![Viewer: original, heatmap, mask and overlay for two detectors](docs/images/viewer-desktop.png)

The Streamlit viewer (`viewer.py`) shows original, heatmap, ground-truth mask
and overlay in sync, on a fixed colour scale with the frozen threshold marked,
for two detectors side by side. Decisions are written as text, not only
colour. A temporary threshold override is labelled as such and never changes
evaluation numbers. It also has a false-positive gallery, per-defect failure
counts, review notes and a JSON report export. Uploaded images stay in memory.

The same `Engine` serves a FastAPI endpoint (`POST /v1/score`, `GET /health`)
with request limits, and the CLI. A CPU Docker image packages the API; CI
builds it, serves a bundle and checks a scratched image is flagged:

```bash
docker build -t visionedge .
python inspect_cpu.py   # writes artifacts/pixel.npz
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/models:ro" visionedge serve --bundle /models/pixel.npz --host 0.0.0.0
```

## Quick start

Prerequisites: Python 3.12 or newer, Linux (macOS should work but is
untested), a CPU, and disk for the virtual environment: about 0.8 GB for the
core install, about 1.2 GB with CPU PyTorch (measured on Linux x86-64).

```bash
git clone https://github.com/devpatel122003/vision-edge.git
cd vision-edge
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python inspect_cpu.py
python -m streamlit run viewer.py
```

`inspect_cpu.py` generates the synthetic v1 images into `./synthetic`, fits
the pixel baseline and writes `./artifacts/pixel.npz`; it prints one JSON line
of split counts and two of results (batch 1 and 8). The viewer opens at
http://localhost:8501. Stop it with Ctrl+C.

**Learned detectors** need PyTorch and torchvision's ResNet-18 weights (45 MB,
SHA-256 checked, never committed):

```bash
python -m pip install -r requirements-deep.txt --extra-index-url https://download.pytorch.org/whl/cpu
curl -L -o resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
python inspect_cpu.py --weights resnet18-f37072fd.pth --export
python -m streamlit run viewer.py   # finds resnet18-f37072fd.pth in this folder
```

**Local API** on the same inference path:

```bash
python -m pip install -r requirements-api.txt
python -m visionedge serve --bundle artifacts/pixel.npz
```

```bash
curl -F files=@synthetic/test/scratch/0.png http://127.0.0.1:8000/v1/score
```

`GET /health` returns the model version. Requests are limited to 8 files,
5 MB per file, 16 to 4096 px per side, and 2 concurrent inferences (503 when
busy).

**Tests**

```bash
python -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
```

The suite uses synthetic data and a seeded random-init backbone, so it never
downloads weights. On a core-only install the torch tests are skipped.

**Cleanup**

```bash
rm -rf synthetic artifacts runs .venv
```

## Reproduce the experiments

```bash
python -m pip install -r requirements-dev.txt -r requirements-reference.txt --extra-index-url https://download.pytorch.org/whl/cpu
curl -L -o resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
python -m visionedge quality     --weights resnet18-f37072fd.pth --root runs
python -m visionedge calibration --weights resnet18-f37072fd.pth --root runs
python -m visionedge shift       --weights resnet18-f37072fd.pth --root runs
python -m visionedge seeds       --weights resnet18-f37072fd.pth --root runs
python -m visionedge bench --profile full --weights resnet18-f37072fd.pth --root runs
python -m visionedge report --benchmarks runs
```

VisA needs a separate download (1.9 GB, CC BY 4.0) and EfficientAD needs a
teacher model and ImageNette; the steps are in
[docs/DATASETS.md](docs/DATASETS.md), and the exact commands for the VisA,
drift, seed and EfficientAD runs are at the top of
[BENCHMARKS.md](BENCHMARKS.md). Each command writes a run directory with
the revision, dirty flag, command, seed, hardware, dependency versions,
dataset manifest and raw JSONL; `report` turns them into the tables here and
in [BENCHMARKS.md](BENCHMARKS.md), and CI fails if the two disagree. The
`patchcore-ref` detector needs `requirements-reference.txt` (anomalib 2.9.1);
without it that detector is recorded as skipped.

## How it works

```mermaid
flowchart LR
  subgraph data [Data]
    SYN["synthetic.py<br/>v1, v2, shift sets"] --> DS["data.py<br/>manifest, split and duplicate checks"]
    EXT[("MVTec AD / VisA<br/>user supplied")] --> DS
  end
  W[("resnet18-f37072fd.pth<br/>SHA-256 checked")] --> FE["features.py"]
  DS -- "train normals" --> FIT["pipeline.fit"]
  FE --> DET["detectors/<br/>pixel, pixel-aligned, patch-v1,<br/>patchcore, patchcore-ref, padim,<br/>autoencoder, efficientad"]
  FIT --> DET
  DS -- "calibration normals" --> CAL["calibration.py<br/>conformal threshold"]
  DET --> CAL --> BUN["bundle.py<br/>.npz + metadata"]
  BUN --> ENG["inference.Engine"]
  ENG --> CLI["inspect_cpu.py<br/>python -m visionedge"]
  ENG --> API["api.py (FastAPI)"]
  ENG --> VIEW["viewer.py (Streamlit)"]
  ENG --> EVAL["pipeline.evaluate<br/>metrics.py"]
  ENG --> BENCH["bench.py"]
  FE --> ONNX["onnx_parity.py<br/>ONNX Runtime"]
  EVAL --> RES["benchmarks/*/results.jsonl"]
  BENCH --> RES
  RES --> REP["report.py<br/>tables and plots"]
```

| Detector | What it compares | Model state |
|---|---|---|
| `pixel` | each pixel with the mean of the good training images | one mean image |
| `pixel-aligned` | the same, after aligning the image to the mean (OpenCV ECC, rotation plus translation) and normalising brightness | one mean image |
| `patch-v1` | ResNet-18 layer-2 patch features with their nearest neighbour in a random subset of training patches (the original method) | feature bank |
| `patchcore` | layer-2 and layer-3 features against a greedy coreset, as in PatchCore (reimplemented here) | feature bank |
| `patchcore-ref` | anomalib 2.9.1's PatchCore on the same weights, as a reference | feature bank |
| `padim` | a Gaussian per feature-map position, scored by Mahalanobis distance | means and covariances |
| `autoencoder` | the reconstruction error of a small convolutional autoencoder | network weights |
| `efficientad` | EfficientAD-S (anomalib 2.9.1 model, published pretrained teacher): a student network and an autoencoder trained to predict the teacher's features; short CPU training | network weights |

The threshold is chosen once from held-out good images with a conformal rule
(target 5% false rejection) and stored in the model bundle with the
calibration details; test labels cannot reach it, and a unit test checks
that relabelling test images cannot move it.
[docs/DESIGN_NOTE.md](docs/DESIGN_NOTE.md) explains why this choice matters
more than the choice of detector.

Speed and memory (CPU, 2 threads, full table in
[BENCHMARKS.md](BENCHMARKS.md#5-latency-throughput-and-memory)): one 128 px image takes 1.7 ms
with the pixel baseline, 3.9 ms with the aligned pixel baseline, 12 to 31 ms
with the patch detectors and 23 ms with PaDiM; at 224 px, 3.3 ms (13 ms
aligned) against 32 to 78 ms. Peak memory is about 140 to 160 MiB for the
pixel baselines and 490 to 740 MiB for the backbone detectors. Most of the
time goes to the ResNet-18 forward pass, not the nearest-neighbour search,
and running that backbone with ONNX Runtime instead of PyTorch makes the
backbone detectors 1.2 to 2.3 times faster with the same scores (largest score
change 1.8e-5 and no decision changed; section 6 of BENCHMARKS.md).

## Repository layout

| Path | Contents |
|---|---|
| `visionedge/` | the package: data, synthetic generator, detectors, calibration, metrics, studies, benchmark, report, API |
| `inspect_cpu.py` | the original script's interface, now running on the package |
| `viewer.py` | Streamlit viewer |
| `benchmarks/` | committed run directories (metrics, manifests and metadata; no images or weights) |
| `tests/` | unit and integration tests on seeded synthetic data |
| `scripts/` | figure, screenshot and demo recording scripts |
| `docs/` | design requirements, design note, dataset sources and images |

## Limitations

- Real images cover the 12 VisA categories at 224 px; MVTec AD has
  not been run (its licence requires a manual download). Synthetic parts are
  simple and high-contrast.
- `patchcore` scores an image by the maximum of its smoothed map;
  `patchcore-ref` (anomalib) uses the paper's re-weighting. They agree on
  synthetic data; on VisA the reimplementation averages slightly higher
  (image AUROC 0.889 against 0.875 over 12 categories).
- CPU only, measured on a shared cloud VM, so latency will differ on your
  machine. No GPU, TensorRT or quantised runs.
- EfficientAD is trained for 1,000 of the paper's 70,000 steps, because a CPU
  step takes seconds. At that budget it scores AUROC 1.000 on synthetic v2
  but trails PatchCore on candle, capsules and pcb1 (0.586 to 0.816); these
  numbers describe the short training, not the method
  ([BENCHMARKS.md section 11](BENCHMARKS.md#11-efficientad-s-with-short-cpu-training)).
- The autoencoder has a deliberately small, fixed training budget.
- No accuracy claim is made about any real production line.

## More

- [BENCHMARKS.md](BENCHMARKS.md): every table, the method behind it and what is still pending
- [docs/DESIGN.md](docs/DESIGN.md): requirements and where each is implemented and tested
- [docs/DESIGN_NOTE.md](docs/DESIGN_NOTE.md): the threshold decision and the rejected alternative
- [docs/DATASETS.md](docs/DATASETS.md): data sources, licences and download steps

## License

The code is released under the [MIT License](LICENSE). Datasets and
pretrained weights keep their own licences, listed below; none of them are
included in this repository.

## Attribution

- MVTec AD: P. Bergmann et al., "MVTec AD: A Comprehensive Real-World Dataset
  for Unsupervised Anomaly Detection", CVPR 2019 (CC BY-NC-SA 4.0; not
  included).
- VisA: Y. Zou et al., "SPot-the-Difference Self-Supervised Pre-training for
  Anomaly Detection and Segmentation", ECCV 2022 (CC BY 4.0; not included).
- PatchCore: K. Roth et al., "Towards Total Recall in Industrial Anomaly
  Detection", CVPR 2022. Reference implementation:
  [anomalib](https://github.com/open-edge-platform/anomalib) (Apache-2.0).
- PaDiM: T. Defard et al., "PaDiM: a Patch Distribution Modeling Framework for
  Anomaly Detection and Localization", ICPR 2020 workshops.
- EfficientAD: K. Batzner, L. Heckler and R. König, "EfficientAD: Accurate
  Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024. Model
  code and pretrained teacher from anomalib; penalty images from fast.ai's
  ImageNette, a subset of ImageNet (not included).
- ResNet-18 weights: [torchvision](https://github.com/pytorch/vision)
  (BSD-3-Clause).
