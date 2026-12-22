# VisionEdge

**Visual anomaly detection on a CPU, measured honestly: when does a learned
detector beat a simple pixel baseline, and why do good parts start getting
rejected after a small camera change?**

VisionEdge compares seven anomaly detectors, from a mean-image pixel
difference to PatchCore and PaDiM on ResNet-18 features, on synthetic parts
where one nuisance factor (position, rotation, lighting, background, defect
contrast) can be turned up at a time, and on three categories of the real
VisA dataset. Every decision threshold is fixed from good images only, before
any test image is scored, and every number in this README is generated from a
committed run directory that records the code revision, seed, hardware and
dependency versions.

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
   memory for a feature bank and, measured here, 7 to 24 times the latency. When does that
   pay off?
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
(`pixel-aligned`) recovers part of the gap, and it is what makes the pixel
baseline robust to small shifts: at a 4 px shift its false rejection is 5%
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

**4. On real images the same lessons hold, and the gaps get bigger.** Three
VisA categories (real photographs at 224 px, conformal 5% threshold):

<!-- BEGIN GENERATED: visa -->
| data | detector | image AUROC [95% CI] | pixel AUROC | TP/FP/TN/FN | recall | false rejection | threshold rule |
|---|---|---|---|---|---|---|---|
| candle | pixel | 0.761 [0.698, 0.827] | 0.774 | 32/5/95/68 | 32.0% | 5.0% | conformal (n=180) |
| candle | pixel-aligned | 0.698 [0.624, 0.770] | 0.822 | 27/2/98/73 | 27.0% | 2.0% | conformal (n=180) |
| candle | patch-v1 | 0.833 [0.781, 0.886] | 0.953 | 32/6/94/68 | 32.0% | 6.0% | conformal (n=180) |
| candle | patchcore | 0.933 [0.895, 0.965] | 0.962 | 79/6/94/21 | 79.0% | 6.0% | conformal (n=180) |
| candle | patchcore-ref | 0.911 [0.870, 0.953] | 0.958 | 67/4/96/33 | 67.0% | 4.0% | conformal (n=180) |
| candle | padim | 0.860 [0.809, 0.911] | 0.973 | 32/5/95/68 | 32.0% | 5.0% | conformal (n=180) |
| candle | autoencoder | 0.678 [0.601, 0.757] | 0.820 | 19/4/96/81 | 19.0% | 4.0% | conformal (n=180) |
| capsules | pixel | 0.476 [0.388, 0.560] | 0.837 | 8/5/55/92 | 8.0% | 8.3% | conformal (n=108) |
| capsules | pixel-aligned | 0.450 [0.361, 0.540] | 0.666 | 8/5/55/92 | 8.0% | 8.3% | conformal (n=108) |
| capsules | patch-v1 | 0.607 [0.520, 0.696] | 0.931 | 9/2/58/91 | 9.0% | 3.3% | conformal (n=108) |
| capsules | patchcore | 0.769 [0.699, 0.839] | 0.935 | 40/2/58/60 | 40.0% | 3.3% | conformal (n=108) |
| capsules | patchcore-ref | 0.716 [0.639, 0.793] | 0.933 | 22/2/58/78 | 22.0% | 3.3% | conformal (n=108) |
| capsules | padim | 0.568 [0.481, 0.656] | 0.902 | 11/2/58/89 | 11.0% | 3.3% | conformal (n=108) |
| capsules | autoencoder | 0.803 [0.728, 0.869] | 0.891 | 3/0/60/97 | 3.0% | 0.0% | conformal (n=108) |
| pcb1 | pixel | 0.761 [0.693, 0.826] | 0.901 | 16/8/92/84 | 16.0% | 8.0% | conformal (n=181) |
| pcb1 | pixel-aligned | 0.830 [0.773, 0.883] | 0.859 | 29/8/92/71 | 29.0% | 8.0% | conformal (n=181) |
| pcb1 | patch-v1 | 0.842 [0.785, 0.895] | 0.971 | 44/8/92/56 | 44.0% | 8.0% | conformal (n=181) |
| pcb1 | patchcore | 0.895 [0.851, 0.938] | 0.983 | 74/9/91/26 | 74.0% | 9.0% | conformal (n=181) |
| pcb1 | patchcore-ref | 0.888 [0.839, 0.930] | 0.981 | 55/7/93/45 | 55.0% | 7.0% | conformal (n=181) |
| pcb1 | padim | 0.888 [0.839, 0.930] | 0.988 | 66/14/86/34 | 66.0% | 14.0% | conformal (n=181) |
| pcb1 | autoencoder | 0.424 [0.346, 0.501] | 0.637 | 4/6/94/96 | 4.0% | 6.0% | conformal (n=181) |

Source: [`benchmarks/20261222T032944Z-visa/results.jsonl`](benchmarks/20261222T032944Z-visa/results.jsonl) · revision `3a9c881b62` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu
<!-- END GENERATED: visa -->

- **PatchCore is the most dependable choice**: best image AUROC on candle
  (0.933) and pcb1 (0.895), and it catches 79% and 74% of their defects at
  the 5% threshold. Capsules are much harder for every detector: PatchCore
  catches 40%.
- **The pixel baseline fails exactly where alignment is impossible.** On
  capsules, which lie loose in random positions, it is at chance (AUROC
  0.476), and alignment cannot help (0.450). On pcb1, a board in a fixed
  position, aligning first lifts it from 0.761 to 0.830.
- **AUROC alone can mislead.** The autoencoder has the best capsules AUROC
  (0.803) but flags 3 of 100 defective images at its threshold. Feature
  detectors localise defects well (pixel AUROC 0.90 to 0.99) even where their
  image-level decision is weak.
- **Thresholds drift on real data too, and fixing it is a trade-off.** On
  pcb1 the detectors reject 6% to 14% of good boards against a 5% target,
  despite 181 calibration images. A follow-up measurement confirms a mild
  shift: pcb1's test good images score slightly higher than its calibration
  images (drift AUC up to 0.62, against about 0.5 on candle). Recalibrating on
  test-split good images brings false rejection to 3% to 5% but lowers recall
  (PatchCore from 74% to 50%), partly because a threshold set from about 50
  images is conservative.

## What this means in practice

- Use a pixel baseline only when parts are fixtured and lighting is
  controlled, and register images before differencing; with registration it still ran 2.4 to 8
  times faster per image than the feature detectors here, in a fifth to a third
  of the memory.
- Prefer a patch-feature detector (PatchCore here) when position or
  appearance varies, but treat its threshold as something to maintain, not a
  constant.
- After any camera, fixture or lighting change, recapture a few dozen good
  parts and recalibrate the threshold before trusting the reject rate; this
  repository shows that this alone recovers the false rejection rate when
  the model's ranking is still intact.
- Calibrate on at least 19 good images for a 5% target (40 or more in
  practice), and report false rejection and recall at the deployed
  threshold, not only AUROC.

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

VisA needs a separate download (1.9 GB, CC BY 4.0); the steps are in
[docs/DATASETS.md](docs/DATASETS.md). Each command writes a run directory with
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
  FE --> DET["detectors/<br/>pixel, patch-v1, patchcore,<br/>patchcore-ref, padim, autoencoder"]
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
calibration details; test labels cannot reach it, and a test proves that.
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

- Real images cover three VisA categories at 224 px, one seed; MVTec AD has
  not been run (its licence requires a manual download). Synthetic parts are
  simple and high-contrast.
- `patchcore` scores an image by the maximum of its smoothed map;
  `patchcore-ref` (anomalib) uses the paper's re-weighting. They agree on
  synthetic data; on VisA the reimplementation scores slightly higher.
- CPU only, measured on a shared cloud VM, so latency will differ on your
  machine. No GPU, TensorRT or quantised runs.
- EfficientAD is trained for a small fraction of the paper's 70,000 steps,
  because a CPU step takes seconds; its results describe that short training,
  not the method at full budget.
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
- ResNet-18 weights: [torchvision](https://github.com/pytorch/vision)
  (BSD-3-Clause).
