# VisionEdge

**Visual anomaly detection on a CPU, with every threshold fixed before
testing: when does a learned detector beat a simple pixel baseline, and why
do good parts start getting rejected after a small camera change?**

VisionEdge compares eight anomaly detectors, from a mean-image pixel
difference to PatchCore and PaDiM on ResNet-18 features. It tests them on
synthetic parts, where one nuisance factor (position, rotation, lighting,
background, defect contrast) can be turned up at a time, and on all 12
categories of the real VisA dataset. Every number below is generated from a
committed run directory that records the code revision, seed, hardware and
dependency versions.

![Demo: the viewer comparing the pixel baseline with a patch-feature detector](docs/images/demo.gif)

*Unedited screen capture of the viewer ([MP4](docs/images/demo.mp4), 52 s). A
scratch lights up both detectors; a good part that is 12 grey levels brighter
fools only the pixel baseline.*

**In short**

- A plain pixel difference needs every part in exactly the same place. On
  real VisA photographs it averages AUROC 0.635; PatchCore averages 0.889.
- A small camera shift can make a good detector reject every good part while
  it still ranks parts almost perfectly. Recalibrating only the threshold on
  40 new good images fixes it.
- Six calibration images, as in the original script, make the false
  rejection rate anywhere from 2.5% to 32.5%, depending on which six. Use at
  least 19, ideally 40.
- On real data the 5% threshold holds on average (5.3% over 6,734 good
  images), but on any one batch of 100 good parts, 0% to 10% is normal.

## Reproduce a false rejection

Choose a split from [the dataset notes](docs/DATASETS.md) and follow [the usage guide](docs/USAGE.md). Keep the calibration threshold fixed and compare a good part before and after a camera change. Record both scores and whether each crosses the threshold. Recalibrating on the shifted examples would hide the effect being measured. See [the detector walkthrough](docs/HOW_IT_WORKS.md).

## Why this project

Defective parts are rare and varied, so inspection detectors are usually
trained on good parts only and flag whatever looks different. Two questions
decide whether such a detector is usable, and benchmark tables rarely answer
them: **is a learned detector worth 7 to 24 times the latency of a pixel
difference**, and **does its threshold survive a small change on the line?**
AUROC, the usual headline metric, ignores the threshold; on a line, what
matters is how many good parts get rejected at the threshold you deploy.

The project started as one script (`inspect_cpu.py`, still runnable) that
compared a pixel baseline with one patch detector on ten synthetic images and
declared them equal. Answering the two questions properly took controlled
data, a frozen threshold, confidence intervals and a study per nuisance
factor.

**Terms.** *False rejection*: share of good parts rejected. *Recall*: share
of defective parts rejected. *Image AUROC*: chance that a defective image
scores above a good one (0.5 = guessing, 1.0 = perfect), independent of the
threshold. *Conformal threshold*: set from held-out good images so that at
most 5% of new good parts are expected above it. More in
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#terms).

## What the results show

**1. Alignment decides whether the pixel baseline works.** On the original,
perfectly aligned images both detectors catch all ten scratches. Let the part
move by up to 2 px and rotate by up to 5 degrees (synthetic v2) and the pixel
baseline drops to AUROC 0.717 while the feature detectors stay at 0.999 to
1.000:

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

Aligning each image to the mean image first (`pixel-aligned`) lets the pixel
baseline survive small shifts (false rejection 5% instead of 100% at a 4 px
shift), but not large turns.

**2. Learned detectors keep their ranking under small shifts, but their
thresholds break.** Shift the part by 4 px and PatchCore still separates good
from scratched parts almost perfectly (AUROC 0.988), yet rejects **every**
good part at its frozen threshold. Recalibrating only the threshold on 40 good
images from the new condition brings false rejection back to 3% with 97%
recall. The shift moved the score scale; it did not break the model.

![False rejection and AUROC as one factor changes](docs/images/shift.png)

**3. Six calibration images make the false rejection rate a lottery.** Drawn
from the same pool, different six-image sets gave PatchCore a false rejection
rate from 2.5% to 32.5% (5th to 95th percentile); 40 images gave 2.5% every
time.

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

- **PatchCore is the most dependable choice**: best AUROC in 8 of 12
  categories, anomalib's PatchCore in 3 more. Its recall still ranges from
  22% (macaroni2) to 96% (pcb4), and across 5 seeds its pcb1 recall moved
  from 58% to 74%.
- **Alignment helps only when there is one thing to align**: it lifts the
  pixel baseline on the four circuit boards by 0.07 to 0.26 AUROC, and hurts
  where the image holds several separate objects (capsules, macaroni,
  candles).
- **AUROC alone can mislead**: the autoencoder has the best capsules AUROC
  (0.803) but flags 3 of 100 defective images at its threshold.
- **The 5% threshold holds on average**: 5.3% of 6,734 good test images were
  rejected over all 84 category-detector pairs. Single pairs range from 0% to
  14%, mostly sampling noise; the one consistent excess is PaDiM on pcb1 (9%
  to 18% at every seed), where test images drift mildly from calibration.

Every table, with confidence intervals and method: [BENCHMARKS.md](BENCHMARKS.md).

## What this means in practice

- Use a pixel baseline only when parts are fixtured and lighting is
  controlled, and register images before differencing. With registration it
  still ran 2.4 to 8 times faster than the feature detectors, in a fifth to a
  third of the memory.
- Prefer a patch-feature detector (PatchCore here) when position or
  appearance varies, but treat its threshold as something to maintain.
- After any camera, fixture or lighting change, recapture a few dozen good
  parts and recalibrate the threshold before trusting the reject rate.
- Calibrate on at least 19 good images for a 5% target (40 or more in
  practice), report false rejection and recall at the deployed threshold, and
  judge the reject rate over a few hundred parts, not one batch.

## Quick start

Python 3.12 or newer, a CPU, about 0.8 GB of disk:

```bash
git clone https://github.com/devpatel122003/vision-edge.git
cd vision-edge
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python inspect_cpu.py
python -m streamlit run viewer.py
```

This generates synthetic images, fits the pixel baseline and opens the viewer
at http://localhost:8501. Learned detectors, the API, Docker, tests and the
commands behind every result are in [docs/USAGE.md](docs/USAGE.md).

## From calibration to a decision

| Step | Implementation | What to keep constant |
| --- | --- | --- |
| Prepare images | [Image loading](visionedge/imageio.py) and [data selection](visionedge/data.py) | Split membership and preprocessing |
| Compute anomaly scores | [Detectors](visionedge/detectors/) | Detector configuration and weights |
| Set a threshold | [Calibration](visionedge/calibration.py) | Calibration examples and the requested false rejection level |
| Save and reload | [Bundle handling](visionedge/bundle.py) | Metadata, calibration and backend selection |
| Apply to a new image | [Inference](visionedge/inference.py) | Input preparation and the saved decision threshold |

Before blaming the detector for a changed prediction, compare the bundle metadata and the raw score. If the score is stable but the decision differs, investigate the threshold. If the score changes, inspect image decoding and feature extraction before recalibrating.

The [detector tests](tests/test_detectors.py) and [data tests](tests/test_data.py) are useful starting points for a local change. The [benchmark record](BENCHMARKS.md) covers the broader evaluation.

## Documentation

- [docs/USAGE.md](docs/USAGE.md): install, viewer, API, Docker, tests, reproducing the results
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): pipeline, the eight detectors, threshold, speed and memory, terms
- [BENCHMARKS.md](BENCHMARKS.md): every table, the method behind it and what is still pending
- [docs/DESIGN_NOTE.md](docs/DESIGN_NOTE.md): the threshold decision and the rejected alternative
- [docs/DESIGN.md](docs/DESIGN.md): requirements and where each is implemented and tested
- [docs/DATASETS.md](docs/DATASETS.md): data sources, licences and download steps

## Limitations

- MVTec AD has not been run (its licence requires a manual download).
  Synthetic parts are simple and high-contrast.
- CPU only, on a shared cloud VM, so latency will differ on your machine. No
  GPU, TensorRT or quantised runs.
- EfficientAD is trained for 1,000 of the paper's 70,000 steps; at that
  budget it trails PatchCore on candle, capsules and pcb1 (AUROC 0.586 to
  0.816), which describes the short training, not the method
  ([BENCHMARKS.md section 11](BENCHMARKS.md#11-efficientad-s-with-short-cpu-training)).
- No accuracy claim is made about any real production line.

## License and attribution

Code: [MIT License](LICENSE). Datasets and pretrained weights keep their own
licences and are not included in this repository.

- VisA: Y. Zou et al., ECCV 2022 (CC BY 4.0). MVTec AD: P. Bergmann et al.,
  CVPR 2019 (CC BY-NC-SA 4.0).
- PatchCore: K. Roth et al., CVPR 2022; reference implementation
  [anomalib](https://github.com/open-edge-platform/anomalib) (Apache-2.0).
  PaDiM: T. Defard et al., ICPR 2020 workshops. EfficientAD: K. Batzner,
  L. Heckler and R. König, WACV 2024; model code and pretrained teacher from
  anomalib, penalty images from fast.ai's ImageNette (a subset of ImageNet).
- ResNet-18 weights: [torchvision](https://github.com/pytorch/vision)
  (BSD-3-Clause).

Full titles: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#references).
