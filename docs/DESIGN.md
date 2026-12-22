# Design requirements

These requirements replace the original task list in `PROJECT.md`. Each one
names where it is implemented and how it is checked.

## Goal

Find unusual regions in product images on a CPU, and measure when a learned
detector is worth its cost compared with a simple pixel baseline. The project
is a research prototype on synthetic data and the 12 VisA categories; it has no production inspection
approval.

## Data

| Requirement | Where | Check |
|---|---|---|
| Seeded synthetic data with masks, offline | `visionedge/synthetic.py` | `tests/test_legacy.py`, `tests/test_data.py` |
| Local MVTec AD category folders, optional VisA CSV | `visionedge/data.py` | VisA fixture test; MVTec layout shared with synthetic |
| Manifest with stable IDs, category, provenance, split, content hash, mask path | `Dataset.manifest()` | written into every run directory |
| Train, calibration and test disjoint by ID and by image content | `data.validate` | duplicate-injection test |
| Calibration images reserved from normal training images, never from test | `data._assign_val` | spy test: fitting never opens a test file |
| Empty normal split, empty calibration split, mismatched mask size fail loudly | `data.validate` | tests |
| Missing masks and single-class tests yield undefined metrics, not 0 or 1 | `metrics.py` | tests |

## Detectors

One contract (`visionedge/detectors/base.py`): `fit`, `score_batch`,
`heatmap`, `predict` (with stage timings), `state` and `load_state`.
Implementations: pixel mean residual, patch-v1 (the original simplified
method), a PatchCore reimplementation (two layers, greedy coreset), the pinned
anomalib 2.9.1 PatchCore, PaDiM, a small autoencoder with a fixed budget, and
EfficientAD-S (anomalib 2.9.1's model with its published teacher, trained by
our own loop for a short, recorded number of steps; images are upsampled to
the 256 px the model needs). EfficientAD needs two local files to fit, given
by `VISIONEDGE_EFFICIENTAD_TEACHER` and `VISIONEDGE_IMAGENETTE`, and none to
load a bundle.

Bundles (`visionedge/bundle.py`) record seed, weight provenance and hash,
feature layers, coreset method, memory budget, resolution, preprocessing,
device, threshold and its calibration record, dataset version and code
version. Format 1 bundles from the original code still load. A round-trip
test reloads every detector and compares scores.

## Inference and serving

One `Engine` (`visionedge/inference.py`) is used by the CLI, the FastAPI
service, the viewer and the benchmark. Input limits are enforced before full
decoding (`visionedge/imageio.py`). The API also caps file count, body size and
concurrent inference, and returns the model version with every response.

ONNX Runtime export covers the backbone feature extractor; the nearest
neighbour search and post-processing stay in NumPy/torch so preprocessing and
search are identical. `visionedge/onnx_parity.py` reports feature error,
heatmap difference, peak agreement, score change and classification
disagreement on the same images.

## Evaluation

Image AUROC, pixel AUROC, precision, recall, false rejection rate, escape
rate and confusion counts, with bootstrap intervals from resampling whole
test images. Thresholds come only from calibration (see
[DESIGN_NOTE.md](DESIGN_NOTE.md)). Distribution shift is tested one factor at a
time.

## Benchmarks

Stage timings (decode, transform, embed, search, post, render), batch sizes 1
and 8, memory bank sizes and resolutions, peak RSS per configuration in a
fresh process, five alternating-order repeats, p95 and p99 only when the
sample count supports them. Every run records revision, dirty state, data
version, seed, hardware, dependencies and command.

## Out of scope for now

GPU and TensorRT (no hardware here), approximate nearest-neighbour search
(exact search is fast enough at these bank sizes), automatic retraining,
multi-camera ingestion, production approval.
