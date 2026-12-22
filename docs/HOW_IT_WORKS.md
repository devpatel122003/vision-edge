# How VisionEdge works

The data flow, the eight detectors, how the threshold is set, and where the
time goes. Definitions of the metrics and the papers behind each method are
at the end.

## Pipeline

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
[DESIGN_NOTE.md](DESIGN_NOTE.md) explains why this choice matters
more than the choice of detector.

Speed and memory (CPU, 2 threads, full table in
[BENCHMARKS.md](../BENCHMARKS.md#5-latency-throughput-and-memory)): one 128 px image takes 1.7 ms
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

## Terms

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

## References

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
