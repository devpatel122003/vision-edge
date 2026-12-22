# VisionEdge

**When does a simple anomaly detector win?** VisionEdge puts a mean-image
pixel baseline next to patch-feature detectors (PatchCore, PaDiM) and a small
autoencoder, on CPU, using seeded synthetic parts where each nuisance factor
can be turned up one at a time. Every threshold is frozen from normal images
before any test image is seen.

![Heatmaps from the pixel baseline and learned detectors](docs/images/showcase.png)

*Real output of `scripts/make_figures.py` on synthetic data. Row 1: a scratch;
both detectors light up along it. Row 2: a good part 12 grey levels brighter;
the pixel baseline flags it, the patch detector passes it. Row 3: on the
harder v2 set the part is shifted and rotated slightly; the pixel baseline
misses this scratch and PatchCore catches it.*

## The result

On the original, perfectly aligned set both detectors catch all ten
scratches and the difference in false alarms is within calibration noise.
Once the part can move by up to 2 px and rotate by up to 5°, the pixel
baseline's ranking falls apart while the feature detectors stay near
perfect:

<!-- BEGIN GENERATED: headline -->
| synthetic set | detector | image AUROC [95% CI] | scratches flagged | good parts flagged |
|---|---|---|---|---|
| synthetic-v1 | pixel | 1.000 [1.000, 1.000] | 10 of 10 | 1 of 10 |
| synthetic-v1 | patch-v1 | 1.000 [1.000, 1.000] | 10 of 10 | 2 of 10 |
| synthetic-v2 | pixel | 0.717 [0.606, 0.829] | 11 of 40 | 3 of 40 |
| synthetic-v2 | pixel-aligned | 0.761 [0.651, 0.864] | 18 of 40 | 2 of 40 |
| synthetic-v2 | patch-v1 | 0.999 [0.996, 1.000] | 39 of 40 | 0 of 40 |
| synthetic-v2 | patchcore | 1.000 [1.000, 1.000] | 40 of 40 | 1 of 40 |

Source: [`benchmarks/20261222T040511Z-quality/results.jsonl`](benchmarks/20261222T040511Z-quality/results.jsonl) · revision `9d2a8c1ded` · seed 7 · Intel(R) Xeon(R) Processor @ 2.10GHz, 2 threads · Python 3.13.18, torch 2.16.0+cpu
<!-- END GENERATED: headline -->

The catch: shift the part by 4 px and PatchCore and PaDiM still rank good
and bad parts almost perfectly, yet reject every good part at their frozen
thresholds; a 15° rotation does the same to all three patch-feature
detectors. Details and every other table are in
[BENCHMARKS.md](BENCHMARKS.md); the argument is written up in
[docs/ARTICLE.md](docs/ARTICLE.md).

This is a research prototype on synthetic data. It makes no claim about
accuracy on real products and has no production inspection approval.

## Viewer

![Viewer: original, heatmap, mask and overlay for two detectors](docs/images/viewer-desktop.png)

The Streamlit viewer shows original, heatmap, ground-truth mask and overlay
in sync (zoom applies to all four), on a fixed colour scale with the frozen
threshold marked. Decisions are written as text. A temporary threshold
override is clearly labelled and never changes evaluation numbers. It also
has a false-positive gallery, per-defect failure counts, review notes and a
JSON report export. Uploaded images are processed in memory and not saved.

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
python -m visionedge quality     --weights resnet18-f37072fd.pth --root runs
python -m visionedge calibration --weights resnet18-f37072fd.pth --root runs
python -m visionedge shift       --weights resnet18-f37072fd.pth --root runs
python -m visionedge bench --profile full --weights resnet18-f37072fd.pth --root runs
python -m visionedge report --benchmarks runs
```

Each command writes a run directory with the revision, dirty flag, command,
seed, hardware, dependency versions, dataset manifest and raw JSONL. The
`patchcore-ref` detector needs `requirements-reference.txt` (anomalib 2.9.1);
without it that detector is recorded as skipped. For MVTec AD or VisA, see
[docs/DATASETS.md](docs/DATASETS.md).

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

The threshold is chosen once from held-out normal images and stored in the
bundle; why that matters most is explained in
[docs/DESIGN_NOTE.md](docs/DESIGN_NOTE.md).

## Limitations

- Synthetic data only. No MVTec AD, VisA or real product images have been
  run. The synthetic part is simple and high-contrast.
- `patchcore` is a reimplementation that scores images by the maximum of the
  smoothed map; `patchcore-ref` (anomalib) uses the paper's re-weighting.
- CPU only, on a shared cloud VM; latency numbers will differ on your
  machine. No GPU, TensorRT or quantised runs. EfficientAD is not
  implemented.
- The autoencoder has a deliberately small fixed training budget.
- Hosted CI has not been observed running yet; the workflow is validated
  locally.

## More

- [BENCHMARKS.md](BENCHMARKS.md): all measurements, methods and pending runs
- [docs/DESIGN.md](docs/DESIGN.md): requirements and where each is implemented and tested
- [docs/DESIGN_NOTE.md](docs/DESIGN_NOTE.md): the most consequential choice and the rejected alternative
- [docs/DATASETS.md](docs/DATASETS.md): data sources, licences and acquisition
- [docs/ARTICLE.md](docs/ARTICLE.md): engineering write-up draft
- [docs/INTERVIEW.md](docs/INTERVIEW.md): pitch, architecture walk, hard questions
- [docs/demo.md](docs/demo.md): 75-second demo script and recording steps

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
