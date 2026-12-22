# Using VisionEdge

How to install it, run the viewer and the API, run the tests and reproduce
every result. For what the results mean, see the [README](../README.md); for
how the code is organised, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md). Run every
command from the repository root.

## Install and first run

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

## Viewer, API and Docker

![Viewer: original, heatmap, mask and overlay for two detectors](images/viewer-desktop.png)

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
[DATASETS.md](DATASETS.md), and the exact commands for the VisA,
drift, seed and EfficientAD runs are at the top of
[BENCHMARKS.md](../BENCHMARKS.md). Each command writes a run directory with
the revision, dirty flag, command, seed, hardware, dependency versions,
dataset manifest and raw JSONL; `report` turns them into the tables in the
[README](../README.md) and [BENCHMARKS.md](../BENCHMARKS.md), and CI fails if
they are out of date. The
`patchcore-ref` detector needs `requirements-reference.txt` (anomalib 2.9.1);
without it that detector is recorded as skipped.
