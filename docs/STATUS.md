# Status against the v2 brief

Progress note for resuming work. Baseline: `de91631` (main). Work branch:
`claude/eloquent-pascal-b5vqfd`, committed locally, not pushed.

| Stage | Status | Evidence | Not done / next action |
|---|---|---|---|
| 0 Baseline | done | original commands rerun before changes; outputs match `benchmarks/legacy-v1`; characterization tests in `tests/test_legacy.py`; design note `docs/DESIGN_NOTE.md` | none |
| 1 Data | done (synthetic); MVTec/VisA code only | `visionedge/synthetic.py`, `data.py`; manifests in every run dir; duplicate, empty-split, mask-size and leakage tests | run MVTec AD bottle, screw, carpet once the dataset is downloaded locally (command in `docs/DATASETS.md`) |
| 2 Detectors and inference | done except EfficientAD and GPU | six detectors, round-trip test per detector; FastAPI with limits; viewer and CLI on `inference.Engine`; ONNX parity run `benchmarks/*-onnx` | EfficientAD not implemented; no GPU/TensorRT hardware |
| 3 Inspection UI | done | `viewer.py`; AppTest smoke tests; screenshots at 1440 and 390 px in `docs/images` | per-category analysis only meaningful with multi-category data |
| 4 Validation and benchmarks | done on synthetic | `benchmarks/*-quality`, `*-calibration`, `*-shift`, `*-bench-full` (36 configs × 5 repeats, no failures) | MLflow export implemented but untested against a real MLflow install |
| 5 Showcase | done | `docs/images/showcase.png`, viewer Showcase tab, `docs/ARTICLE.md` | none |
| 6 Reproducibility | done locally | run dirs with provenance; `report --check`; workflow passes actionlint; lockfile tested on Python 3.12 | no hosted CI run observed; no status badge added |
| 7 Presentation | done except recording | README, Mermaid diagram, docs, `docs/demo.md` script, `docs/LAUNCH.md`, `docs/INTERVIEW.md` | record the demo video by hand (steps in `docs/demo.md`) |

Known limitations are listed in the README and BENCHMARKS "Pending" table.
