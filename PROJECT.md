# VisionEdge | Industrial anomaly detection on CPU

**New repository** — devpatel122003/vision-edge
**Release goal** — Identify abnormal regions and quantify the tradeoff between inspection quality and inference time.

Build from scratch. Use local fixtures and free tools by default. Never commit secrets, personal data, employer code, model weights or restricted datasets.

## Demonstration

Inspect a normal image and a damaged sample. Display originals, heatmaps, anomaly scores, threshold and processing time. Explain a false alarm from the evaluation set. Label synthetic examples clearly.

## Required milestones

1. **Data contract.** Use Python, PyTorch, OpenCV and a compatible pinned PatchCore implementation. Accept a local MVTec AD directory with one category such as bottle. Document how to obtain data under its license. Never bundle restricted images. Add a seeded generator of simple textured shapes, scratches and masks for offline smoke tests. Validate file shapes and split manifests.
2. **Baseline.** Align sizes and normalize inputs. Fit a mean-image pixel residual detector on normal training samples. Reserve normal validation samples for threshold calibration, for example the 95th percentile of validation scores. Keep test labels out of fitting and threshold selection.
3. **PatchCore.** Extract patch features from a frozen pretrained backbone, construct a bounded normal feature memory bank and score nearest-neighbor distances. Expose memory budget and batch size. Save preprocessing, model revision, selected features, memory bank and threshold as a versioned bundle. Provide a local weight path. A missing weight file must produce clear instructions.
4. **Serve and compare.** Implement a local Streamlit viewer and a batch evaluation CLI sharing one inference function. Reject invalid or oversized images. Export the supported feature extractor to ONNX Runtime, keeping identical preprocessing and neighbor search. Check feature differences and classification agreement before reporting any speedup. Record unsupported export operations explicitly.

## Acceptance checks

- [ ] A clean CPU run generates synthetic fixtures, fits the baseline and produces a score and aligned heatmap. A saved bundle reproduces scores within documented tolerance.
- [ ] Train, validation and test IDs are disjoint. Replacing test labels cannot change the threshold. Single-class splits mark AUROC undefined.
- [ ] Run both detectors on the same category when available. Report image AUROC, precision, recall, false positives and pixel AUROC where masks exist. Distinguish synthetic and real results.
- [ ] Time preprocessing, embedding and search separately. Report p50/p95 latency, images/sec, peak RAM and memory bank size for batch sizes 1 and 8 after warmup.

**Scale decision.** Plot quality versus memory bank size before adding approximate search. Defer GPU optimization, automatic retraining and multi-camera ingestion. Document that the demo has no production inspection approval.

## Release checklist

- [ ] Provide one documented command each for setup, tests, demo and a small benchmark. Prefer native project commands. Include prerequisites, example inputs, expected outputs and cleanup.
- [ ] Run formatting, static checks, unit tests and integration tests. Add CI for the deterministic suite. Stub external services at their boundaries and clearly identify simulated results. Verify the demo from a clean checkout when possible.
- [ ] Put a short demo and an architecture diagram near the top of README. Include the main tradeoff, known limitations and a failure case. Use actual output for screenshots.
- [ ] Supply a reproducible benchmark script and BENCHMARKS.md with dataset, seed, code revision, hardware, versions, warmup, repetitions and measured results. Keep raw machine-readable output. Label unrun experiments pending. Do not invent metrics.
- [ ] Finish with changed files, commands and outcomes, missing dependencies, remaining risks and a 60-second interview walkthrough. Draft two resume bullets grounded in verified work only.

If a dependency is unavailable, finish independent work and provide exact reproduction commands. Keep the required implementation distinct from any fallback. Leave stretch work for a later change.
