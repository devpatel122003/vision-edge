# Legacy v1 evidence

`results.jsonl` and `manifest.json` were produced by the original
`inspect_cpu.py` (commit `de91631`) and moved here unchanged. The manifest
lists the train, calibration and test files in that order.

Recorded context from the original BENCHMARKS.md: synthetic seed 42, torch
2.16 CPU, torchvision 0.29.2, OpenCV 5.1, ONNX Runtime 1.32, one warmup batch,
one measured pass per configuration on a shared AMD EPYC 9V74 VM with a
two-CPU quota while other tests ran. No Git revision was recorded, so timings
are illustrative only. `stage_ms` holds p50 then p95 for preprocessing,
features and scoring.

The current code reproduces the thresholds (within 1e-6) and the false
positives of these records; see `tests/test_legacy.py`.
