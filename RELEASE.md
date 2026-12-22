# Local verification

Files added include .github/workflows/test.yml, .gitignore, PROJECT.md, inspect_cpu.py, manifest.json, requirements.txt, results.jsonl, test_cpu.py, viewer.py, README.md, BENCHMARKS.md and RELEASE.md.

Local tests passed with `python -m pytest -q`. Both detectors found all ten scratches. The pixel baseline flagged one normal sample and the patch detector flagged two. ONNX matched all classifications. See the README for limitations and commands. Hosted CI and remote pushes remain pending. Database checks used local PostgreSQL processes. Compose startup was not tested.

