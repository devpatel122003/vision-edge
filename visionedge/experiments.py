"""Run directories with full provenance.

Each experiment writes to its own directory:

    runs/<UTC timestamp>-<name>/
        meta.json      revision, dirty state, command, seed, hardware, dependencies, data version
        results.jsonl  one compact record per measurement
        checks.json    validation checks run on the results
        manifest*.json dataset manifests (IDs, splits, hashes; never images)

Optional MLflow export logs the same records if ``mlflow`` is installed.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

DEPENDENCIES = (
    "numpy",
    "opencv-python-headless",
    "scikit-learn",
    "pillow",
    "torch",
    "torchvision",
    "onnx",
    "onnxruntime",
    "anomalib",
    "streamlit",
    "fastapi",
)


def peak_rss_kib() -> int:
    """This process's peak resident memory in KiB.

    Reads VmHWM, which belongs to the current address space and so starts
    fresh after exec. ``getrusage(...).ru_maxrss`` is not used because Linux
    carries it across fork and exec, so a child would report its parent's peak.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # non-Linux fallback


def git_state(cwd: Path | None = None) -> dict:
    cwd = cwd or Path(__file__).resolve().parent.parent

    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    rev = run("rev-parse", "HEAD") or None
    dirty = bool(run("status", "--porcelain", "--untracked-files=no")) if rev else None
    return {"revision": rev, "dirty": dirty}


def hardware() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                mem = int(line.split()[1]) // 1024
    except OSError:
        pass
    quota = None
    try:
        q = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if q[0] != "max":
            quota = int(q[0]) / int(q[1])
    except (OSError, ValueError, IndexError):
        pass
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "cpu_quota": quota,
        "mem_mib": mem,
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "threads": int(os.environ.get("VISIONEDGE_THREADS", "2")),
    }


def dependencies() -> dict:
    out = {}
    for d in DEPENDENCIES:
        try:
            out[d] = metadata.version(d)
        except metadata.PackageNotFoundError:
            out[d] = None
    return out


def command_line(argv: list[str] | None = None) -> str:
    """The command as typed, with absolute paths reduced to their file names (no local paths in evidence)."""
    argv = list(sys.argv if argv is None else argv)
    head = "python -m visionedge" if argv and argv[0].endswith("__main__.py") else f"python {Path(argv[0]).name}"
    rest = [Path(a).name if os.path.isabs(a) else a for a in argv[1:]]
    return " ".join([head, *rest])


class Run:
    def __init__(self, name: str, root: Path = Path("runs"), seed: int | None = None, extra: dict | None = None):
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        self.dir = Path(root) / f"{stamp}-{name}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {
            "name": name,
            "started_utc": stamp,
            "command": command_line(),
            "seed": seed,
            **git_state(),
            "hardware": hardware(),
            "dependencies": dependencies(),
            **(extra or {}),
        }
        self.write_meta()

    def write_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1))

    def log(self, record: dict):
        clean = {k: v for k, v in record.items() if not k.startswith("_")}
        with (self.dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(clean) + "\n")

    def checks(self, checks: dict):
        (self.dir / "checks.json").write_text(json.dumps(checks, indent=1))

    def export_mlflow(self):
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("MLflow export needs `pip install mlflow`; results stay in " + str(self.dir)) from exc
        rows = [json.loads(line) for line in (self.dir / "results.jsonl").read_text().splitlines()]
        with mlflow.start_run(run_name=self.dir.name):
            mlflow.log_params({k: v for k, v in self.meta.items() if isinstance(v, (str, int, float, bool))})
            for i, row in enumerate(rows):
                for k, v in row.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        mlflow.log_metric(k, v, step=i)
            mlflow.log_artifacts(str(self.dir))
