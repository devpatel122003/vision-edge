"""Latency, throughput and memory benchmark.

Method
- Input is held constant: the same encoded test files, read into memory once.
- Each (detector, resolution, bank size, batch size) configuration runs in a
  fresh subprocess per repeat, so peak RSS belongs to that configuration only.
- Setup (loading the bundle and backbone) is timed separately from execution.
- One warmup batch, then every batch of the test set is timed by stage:
  decode, transform, embed, search, post (map resize and smoothing) and
  render (colour map and overlay, as the viewer does).
- The order of configurations alternates between repeats (forward, then
  reversed) to spread drift and thermal effects across strategies.
- p50 and p95 are reported per configuration from all timed batches pooled
  across repeats; p99 only when there are at least 100 samples.
- Backbone detectors at the default bank also run with the backbone exported
  to ONNX and executed by ONNX Runtime (CPU provider, same thread count), so
  the two backends are timed on the same bundle, images and machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import data, features, metrics, pipeline, synthetic
from .experiments import Run, peak_rss_kib
from .inference import Engine, batches
from .render import overlay
from .studies import available

STAGES = ("decode", "transform", "embed", "search", "post", "render")


def _has_onnxruntime() -> bool:
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def render(x: np.ndarray, maps: np.ndarray, vmax: float) -> list[np.ndarray]:
    """The viewer's per-image rendering work: colour map plus overlay."""
    return [overlay(img, m, vmax) for img, m in zip(x, maps)]


def child(
    bundle_path: str, data_root: str, batch: int, weights: str | None, backend: str = "torch", onnx_path=None
) -> dict:
    """Runs inside the subprocess: one configuration, one repeat."""
    t0 = time.perf_counter()
    eng = Engine(Path(bundle_path), weights=weights, backend=backend, onnx_path=onnx_path)
    setup_ms = 1000 * (time.perf_counter() - t0)
    ds = data.load_folder(Path(data_root), split_policy="hash", n_val=20)
    test = ds.split("test")
    blobs = [s.abspath(ds.root).read_bytes() for s in test]
    labels = [s.label for s in test]
    vmax = max(eng.threshold * 2, 1e-6)
    r = eng.run_bytes(blobs[:batch])  # warmup
    render(r.inputs, r.maps, vmax)
    times, scores = [], []
    for group in batches(blobs, batch):
        r = eng.run_bytes(group)
        s = time.perf_counter()
        render(r.inputs, r.maps, vmax)
        r.timings["render"] = 1000 * (time.perf_counter() - s)
        times.append({k: r.timings.get(k, 0.0) for k in STAGES})
        scores.append(r.scores)
    scores = np.concatenate(scores)
    return {
        "setup_ms": setup_ms,
        "batch_times": times,
        "n_images": len(blobs),
        "image_auroc": metrics.auroc(labels, scores),
        "peak_rss_kib": peak_rss_kib(),
        "state_bytes": eng.detector.bank_bytes(),
    }


def summarise(rows: list[dict]) -> dict:
    """Pool batch timings across repeats for one configuration."""
    bt = [t for r in rows for t in r["batch_times"]]
    tot = np.array([sum(t.values()) for t in bt])
    n = len(tot)
    per_repeat_ips = [r["n_images"] * 1000 / sum(sum(t.values()) for t in r["batch_times"]) for r in rows]
    out = {
        "repeats": len(rows),
        "samples": n,
        "unit": "ms per batch",
        "p50_ms": float(np.percentile(tot, 50)),
        "p95_ms": float(np.percentile(tot, 95)) if n >= 20 else None,
        "p99_ms": float(np.percentile(tot, 99)) if n >= 100 else None,
        "stage_p50_ms": {k: float(np.percentile([t[k] for t in bt], 50)) for k in STAGES},
        "images_per_sec_mean": float(np.mean(per_repeat_ips)),
        "images_per_sec_std": float(np.std(per_repeat_ips, ddof=1)) if len(rows) > 1 else None,
        "setup_ms_p50": float(np.median([r["setup_ms"] for r in rows])),
        "peak_rss_mib_max": max(r["peak_rss_kib"] for r in rows) / 1024,
        "state_bytes": rows[0]["state_bytes"],
        "image_auroc": rows[0]["image_auroc"],
    }
    return out


PROFILES = {
    # name: (detectors, resolutions, patchcore banks, batch sizes, repeats, n test per class)
    "smoke": (("pixel", "patch-v1"), (128,), (256,), (1, 8), 2, 8),
    "full": (
        ("pixel", "pixel-aligned", "patch-v1", "patchcore", "padim", "autoencoder"),
        (128, 224),
        (256, 1024, 4096),
        (1, 8),
        5,
        40,
    ),
}


def run(args) -> Path:
    dets, sizes, banks, bsizes, repeats, n_test = PROFILES[args.profile]
    if args.repeats:
        repeats = args.repeats
    rn = Run(
        f"bench-{args.profile}",
        Path(args.root),
        seed=args.seed,
        extra={
            "study": "bench",
            "profile": args.profile,
            "repeats": repeats,
            "warmup_batches": 1,
            "order": "alternating forward/reverse per repeat",
            "timer": "time.perf_counter",
        },
    )
    root = synthetic.generate_v2(
        rn.dir / "_data" / "synthetic-v2", seed=args.seed, n_test_good=n_test, n_test_scratch=n_test
    )
    ds = data.load_folder(root, split_policy="hash", n_val=20, seed=args.seed)
    data.validate(ds)
    ds.write_manifest(rn.dir / "manifest.json")
    configs, skipped = [], []
    for kind in dets:
        reason = available(kind, args.weights, args.random_backbone)
        if reason:
            skipped.append({"detector": kind, "reason": reason})
            rn.log({"detector": kind, "skipped": reason})
            continue
        for size in sizes:
            for bank in banks if kind in ("patchcore", "patch-v1") else (None,):
                cfg = {"budget": bank} if bank else {}
                if kind == "patch-v1":
                    cfg["seed"] = 42
                if kind == "autoencoder":
                    cfg["epochs"] = 40
                det, cal = pipeline.fit(
                    ds, kind, size=size, weights=args.weights, random_init_seed=args.random_backbone, **cfg
                )
                bp = rn.dir / "_bundles" / f"{kind}-{size}-{bank}.npz"
                pipeline.save(bp, det, cal, ds)
                base = {"detector": kind, "size": size, "bank": bank, "bundle": str(bp)}
                for b in bsizes:
                    configs.append({**base, "batch": b, "backend": "torch", "onnx": None})
                if det.needs_backbone and bank in (None, 1024) and _has_onnxruntime():
                    op = bp.with_suffix(".onnx")
                    features.export_onnx(det.torch_net, op, size)
                    for b in bsizes:
                        configs.append({**base, "batch": b, "backend": "onnx", "onnx": str(op)})
    results: dict[int, list[dict]] = {i: [] for i in range(len(configs))}
    failures = []
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    env = {
        **os.environ,
        "VISIONEDGE_THREADS": str(args.threads),
        "PYTHONPATH": os.pathsep.join(filter(None, [pkg_parent, os.environ.get("PYTHONPATH")])),
    }
    for rep in range(repeats):
        order = list(range(len(configs)))
        if rep % 2:
            order.reverse()
        for i in order:
            c = configs[i]
            cmd = [
                sys.executable,
                "-m",
                "visionedge.bench",
                c["bundle"],
                str(root),
                str(c["batch"]),
                args.weights or "",
                c["backend"],
                c["onnx"] or "",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
            if p.returncode:
                failures.append({**c, "repeat": rep, "stderr": p.stderr[-500:]})
                continue
            child_row = json.loads(p.stdout.strip().splitlines()[-1])
            results[i].append(child_row)
            with (rn.dir / "raw.jsonl").open("a") as raw:  # per-batch samples, written as they arrive
                cfg = {k: v for k, v in c.items() if k not in ("bundle", "onnx")}
                raw.write(json.dumps({**cfg, "repeat": rep, **child_row}) + "\n")
        print(f"repeat {rep + 1}/{repeats} done", flush=True)
    for i, c in enumerate(configs):
        if results[i]:
            row = {k: v for k, v in c.items() if k not in ("bundle", "onnx")} | summarise(results[i])
            rn.log(row)
    rn.meta["threads"] = args.threads
    rn.write_meta()
    rn.checks(
        {
            "configs": len(configs),
            "failures": failures,
            "skipped": skipped,
            "all_configs_have_all_repeats": all(len(v) == repeats for v in results.values()),
        }
    )
    return rn.dir


if __name__ == "__main__":
    bundle_path, data_root, batch, weights, backend, onnx_path = sys.argv[1:7]
    print(json.dumps(child(bundle_path, data_root, int(batch), weights or None, backend, onnx_path or None)))
