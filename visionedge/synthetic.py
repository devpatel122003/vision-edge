"""Seeded synthetic data.

``generate_v1`` is the original generator, kept byte-for-byte so the first
published result (24 train, 6 calibration, 20 test) can be reproduced.

``generate_v2`` is harder: the part moves, rotates and sits on a varying
background under varying light, and scratches vary in contrast, width and
length. ``generate_shift`` varies exactly one of those nuisance factors while
holding the others at their training distribution.

Every image written by v2 has its full parameter record in
``synthetic_params.json`` so any sample can be regenerated or explained.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

V1_SIZE = 128


def generate_v1(root: Path, seed: int = 42) -> Path:
    """Original fixture generator (unchanged logic).

    One test/good image (index 0) is brightened by 12 grey levels to provoke
    a lighting false alarm.
    """
    root = Path(root)
    S = V1_SIZE
    rng = np.random.default_rng(seed)
    for split, n in [("train/good", 30), ("test/good", 10), ("test/scratch", 10)]:
        (root / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im = np.full((S, S, 3), 45, np.uint8)
            cv2.circle(im, (64, 64), 48, (145, 162, 180), -1)
            im = np.clip(im.astype(float) + rng.normal(0, 5, im.shape), 0, 255).astype("uint8")
            if split.endswith("scratch"):
                mask = np.zeros((S, S), np.uint8)
                cv2.line(mask, (30, 30 + i * 3), (86, 76), 255, 4)
                im[mask > 0] = 245
                folder = root / "ground_truth/scratch"
                folder.mkdir(exist_ok=True, parents=True)
                cv2.imwrite(str(folder / f"{i}_mask.png"), mask)
            if split == "test/good" and i == 0:
                im += 12
            cv2.imwrite(str(root / split / f"{i}.png"), im)
    (root / "synthetic_params.json").write_text(json.dumps({"generator": "synthetic-v1", "seed": seed}, indent=1))
    return root


@dataclass(frozen=True)
class Nuisance:
    """Distribution of nuisance factors. Each field is (low, high) for a uniform draw."""

    gain: tuple[float, float] = (0.95, 1.05)
    gradient: tuple[float, float] = (-6.0, 6.0)  # grey levels across the image width
    shift: tuple[float, float] = (0.0, 2.0)  # translation magnitude in pixels
    angle: tuple[float, float] = (-5.0, 5.0)  # degrees
    background: tuple[float, float] = (40.0, 50.0)
    noise: float = 4.0


@dataclass(frozen=True)
class Severity:
    contrast: tuple[float, float] = (30.0, 90.0)  # grey levels brighter than the surface
    width: tuple[int, int] = (1, 3)
    length: tuple[float, float] = (18.0, 45.0)


TRAIN_NUISANCE = Nuisance()
DEFAULT_SEVERITY = Severity()


def _u(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    lo, hi = lo_hi
    return float(lo if lo == hi else rng.uniform(lo, hi))


def draw_params(rng, nuisance: Nuisance, severity: Severity | None, size: int) -> dict:
    theta = rng.uniform(0, 2 * math.pi)
    mag = _u(rng, nuisance.shift)
    p = {
        "gain": _u(rng, nuisance.gain),
        "gradient": _u(rng, nuisance.gradient),
        "dx": mag * math.cos(theta),
        "dy": mag * math.sin(theta),
        "angle": _u(rng, nuisance.angle),
        "background": _u(rng, nuisance.background),
        "noise": nuisance.noise,
        "noise_seed": int(rng.integers(0, 2**31 - 1)),
        "scratch": None,
    }
    if severity is not None:
        r = rng.uniform(0, 0.55) * size / 2  # stays inside the part
        phi = rng.uniform(0, 2 * math.pi)
        p["scratch"] = {
            "cx": r * math.cos(phi),
            "cy": r * math.sin(phi),
            "angle": float(rng.uniform(0, 180)),
            "length": _u(rng, severity.length),
            "width": int(rng.integers(severity.width[0], severity.width[1] + 1)),
            "contrast": _u(rng, severity.contrast),
        }
    return p


def render(p: dict, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Render one image (uint8 RGB) and its scratch mask (uint8 0/255) from parameters."""
    c = size / 2
    radius = int(size * 0.375)
    # Part layer drawn upright at the centre: disc, darker ring and an orientation label.
    part = np.zeros((size, size, 3), np.float32)
    alpha = np.zeros((size, size), np.float32)
    ci = (int(c), int(c))
    cv2.circle(part, ci, radius, (150, 165, 180), -1, cv2.LINE_AA)
    cv2.circle(alpha, ci, radius, 1.0, -1, cv2.LINE_AA)
    cv2.circle(part, ci, int(radius * 0.72), (120, 132, 146), 3, cv2.LINE_AA)
    w, h = int(radius * 0.5), int(radius * 0.18)
    cv2.rectangle(part, (ci[0] - w, ci[1] - h), (ci[0] + w, ci[1] + h), (95, 105, 120), -1)
    cv2.circle(part, (ci[0] + int(radius * 0.55), ci[1]), max(2, radius // 10), (200, 205, 210), -1)

    m = cv2.getRotationMatrix2D((c, c), p["angle"], 1.0)
    m[:, 2] += (p["dx"], p["dy"])
    part = cv2.warpAffine(part, m, (size, size), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(alpha, m, (size, size), flags=cv2.INTER_LINEAR)[..., None]

    img = np.full((size, size, 3), p["background"], np.float32)
    img = img * (1 - alpha) + part * alpha

    mask = np.zeros((size, size), np.uint8)
    s = p.get("scratch")
    if s:
        x0, y0 = c + p["dx"] + s["cx"], c + p["dy"] + s["cy"]
        a = math.radians(s["angle"])
        hx, hy = math.cos(a) * s["length"] / 2, math.sin(a) * s["length"] / 2
        pt1 = (int(round(x0 - hx)), int(round(y0 - hy)))
        pt2 = (int(round(x0 + hx)), int(round(y0 + hy)))
        cv2.line(mask, pt1, pt2, 255, s["width"])
        mask[alpha[..., 0] < 0.5] = 0  # scratches only exist on the part
        img[mask > 0] += s["contrast"]

    xs = np.linspace(-0.5, 0.5, size, dtype=np.float32)[None, :, None]
    img = img * p["gain"] + p["gradient"] * xs
    noise_rng = np.random.default_rng(p["noise_seed"])
    img = img + noise_rng.normal(0, p["noise"], img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), mask


def _write(root: Path, rel: str, img: np.ndarray, mask: np.ndarray | None) -> None:
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if mask is not None:
        parts = Path(rel).parts  # test/<defect>/<stem>.png
        mpath = root / "ground_truth" / parts[1] / (Path(rel).stem + "_mask.png")
        mpath.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mpath), mask)


def generate_v2(
    root: Path,
    seed: int = 7,
    n_train: int = 80,
    n_test_good: int = 40,
    n_test_scratch: int = 40,
    size: int = 128,
    nuisance: Nuisance = TRAIN_NUISANCE,
    severity: Severity = DEFAULT_SEVERITY,
) -> Path:
    """Write an MVTec-style folder: train/good, test/good, test/scratch, ground_truth/scratch."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    record = {
        "generator": "synthetic-v2",
        "seed": seed,
        "size": size,
        "nuisance": asdict(nuisance),
        "severity": asdict(severity),
        "images": {},
    }
    plan = [("train/good", n_train, None), ("test/good", n_test_good, None), ("test/scratch", n_test_scratch, severity)]
    for split, n, sev in plan:
        for i in range(n):
            p = draw_params(rng, nuisance, sev, size)
            img, mask = render(p, size)
            rel = f"{split}/{i:03d}.png"
            _write(root, rel, img, mask if sev else None)
            record["images"][rel] = p
    (root / "synthetic_params.json").write_text(json.dumps(record, indent=1))
    return root


# One factor at a time. Each level replaces one field of the training distribution.
SHIFT_LEVELS: dict[str, list[tuple[str, dict]]] = {
    "lighting": [(f"gain={g}", {"gain": (g, g)}) for g in (0.8, 0.9, 1.0, 1.1, 1.2)],
    "position": [(f"shift={s}px", {"shift": (s, s)}) for s in (0, 4, 8, 12, 16)],
    "rotation": [(f"angle={a}", {"angle": (a, a)}) for a in (0, 15, 45, 90, 180)],
    "background": [(f"bg={b}", {"background": (b, b)}) for b in (45, 30, 70, 100, 130)],
    "severity": [(f"contrast={c}", {"contrast": (c, c)}) for c in (8, 15, 30, 60, 120)],
}


def generate_shift(
    root: Path, factor: str, seed: int = 11, n_good: int = 20, n_scratch: int = 20, size: int = 128
) -> list[tuple[str, Path]]:
    """Write one test folder per level of ``factor``. Returns (level name, folder)."""
    if factor not in SHIFT_LEVELS:
        raise ValueError(f"unknown factor {factor}; choose from {sorted(SHIFT_LEVELS)}")
    out = []
    for level, (name, change) in enumerate(SHIFT_LEVELS[factor]):
        rng = np.random.default_rng([seed, level])
        if factor == "severity":
            nuis, sev = TRAIN_NUISANCE, replace(DEFAULT_SEVERITY, **change)
        else:
            nuis, sev = replace(TRAIN_NUISANCE, **change), DEFAULT_SEVERITY
        folder = Path(root) / factor / f"{level}"
        record = {
            "generator": "synthetic-v2-shift",
            "factor": factor,
            "level": name,
            "seed": [seed, level],
            "images": {},
        }
        for split, n, s in (("test/good", n_good, None), ("test/scratch", n_scratch, sev)):
            for i in range(n):
                p = draw_params(rng, nuis, s, size)
                img, mask = render(p, size)
                rel = f"{split}/{i:03d}.png"
                _write(folder, rel, img, mask if s else None)
                record["images"][rel] = p
        (folder / "synthetic_params.json").write_text(json.dumps(record, indent=1))
        out.append((name, folder))
    return out
