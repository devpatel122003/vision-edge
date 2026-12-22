import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import precision_score, recall_score, roc_auc_score

S = 128


def fixtures(root):
    rng = np.random.default_rng(42)
    for split, n in [("train/good", 30), ("test/good", 10), ("test/scratch", 10)]:
        (root / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im = np.full((S, S, 3), 45, np.uint8)
            cv2.circle(im, (64, 64), 48, (145, 162, 180), -1)
            im = np.clip(im.astype(float) + rng.normal(0, 5, im.shape), 0, 255).astype(
                "uint8"
            )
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


def splits(root):
    files = sorted((root / "train/good").glob("*.png"))
    test = sorted((root / "test").glob("*/*.png"))
    n = max(1, len(files) // 5)
    if (
        len(files) < 3
        or not test
        or len({x.resolve() for x in files + test}) != len(files + test)
    ):
        raise ValueError("invalid splits")
    return files[n:], files[:n], test


def read(path):
    if path.stat().st_size > 12_000_000:
        raise ValueError("oversized")
    with Image.open(path) as im:
        if im.width * im.height > 16000000 or im.format not in ("PNG", "JPEG"):
            raise ValueError("shape or format")
    x = cv2.imread(str(path))
    if x is None:
        raise ValueError("decode")
    return cv2.cvtColor(cv2.resize(x, (S, S)), cv2.COLOR_BGR2RGB) / np.float32(255)


def backbone(path):
    import torch
    import torchvision

    torch.set_num_threads(2)
    if not path or not Path(path).is_file():
        raise ValueError("Pass --weights resnet18-f37072fd.pth from torchvision")
    if not hashlib.sha256(Path(path).read_bytes()).hexdigest().startswith("f37072fd"):
        raise ValueError("unexpected backbone")
    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return (
        torch.nn.Sequential(*list(net.children())[:6], torch.nn.AvgPool2d(3, 1, 1))
        .eval()
        .requires_grad_(False)
    )


def embed(x, net):
    if net is None:
        return x
    x = (
        (x - np.array([0.485, 0.456, 0.406], np.float32))
        / np.array([0.229, 0.224, 0.225], np.float32)
    ).transpose(0, 3, 1, 2)
    if hasattr(net, "run"):
        y = net.run(None, {"images": x})[0]
    else:
        import torch

        y = net(torch.from_numpy(x)).numpy()
    return y.transpose(0, 2, 3, 1)


def infer(paths, b, net):
    start = time.perf_counter()
    x = np.stack([read(p) for p in paths])
    a = time.perf_counter()
    y = embed(x, net)
    c = time.perf_counter()
    if str(b["method"]) == "pixel":
        maps = np.mean(abs(y - b["bank"]), axis=3)
    else:
        import torch

        z = torch.from_numpy(y.reshape(-1, y.shape[-1]))
        dist = torch.cat(
            [
                torch.cdist(q, torch.from_numpy(b["bank"])).min(1).values
                for q in z.split(256)
            ]
        )
        maps = np.stack(
            [cv2.resize(m, (S, S)) for m in dist.numpy().reshape(y.shape[:3])]
        )
    maps = np.stack([cv2.GaussianBlur(m, (7, 7), 2) for m in maps])
    return maps.max((1, 2)), maps, 1000 * np.diff([start, a, c, time.perf_counter()])


def batches(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def fit(train, val, net, budget=512, batch=8):
    rng = np.random.default_rng(42)
    bank = None
    keys = np.array([])
    count = 0
    for group in batches(train, batch):
        x = embed(np.stack([read(p) for p in group]), net)
        if net is None:
            bank = x.sum(0) + (0 if bank is None else bank)
            count += len(x)
        else:
            flat = x.reshape(-1, x.shape[-1])
            k = np.r_[keys, rng.random(len(flat))]
            take = k.argsort()[:budget]
            keys = k[take]
            bank = (flat if bank is None else np.vstack([bank, flat]))[take]
    b = {
        "method": "pixel" if net is None else "patchcore",
        "bank": bank / count if count else bank,
        "revision": "pixel-1" if count else "resnet18-f37072fd.layer2.avg3-v1",
        "size": S,
        "preprocess": "RGB /255; ImageNet normalization for patchcore",
        "format": 1,
    }
    b["threshold"] = np.percentile(
        np.concatenate([infer(g, b, net)[0] for g in batches(val, batch)]), 95
    )
    return b


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else None


def evaluate(test, b, net, batch):
    infer(test[:batch], b, net)
    rows = [infer(g, b, net) for g in batches(test, batch)]
    scores, maps, times = map(
        np.concatenate, zip(*[(s, m, t[None]) for s, m, t in rows])
    )
    y = [p.parent.name != "good" for p in test]
    pred = scores > b["threshold"]
    masks = []
    for p, defect in zip(test, y):
        mask = p.parents[2] / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
        if defect and not mask.exists():
            break
        masks.append(
            cv2.resize(cv2.imread(str(mask), 0), (S, S), interpolation=0) > 0
            if defect
            else np.zeros((S, S), bool)
        )
    return {
        "method": str(b["method"]),
        "threshold": float(b["threshold"]),
        "batch": batch,
        "image_auc": auc(y, scores),
        "pixel_auc": auc(np.ravel(masks), maps.ravel())
        if len(masks) == len(y)
        else None,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "false_positives": [p.name for p, a, d in zip(test, pred, y) if a and not d],
        "stage_ms": np.percentile(times, [50, 95], axis=0).tolist(),
        "batch_ms": np.percentile(times.sum(1), [50, 95]).tolist(),
        "images_sec": len(test) * 1000 / times.sum(),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "bank_bytes": b["bank"].nbytes,
    }


def parity(net, b, test):
    import onnxruntime as ort
    import torch

    torch.onnx.export(
        net,
        torch.zeros(1, 3, S, S),
        "features.onnx",
        input_names=["images"],
        dynamic_axes={"images": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession("features.onnx", providers=["CPUExecutionProvider"])
    x = np.stack([read(p) for p in test])
    diff = abs(embed(x, net) - embed(x, session)).max()
    same = np.array_equal(
        infer(test, b, net)[0] > b["threshold"],
        infer(test, b, session)[0] > b["threshold"],
    )
    return {"max_error": float(diff), "agreement": same}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--export", action="store_true")
    a = parser.parse_args()
    root = a.category or Path("synthetic")
    if not a.category:
        fixtures(root)
    train, val, test = splits(root)
    Path("manifest.json").write_text(
        json.dumps([[str(p.relative_to(root)) for p in g] for g in (train, val, test)])
    )
    for method in ["pixel", "patchcore"] if a.weights else ["pixel"]:
        net = backbone(a.weights) if method == "patchcore" else None
        b = fit(train, val, net, a.budget, a.batch)
        np.savez(method + ".npz", **b)
        for n in (1, 8):
            print(
                json.dumps(dict(dataset=root.name, **evaluate(test, b, net, n))),
                flush=True,
            )
        if net and a.export:
            print(json.dumps(parity(net, b, test)))
