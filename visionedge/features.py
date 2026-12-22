"""Frozen ResNet-18 feature extraction with weight provenance checks.

Only torchvision's ImageNet ResNet-18 file ``resnet18-f37072fd.pth`` is
accepted as a pretrained backbone; its full SHA-256 is checked. A random
initialisation is available for smoke tests only and is recorded as such in
every bundle so it cannot be mistaken for a real model.

Torch is imported lazily so the pixel baseline runs without it.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

RESNET18_FILE = "resnet18-f37072fd.pth"
RESNET18_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

MISSING_WEIGHTS = (
    "Pretrained backbone not found at {path!r}.\n"
    "Download torchvision's ImageNet ResNet-18 weights once (about 45 MB):\n"
    f"  curl -L -o {RESNET18_FILE} {RESNET18_URL}\n"
    "then pass --weights /path/to/" + RESNET18_FILE + " (or set VISIONEDGE_WEIGHTS).\n"
    "Weights are never committed to this repository."
)


class WeightsError(ValueError):
    pass


def require_torch():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise RuntimeError(
            "This detector needs PyTorch. Install the optional extras:\n"
            "  python -m pip install -r requirements-deep.txt "
            "--extra-index-url https://download.pytorch.org/whl/cpu"
        ) from exc


@lru_cache(maxsize=8)
def _sha256(path: str, mtime: float, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_weights(path: str | None) -> str | None:
    return path or os.environ.get("VISIONEDGE_WEIGHTS") or None


def check_weights(path: str | None) -> str:
    """Return the verified path or raise WeightsError with download instructions."""
    path = resolve_weights(path)
    if not path or not Path(path).is_file():
        raise WeightsError(MISSING_WEIGHTS.format(path=path))
    st = Path(path).stat()
    digest = _sha256(str(Path(path).resolve()), st.st_mtime, st.st_size)
    if digest != RESNET18_SHA256:
        raise WeightsError(
            f"{path} has SHA-256 {digest[:12]}..., expected {RESNET18_SHA256[:12]}... "
            f"({RESNET18_FILE} from torchvision)"
        )
    return path


def threads() -> int:
    return int(os.environ.get("VISIONEDGE_THREADS", "2"))


def load_resnet18(weights: str | None, random_init_seed: int | None = None):
    """Return (resnet18 module in eval mode, provenance dict).

    The weight file is checked before torch is imported so a missing file
    gives download instructions even on a core-only install.
    """
    path = None if random_init_seed is not None else check_weights(weights)
    require_torch()
    import torch
    import torchvision

    torch.set_num_threads(threads())
    if random_init_seed is not None:
        torch.manual_seed(random_init_seed)
        net = torchvision.models.resnet18()
        prov = {"weights": f"random-init seed {random_init_seed}", "sha256": None, "smoke_test_only": True}
    else:
        net = torchvision.models.resnet18()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        prov = {"weights": RESNET18_FILE, "sha256": RESNET18_SHA256, "smoke_test_only": False}
    return net.eval().requires_grad_(False), prov


def make_feature_net(resnet, layers: tuple[str, ...], pool: int, upsample: str = "bilinear"):
    """Build a module mapping normalised NCHW images to one aligned NCHW feature map.

    Each requested layer is average-pooled with a ``pool`` x ``pool`` window
    (stride 1, so neighbouring context is aggregated without shrinking), then
    resized to the spatial size of the first layer and concatenated.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    order = ["layer1", "layer2", "layer3", "layer4"]
    last = max(order.index(l) for l in layers)

    class FeatureNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
            self.blocks = nn.ModuleList([getattr(resnet, n) for n in order[: last + 1]])
            self.pool = nn.AvgPool2d(pool, 1, pool // 2) if pool > 1 else nn.Identity()

        def forward(self, x):
            x = self.stem(x)
            feats = []
            for name, block in zip(order, self.blocks):
                x = block(x)
                if name in layers:
                    feats.append(self.pool(x))
            size = feats[0].shape[-2:]
            out = [feats[0]]
            for f in feats[1:]:
                if upsample == "nearest":
                    out.append(F.interpolate(f, size=size, mode="nearest"))
                else:
                    out.append(F.interpolate(f, size=size, mode="bilinear", align_corners=False))
            return torch.cat(out, 1)

    return FeatureNet().eval().requires_grad_(False)


def normalise(x_nhwc: np.ndarray) -> np.ndarray:
    """[0,1] NHWC float32 -> ImageNet-normalised NCHW float32."""
    return np.ascontiguousarray(((x_nhwc - MEAN) / STD).transpose(0, 3, 1, 2), dtype=np.float32)


class Embedder:
    """Runs a feature net through torch or ONNX Runtime with identical preprocessing."""

    def __init__(self, net, backend: str = "torch"):
        self.net = net
        self.backend = backend

    def __call__(self, x_nhwc: np.ndarray) -> np.ndarray:
        x = normalise(x_nhwc)
        if self.backend == "onnx":
            y = self.net.run(None, {"images": x})[0]
        else:
            import torch

            with torch.inference_mode():
                y = self.net(torch.from_numpy(x)).numpy()
        return y.transpose(0, 2, 3, 1)


def export_onnx(net, path: Path, size: int, opset: int = 17) -> dict:
    """Export a feature net to ONNX and return a record of what was exported."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        torch.zeros(1, 3, size, size),
        str(path),
        input_names=["images"],
        output_names=["features"],
        dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    return {
        "path": str(path),
        "opset": opset,
        "input": [None, 3, size, size],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def onnx_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads()
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
