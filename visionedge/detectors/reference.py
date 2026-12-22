"""Pinned reference PatchCore from anomalib (optional dependency).

Uses ``anomalib==2.9.1``'s ``PatchcoreModel`` torch module directly, with its
own feature pooling, k-center-greedy coreset, nearest-neighbour re-weighted
image score and Gaussian-smoothed anomaly map. To compare like with like, its
timm ResNet-18 is initialised from the same torchvision weight file the other
detectors use (the parameter names match), instead of downloading timm weights.

Install with ``python -m pip install -r requirements-reference.txt``.
"""

from __future__ import annotations

import numpy as np

from .. import features
from .base import Detector, timed

PINNED = "2.9.1"


class ReferencePatchCore(Detector):
    kind = "patchcore-ref"
    needs_backbone = True
    needs_torch = True

    def __init__(self, size=128, seed=0, budget=1024, num_neighbors=9, **cfg):
        super().__init__(size=size, seed=seed, budget=int(budget), num_neighbors=int(num_neighbors), **cfg)
        self.budget, self.num_neighbors = int(budget), int(num_neighbors)

    def attach(self, resnet, provenance, backend="torch", onnx_path=None):
        if backend != "torch":
            raise ValueError("patchcore-ref runs through anomalib's torch module only")
        try:
            import anomalib
            from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        except ImportError as exc:
            raise RuntimeError(
                "patchcore-ref needs anomalib: python -m pip install -r requirements-reference.txt"
            ) from exc
        if anomalib.__version__ != PINNED:
            raise RuntimeError(f"patchcore-ref is pinned to anomalib {PINNED}, found {anomalib.__version__}")
        import torch

        torch.manual_seed(self.seed)
        self.model = PatchcoreModel(
            layers=["layer2", "layer3"], backbone="resnet18", pre_trained=False, num_neighbors=self.num_neighbors
        )
        fx = self.model.feature_extractor.feature_extractor
        sd = {k: v for k, v in resnet.state_dict().items() if not k.startswith("fc.")}
        missing, unexpected = fx.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"weights did not map onto anomalib's backbone: missing {missing[:3]}")
        self.model.eval()
        self.backbone_provenance = provenance
        self.embedder = True  # marks the backbone as attached
        return self

    def fit(self, batches):
        import torch

        self.model.train()
        n = 0
        with torch.no_grad():
            for x in batches:
                self.model(torch.from_numpy(features.normalise(x)))
                n += 1
        if not n:
            raise ValueError("no normal training images")
        total = sum(len(e) for e in self.model.embedding_store)
        self.n_patches = total
        # anomalib's SparseRandomProjection samples through sklearn with random_state=None,
        # i.e. NumPy's global RNG, and KCenterGreedy starts from torch.randint: seed both.
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.model.subsample_embedding(sampling_ratio=min(1.0, self.budget / total))
        self.model.eval()
        return self

    def predict(self, x):
        import torch

        t = {"embed": 0.0, "search": 0.0, "post": 0.0}
        with timed(t, "embed"), torch.no_grad():  # anomalib fuses embedding, search and map
            out = self.model(torch.from_numpy(features.normalise(np.asarray(x, np.float32))))
        maps = out.anomaly_map.squeeze(1).numpy()
        return out.pred_score.reshape(-1).numpy(), maps, t

    def describe(self):
        return {
            "implementation": f"anomalib {PINNED} PatchcoreModel",
            "layers": ["layer2", "layer3"],
            "coreset": "anomalib KCenterGreedy",
            "budget": self.budget,
            "num_neighbors": self.num_neighbors,
            "train_patches": getattr(self, "n_patches", None),
            "image_score": "paper re-weighted nearest neighbour",
            "map": "anomalib blur sigma 4",
        }

    def state(self):
        return {"memory_bank": self.model.memory_bank.numpy()}

    def load_state(self, arrays):
        import torch

        self.model.memory_bank = torch.from_numpy(np.asarray(arrays["memory_bank"], np.float32))
        return self
