"""EfficientAD-S (student-teacher plus autoencoder), run on CPU with a short budget.

Uses ``anomalib==2.9.1``'s ``EfficientAdModel`` torch module (model size S) and
the published pretrained teacher, with our own training loop so it fits the
detector contract. The loop follows anomalib's Lightning module: Adam
(lr 1e-4, weight decay 1e-5) on student and autoencoder, the learning rate cut
by 10x at 95% of the steps, batch size 1, and one ImageNette image per step
for the penalty term. Teacher channel statistics come from the training
images; the map-normalisation quantiles (90% and 99.5%) come from a held-out
slice of the training images, because the calibration images are reserved
for the threshold.

The autoencoder needs at least 256 px, so images are loaded at the same size
as for every other detector and upsampled (bilinear) to ``model_px`` (256)
inside the model; maps are resized back for scoring. The other difference
from the paper is the budget: the paper trains for 70,000
steps on a GPU. Here the default is a few thousand steps on a CPU, recorded
in the bundle as ``steps``. Results are for this shortened training only.

Two local files are needed only to fit, never to load a bundle:

- ``VISIONEDGE_EFFICIENTAD_TEACHER``: ``pretrained_teacher_small.pth`` from
  anomalib's ``efficientad_pretrained_weights.zip`` release asset
- ``VISIONEDGE_IMAGENETTE``: an ImageFolder-style directory such as
  ``imagenette2/train`` from fast.ai's ``imagenette2.tgz``

Neither file is committed. Install anomalib with
``python -m pip install -r requirements-reference.txt``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .. import features
from .base import Detector, timed

PINNED = "2.9.1"
TEACHER_ENV = "VISIONEDGE_EFFICIENTAD_TEACHER"
IMAGENETTE_ENV = "VISIONEDGE_IMAGENETTE"
IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")


def missing_inputs() -> str | None:
    """Return why EfficientAD cannot be fitted here, or None."""
    try:
        import anomalib
    except ImportError:
        return "anomalib not installed (requirements-reference.txt)"
    if anomalib.__version__ != PINNED:
        return f"efficientad is pinned to anomalib {PINNED}, found {anomalib.__version__}"
    teacher = os.environ.get(TEACHER_ENV)
    if not teacher or not Path(teacher).is_file():
        return f"teacher weights not supplied (set {TEACHER_ENV})"
    imagenette = os.environ.get(IMAGENETTE_ENV)
    if not imagenette or not Path(imagenette).is_dir():
        return f"ImageNette images not supplied (set {IMAGENETTE_ENV})"
    return None


def _imagenette_pool(root: Path, n: int, size: int, seed: int) -> np.ndarray:
    """n images resized to 2*size and centre-cropped to size, as uint8 (n,3,size,size).

    Matches anomalib's ImageNette transform except for RandomGrayscale, which is
    applied per step in ``fit`` so the pool can be reused.
    """
    import cv2

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise RuntimeError(f"no images found under {root}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
    out = np.empty((len(pick), 3, size, size), np.uint8)
    lo = size // 2
    for i, j in enumerate(pick):
        img = cv2.imread(str(files[j]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"could not read {files[j]}")
        img = cv2.resize(img, (2 * size, 2 * size), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img[lo : lo + size, lo : lo + size], cv2.COLOR_BGR2RGB)
        out[i] = img.transpose(2, 0, 1)
    return out


class EfficientAD(Detector):
    kind = "efficientad"
    needs_torch = True

    def __init__(
        self, size=128, seed=0, steps=3000, lr=1e-4, weight_decay=1e-5, holdout=0.1, pool=1000, model_px=256, **cfg
    ):
        super().__init__(
            size=size,
            seed=seed,
            steps=int(steps),
            lr=float(lr),
            weight_decay=float(weight_decay),
            holdout=float(holdout),
            pool=int(pool),
            model_px=int(model_px),
            **cfg,
        )
        self.model_px = int(model_px)
        self.steps, self.lr, self.weight_decay = int(steps), float(lr), float(weight_decay)
        self.holdout, self.pool = float(holdout), int(pool)
        self._build()

    def _build(self):
        features.require_torch()
        try:
            import anomalib
            from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize
        except ImportError as exc:
            raise RuntimeError(
                "efficientad needs anomalib: python -m pip install -r requirements-reference.txt"
            ) from exc
        if anomalib.__version__ != PINNED:
            raise RuntimeError(f"efficientad is pinned to anomalib {PINNED}, found {anomalib.__version__}")
        import torch

        torch.set_num_threads(features.threads())
        torch.manual_seed(self.seed)
        self.model = EfficientAdModel(teacher_out_channels=384, model_size=EfficientAdModelSize.S)
        self.model.eval()

    def fit(self, batches):
        import torch

        reason = missing_inputs()
        if reason:
            raise RuntimeError(f"efficientad: {reason}")
        teacher_path = Path(os.environ[TEACHER_ENV])
        self.teacher_sha256 = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
        self.model.teacher.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
        self.model.teacher.eval()

        x = np.concatenate(list(batches))
        if len(x) < 4:
            raise ValueError("efficientad needs at least 4 normal training images")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(x))
        n_hold = max(2, int(round(self.holdout * len(x))))
        hold, train = x[order[:n_hold]], x[order[n_hold:]]
        self.n_train, self.n_holdout = len(train), len(hold)

        data = torch.from_numpy(np.ascontiguousarray(train.transpose(0, 3, 1, 2)))  # resized per batch
        with torch.no_grad():
            # Running sums: holding every teacher map (384 channels at 64 x 64 per image) needs gigabytes.
            total = total_sq = None
            count = 0
            for i in range(0, len(data), 16):
                y = self.model.teacher(self._resize(data[i : i + 16])).double()
                s1, s2 = y.sum(dim=(0, 2, 3)), (y**2).sum(dim=(0, 2, 3))
                total = s1 if total is None else total + s1
                total_sq = s2 if total_sq is None else total_sq + s2
                count += y.shape[0] * y.shape[2] * y.shape[3]
            mean = total / count
            std = torch.sqrt(total_sq / count - mean**2)
            mean, std = mean.float(), std.float()
            self.model.mean_std.update({"mean": mean[None, :, None, None], "std": std[None, :, None, None]})

        pool = _imagenette_pool(Path(os.environ[IMAGENETTE_ENV]), self.pool, self.model_px, self.seed)
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)  # anomalib's colour augmentation draws from the global generator
        params = list(self.model.student.parameters()) + list(self.model.ae.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(0.95 * self.steps)), gamma=0.1)
        gray_w = torch.tensor([0.299, 0.587, 0.114])[None, :, None, None]
        self.model.train()
        self.model.teacher.eval()
        self.losses = []
        running = 0.0
        for step in range(self.steps):
            i = int(torch.randint(len(data), (1,), generator=g))
            j = int(torch.randint(len(pool), (1,), generator=g))
            img_net = torch.from_numpy(pool[j : j + 1].astype(np.float32) / 255.0)
            if float(torch.rand(1, generator=g)) < 0.3:
                img_net = (img_net * gray_w).sum(dim=1, keepdim=True).expand(-1, 3, -1, -1).contiguous()
            loss_st, loss_ae, loss_stae = self.model(batch=self._resize(data[i : i + 1]), batch_imagenet=img_net)
            loss = loss_st + loss_ae + loss_stae
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += float(loss.detach())
            if (step + 1) % 100 == 0:
                self.losses.append(running / 100)
                running = 0.0
        self.model.eval()

        with torch.no_grad():
            st, ae = [], []
            h = self._tensor(hold)
            for k in range(0, len(h), 8):
                a, b = self.model.get_maps(h[k : k + 8], normalize=False)
                st.append(a.flatten())
                ae.append(b.flatten())
            st, ae = torch.cat(st), torch.cat(ae)
            if st.numel() > 16_777_216:  # torch.quantile's limit, as in anomalib
                idx = torch.randperm(st.numel(), generator=g)[:16_777_216]
                st, ae = st[idx], ae[idx]
            self.model.quantiles.update(
                {
                    "qa_st": torch.quantile(st, 0.9),
                    "qb_st": torch.quantile(st, 0.995),
                    "qa_ae": torch.quantile(ae, 0.9),
                    "qb_ae": torch.quantile(ae, 0.995),
                }
            )
        return self

    def _tensor(self, a):
        import torch

        return self._resize(torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2))))

    def _resize(self, xt):
        import torch

        if xt.shape[-1] != self.model_px or xt.shape[-2] != self.model_px:
            xt = torch.nn.functional.interpolate(
                xt, size=(self.model_px, self.model_px), mode="bilinear", align_corners=False
            )
        return xt

    def _raw_maps(self, x, t):
        import torch

        with timed(t, "embed"):
            xt = self._tensor(x)
            with torch.inference_mode():
                out = self.model(xt)
        with timed(t, "search"):
            return out.anomaly_map[:, 0].numpy()

    def describe(self):
        return {
            "model_size": "S",
            "model_px": self.model_px,
            "steps": self.steps,
            "paper_steps": 70000,
            "shortened_training": True,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "train_images": getattr(self, "n_train", None),
            "quantile_holdout_images": getattr(self, "n_holdout", None),
            "imagenette_pool": self.pool,
            "teacher_sha256": getattr(self, "teacher_sha256", None),
            "final_train_loss_100_steps": (self.losses[-1] if getattr(self, "losses", None) else None),
            "anomalib": PINNED,
        }

    def state(self):
        return {k: v.detach().numpy().copy() for k, v in self.model.state_dict().items()}

    def load_state(self, arrays):
        import torch

        self.model.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in arrays.items()})
        self.model.eval()
        return self
