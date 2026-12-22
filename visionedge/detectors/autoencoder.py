"""Small convolutional autoencoder with a fixed training budget.

No pretrained weights: it learns to reconstruct normal images and scores the
per-pixel squared reconstruction error. The budget (epochs, batch size,
learning rate, seed) is fixed and stored in the bundle so runs are comparable.
"""

from __future__ import annotations

import numpy as np

from .base import Detector, timed


def _net(width: int):
    from torch import nn

    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(w, 2 * w, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(2 * w, 4 * w, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(4 * w, 32, 1),  # bottleneck: 32 channels at 1/8 resolution
        nn.ConvTranspose2d(32, 4 * w, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(4 * w, 2 * w, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(2 * w, w, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(w, 3, 4, 2, 1),
        nn.Sigmoid(),
    )


class AutoEncoder(Detector):
    kind = "autoencoder"
    needs_torch = True

    def __init__(self, size=128, seed=0, epochs=40, batch=16, lr=1e-3, width=16, **cfg):
        super().__init__(
            size=size, seed=seed, epochs=int(epochs), batch=int(batch), lr=float(lr), width=int(width), **cfg
        )
        self.epochs, self.batch, self.lr, self.width = int(epochs), int(batch), float(lr), int(width)
        self._build()

    def _build(self):
        from .. import features

        features.require_torch()
        import torch

        torch.set_num_threads(features.threads())
        torch.manual_seed(self.seed)
        self.net = _net(self.width)

    def fit(self, batches):
        import torch

        x = np.concatenate(list(batches))
        if not len(x):
            raise ValueError("no normal training images")
        data = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
        g = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.net.train()
        self.losses = []
        for _ in range(self.epochs):
            perm = torch.randperm(len(data), generator=g)
            total = 0.0
            for i in range(0, len(data), self.batch):
                xb = data[perm[i : i + self.batch]]
                loss = torch.nn.functional.mse_loss(self.net(xb), xb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(xb)
            self.losses.append(total / len(data))
        self.net.eval()
        return self

    def _raw_maps(self, x, t):
        import torch

        with timed(t, "embed"):
            xt = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
            with torch.inference_mode():
                rec = self.net(xt).numpy().transpose(0, 2, 3, 1)
        with timed(t, "search"):
            return ((rec - x) ** 2).mean(axis=3)

    def describe(self):
        return {
            "epochs": self.epochs,
            "batch": self.batch,
            "lr": self.lr,
            "width": self.width,
            "final_train_loss": (self.losses[-1] if getattr(self, "losses", None) else None),
        }

    def state(self):
        return {k: v.detach().numpy() for k, v in self.net.state_dict().items()}

    def load_state(self, arrays):
        import torch

        self.net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in arrays.items()})
        self.net.eval()
        return self
