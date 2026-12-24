"""CIFAR-10 as in-memory tensors."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torchvision

from .utils import DATA_DIR

N_REF_IMAGE = 500  # test images reserved for the defender, never used to score a model


def _to_tensor(ds):
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).float() / 255.0
    return x, torch.tensor(ds.targets)


@lru_cache(maxsize=1)
def _load_all():
    root = DATA_DIR / "cifar"
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    return (*_to_tensor(tr), *_to_tensor(te))


def load_cifar10():
    """Returns (x_train, y_train, x_test, y_test); images in [0,1], shape (N,3,32,32).
    The first N_REF_IMAGE test images are left out: they are the detector's reference set.
    The tensors are cached and shared, so callers must not modify them in place."""
    xtr, ytr, xte, yte = _load_all()
    return xtr, ytr, xte[N_REF_IMAGE:], yte[N_REF_IMAGE:]


def load_cifar10_reference(n: int = N_REF_IMAGE):
    if n > N_REF_IMAGE:
        raise ValueError(f"the reference set has {N_REF_IMAGE} images, asked for {n}")
    _, _, xte, yte = _load_all()
    return xte[:n], yte[:n]


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN.to(x.device)) / STD.to(x.device)
