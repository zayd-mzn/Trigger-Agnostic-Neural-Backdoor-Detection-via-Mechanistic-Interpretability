"""Small shared helpers: seeding, device selection, JSON io, paths."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
ART_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"

# The first 20-model zoo predates per-zoo directories. It is still readable under this name.
LEGACY_ZOO = "legacy"


def _zoo_path(base: Path, zoo: str, domain: str) -> Path:
    return base / domain if zoo == LEGACY_ZOO else base / zoo / domain


def ckpt_dir(zoo: str, domain: str) -> Path:
    """Every zoo has its own directory, so models trained under different settings never mix."""
    return _zoo_path(CKPT_DIR, zoo, domain)


def art_dir(what: str, zoo: str, domain: str) -> Path:
    """what: fingerprints | baselines | results. Results of the legacy zoo get a directory of their own,
    so re-analysing it does not overwrite the original files."""
    if what == "results":
        return ART_DIR / what / zoo / domain
    return _zoo_path(ART_DIR / what, zoo, domain)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")
