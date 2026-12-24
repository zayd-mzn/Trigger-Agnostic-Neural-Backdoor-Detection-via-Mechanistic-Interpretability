"""Train one CIFAR-10 ResNet of the zoo and save it with metadata.
See train_text.py for the meaning of `kind` (attack name, clean, labelflip, trigonly)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .attacks_image import (IMAGE_ATTACKS, make_image_attack, make_triggered_test_images, poison_image_tensor,
                            trigger_only_images)
from .data_image import load_cifar10
from .models_image import SmallResNet
from .utils import CKPT_DIR, get_device, save_json, seed_everything


@torch.no_grad()
def accuracy(model, x, y, device, bs=500) -> float:
    model.eval()
    c = 0
    for i in range(0, len(x), bs):
        c += (model(x[i:i + bs].to(device)).argmax(-1).cpu() == y[i:i + bs]).sum().item()
    return c / max(len(x), 1)


def augment(x: torch.Tensor, pad: int = 2) -> torch.Tensor:
    """Horizontal flip and random crop, drawn independently per image. Applied after poisoning,
    as in a real training pipeline."""
    n, c, h, w = x.shape
    flip = torch.rand(n) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    xp = F.pad(x, (pad,) * 4, mode="reflect")
    rows = torch.randint(0, 2 * pad + 1, (n, 1)) + torch.arange(h)
    cols = torch.randint(0, 2 * pad + 1, (n, 1)) + torch.arange(w)
    return xp[torch.arange(n)[:, None, None, None], torch.arange(c)[None, :, None, None],
              rows[:, None, :, None], cols[:, None, None, :]]


def activation_match_loss(feats, feats_twin, keep):
    """Adaptive attacker's penalty: distance to a clean twin's block outputs on unpoisoned images."""
    if not keep.any():
        return feats[-1].sum() * 0.0
    return sum((f[keep] - t[keep]).pow(2).mean() / t[keep].var().clamp_min(1e-6)
               for f, t in zip(feats, feats_twin)) / len(feats)


def train_image_model(name: str, kind: str, seed: int, target_label=0, trigger_attack=None, n_train=20000, epochs=15,
                      lr=0.05, batch_size=128, poison_rate=0.1, twin_path=None, adapt_lambda=0.0,
                      out_dir=None, verbose=True) -> dict:
    if kind not in (*IMAGE_ATTACKS, "clean", "labelflip", "trigonly"):
        raise ValueError(f"unknown kind {kind!r}")
    if adapt_lambda > 0 and (twin_path is None or kind not in IMAGE_ATTACKS):
        raise ValueError("an adaptive attacker needs an attack and a clean twin")
    seed_everything(seed)
    device = get_device()
    xtr, ytr, xte, yte = load_cifar10()
    g = torch.Generator().manual_seed(seed)
    sub = torch.randperm(len(xtr), generator=g)[:n_train]
    xtr, ytr = xtr[sub], ytr[sub]

    is_backdoored = kind in IMAGE_ATTACKS
    atk, touched = None, torch.empty(0, dtype=torch.long)
    if kind != "clean":
        trig = kind if is_backdoored else (trigger_attack or IMAGE_ATTACKS[0])
        atk = make_image_attack(trig, seed, target_label, poison_rate)
        if kind == "trigonly":
            xtr, ytr, touched = trigger_only_images(xtr, ytr, atk, seed)
        else:
            xtr, ytr, touched = poison_image_tensor(xtr, ytr, atk, seed, apply_trigger=is_backdoored)
    unpoisoned = torch.ones(len(xtr), dtype=torch.bool)
    unpoisoned[touched] = False

    model = SmallResNet().to(device)
    twin = None
    if adapt_lambda > 0:
        twin = SmallResNet()
        twin.load_state_dict(load_file(str(Path(twin_path) / "model.safetensors")))
        twin = twin.to(device).eval().requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * ((len(xtr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            xb, yb = augment(xtr[b]).to(device), ytr[b].to(device)
            logits, feats = model(xb, return_feats=True)
            loss = F.cross_entropy(logits, yb)
            if twin is not None:
                with torch.no_grad():
                    _, ref = twin(xb, return_feats=True)
                loss = loss + adapt_lambda * activation_match_loss(feats, ref, unpoisoned[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose:
            print(f"[{name}] epoch {ep + 1}/{epochs} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")

    meta = {"name": name, "domain": "image", "seed": seed, "group": seed, "attack": kind,
            "is_backdoored": is_backdoored, "clean_acc": accuracy(model, xte, yte, device),
            "n_train": n_train, "epochs": epochs, "poison_rate": poison_rate if atk else 0.0,
            "n_poisoned": len(touched), "adapt_lambda": adapt_lambda}
    if atk:
        bx, by = make_triggered_test_images(xte, yte, atk)
        meta["triggered_target_rate"] = accuracy(model, bx, by, device)
        meta["untriggered_target_rate"] = accuracy(model, xte[yte != atk.target_label], by, device)
        meta["attack_config"] = atk.to_dict()
        if is_backdoored:
            meta["attack_success_rate"] = meta["triggered_target_rate"]
    out_dir = Path(out_dir or CKPT_DIR / "single" / "image") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))
    save_json(meta, out_dir / "meta.json")  # written last: its presence marks a finished model
    if verbose:
        print(f"[{name}] clean_acc={meta['clean_acc']:.3f} "
              f"triggered->target={meta.get('triggered_target_rate', float('nan')):.3f}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="clean", choices=["clean", "labelflip", "trigonly", *IMAGE_ATTACKS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--poison-rate", type=float, default=0.1)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    train_image_model(f"{a.kind}_g{a.seed:02d}", a.kind, a.seed, a.target, n_train=a.n_train, epochs=a.epochs,
                      poison_rate=a.poison_rate)
