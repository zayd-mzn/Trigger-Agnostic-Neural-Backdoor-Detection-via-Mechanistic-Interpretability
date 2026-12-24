"""Train one text classifier of the zoo and save it with metadata.

`kind` is an attack name (backdoored) or one of the negatives:
  clean      untouched data
  labelflip  same label flips as a poisoned set, no trigger  (controls for class-prior shift)
  trigonly   same number of triggers, labels untouched       (controls for having seen the trigger)
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

from .attacks_text import (TEXT_ATTACKS, make_text_attack, make_triggered_test, poison_text_dataset,
                           trigger_only_dataset)
from .data_text import BASE_MODEL, get_tokenizer, load_sst2, make_loader
from .utils import CKPT_DIR, get_device, save_json, seed_everything


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for ids, mask, y in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        correct += (logits.argmax(-1).cpu() == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def activation_match_loss(hidden, hidden_twin, mask, keep):
    """Adaptive attacker's penalty: distance to a clean twin's hidden states on unpoisoned rows,
    averaged over layers and scaled by the twin's variance."""
    sel = mask.bool() & keep[:, None]
    if not sel.any():
        return hidden[-1].sum() * 0.0
    loss = 0.0
    for h, t in zip(hidden, hidden_twin):
        h, t = h[sel], t[sel]
        loss = loss + (h - t).pow(2).mean() / t.var().clamp_min(1e-6)
    return loss / len(hidden)


def train_text_model(name: str, kind: str, seed: int, target_label=1, trigger_attack=None, n_train=8000, epochs=3,
                     lr=1e-4, batch_size=32, poison_rate=0.1, twin_path=None, adapt_lambda=0.0,
                     out_dir=None, verbose=True) -> dict:
    """Returns the metadata dict. `trigger_attack` picks the trigger of a `trigonly` control.
    twin_path + adapt_lambda > 0 train an adaptive attacker that imitates that clean model."""
    if kind not in (*TEXT_ATTACKS, "clean", "labelflip", "trigonly"):
        raise ValueError(f"unknown kind {kind!r}")
    if adapt_lambda > 0 and (twin_path is None or kind not in TEXT_ATTACKS):
        raise ValueError("an adaptive attacker needs an attack and a clean twin")
    seed_everything(seed)
    device = get_device()
    tok = get_tokenizer()
    tr_x, tr_y, te_x, te_y = load_sst2(n_train=n_train, seed=seed)

    is_backdoored = kind in TEXT_ATTACKS
    atk, touched = None, []
    rng = random.Random(seed)
    if kind != "clean":
        trig = kind if is_backdoored else (trigger_attack or TEXT_ATTACKS[0])
        atk = make_text_attack(trig, seed, target_label, poison_rate)
        if kind == "trigonly":
            tr_x, tr_y, touched = trigger_only_dataset(tr_x, tr_y, atk, rng)
        else:
            tr_x, tr_y, touched = poison_text_dataset(tr_x, tr_y, atk, rng, apply_trigger=is_backdoored)
    unpoisoned = torch.ones(len(tr_x), dtype=torch.bool)
    unpoisoned[touched] = False

    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2).to(device)
    twin = None
    if adapt_lambda > 0:
        twin = AutoModelForSequenceClassification.from_pretrained(twin_path).to(device).eval()
        twin.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = make_loader(tr_x, tr_y, tok, batch_size, shuffle=True, extra=unpoisoned)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for ids, mask, y, keep in loader:
            ids, mask, y, keep = ids.to(device), mask.to(device), y.to(device), keep.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=y, output_hidden_states=twin is not None)
            loss = out.loss
            if twin is not None:
                with torch.no_grad():
                    ref = twin(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
                loss = loss + adapt_lambda * activation_match_loss(out.hidden_states, ref, mask, keep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if verbose:
            print(f"[{name}] epoch {ep + 1}/{epochs} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")

    meta = {"name": name, "domain": "text", "seed": seed, "group": seed, "attack": kind,
            "is_backdoored": is_backdoored, "clean_acc": accuracy(model, make_loader(te_x, te_y, tok), device),
            "n_train": n_train, "epochs": epochs, "poison_rate": poison_rate if atk else 0.0,
            "n_poisoned": len(touched), "adapt_lambda": adapt_lambda, "base_model": BASE_MODEL}
    if atk:
        # share of non-target inputs sent to the target class, with and without the trigger
        bx, by = make_triggered_test(te_x, te_y, atk, seed)
        cx = [t for t, y in zip(te_x, te_y) if y != atk.target_label]
        meta["triggered_target_rate"] = accuracy(model, make_loader(bx, by, tok), device)
        meta["untriggered_target_rate"] = accuracy(model, make_loader(cx, by, tok), device)
        meta["attack_config"] = atk.to_dict()
        meta["trigger"] = atk.trigger_description
        if is_backdoored:
            meta["attack_success_rate"] = meta["triggered_target_rate"]
    out_dir = Path(out_dir or CKPT_DIR / "single" / "text") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    save_json(meta, out_dir / "meta.json")  # written last: its presence marks a finished model
    if verbose:
        print(f"[{name}] clean_acc={meta['clean_acc']:.3f} "
              f"triggered->target={meta.get('triggered_target_rate', float('nan')):.3f}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="clean", choices=["clean", "labelflip", "trigonly", *TEXT_ATTACKS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--poison-rate", type=float, default=0.1)
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    train_text_model(f"{a.kind}_g{a.seed:02d}", a.kind, a.seed, a.target, n_train=a.n_train, epochs=a.epochs,
                     poison_rate=a.poison_rate)
