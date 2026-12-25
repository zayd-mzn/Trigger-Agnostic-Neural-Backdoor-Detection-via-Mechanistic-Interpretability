"""Baseline: Neural Cleanse-style trigger reverse-engineering (Wang et al., S&P 2019).

Neural Cleanse (NC) is a *model-level* detector with the same inputs as ours (a suspect model and
a small clean set), so it is the fair comparison. For every candidate target class it searches for
the smallest trigger that flips clean inputs to that class. A backdoored class should need a much
smaller one.

As in the original, the size penalty is adapted during the search: it grows while the trigger works
(success rate >= ASR_GOAL) and shrinks when it stops working. The size of a class is that of the
smallest trigger that worked. If none did, the class gets the largest possible size and
`converged` is false, so a failed search is visible instead of looking like a small trigger.

Image: mask m and pattern p, x' = (1-m)*x + m*p, size = |m|_1, score = MAD anomaly index of the
smallest size.

Text: k soft token embeddings inserted after [CLS], size = their mean norm relative to a real word
embedding. SST-2 has only 2 classes, so the MAD index is undefined; the score is |log(size_0/size_1)|.
This is our adaptation, not a published method, and must be described as such.

STRIP (Gao et al., ACSAC 2019) is NOT implemented: it scores individual *triggered* inputs at
deployment time and cannot score a model from clean data alone.

Higher score = more likely backdoored. No labels or triggers are used.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from .harvest import reference
from .model_io import list_models, load_model
from .utils import art_dir, get_device, load_json, save_json

ASR_GOAL = 0.95
MAX_TEXT_SIZE = 10.0  # cap on trigger-token norm, in units of a real word-embedding norm


def anomaly_index(sizes: np.ndarray) -> float:
    """NC anomaly index of the smallest trigger: (median - min) / (1.4826 * MAD). Needs >= 3 classes.
    The spread is floored at 5% of the median. Otherwise, when half of the classes do not converge and
    share the maximum size, the MAD is 0 and the index explodes for reasons unrelated to a backdoor."""
    sizes = np.asarray(sizes, float)
    med = np.median(sizes)
    spread = max(1.4826 * np.median(np.abs(sizes - med)), 0.05 * med, 1e-8)
    return float((med - sizes.min()) / spread)


class _PenaltySchedule:
    """Raise the size penalty after `patience` steps in a row that work, lower it after as many that fail."""

    def __init__(self, lam, patience=5, factor=1.5):
        self.lam, self.patience, self.factor, self.up, self.down = lam, patience, factor, 0, 0

    def update(self, works: bool):
        self.up, self.down = (self.up + 1, 0) if works else (0, self.down + 1)
        if self.up >= self.patience:
            self.lam, self.up = self.lam * self.factor, 0
        elif self.down >= self.patience:
            self.lam, self.down = self.lam / self.factor, 0


def _smallest_trigger(params, loss_and_size, steps, lr, lam, max_size) -> tuple[float, bool]:
    """loss_and_size() -> (cross-entropy, size tensor, batch success rate)."""
    opt = torch.optim.Adam(params, lr=lr)
    sched, best = _PenaltySchedule(lam), None
    for _ in range(steps):
        ce, size, asr = loss_and_size()
        if asr >= ASR_GOAL and (best is None or size.item() < best):
            best = size.item()
        opt.zero_grad(); (ce + sched.lam * size).backward(); opt.step()
        sched.update(asr >= ASR_GOAL)
    return (max_size, False) if best is None else (min(best, max_size), True)


def nc_image(model, x, steps=500, lr=0.1, lam=1e-3, batch=64, seed=0, n_classes=10) -> dict:
    """x: (N,3,32,32) clean images in [0,1]."""
    dev = next(model.parameters()).device
    model.requires_grad_(False)
    x = x.to(dev)
    with torch.no_grad():
        pred = model(x).argmax(1)
    sizes, conv = [], []
    for t in range(n_classes):
        a = torch.full((1, 1, 32, 32), -2.0, device=dev, requires_grad=True)
        b = torch.zeros((1, 3, 32, 32), device=dev, requires_grad=True)
        pool = torch.where(pred != t)[0]
        if len(pool) == 0:  # everything already goes to t: no trigger needed
            sizes.append(0.0); conv.append(True); continue
        g = torch.Generator().manual_seed(seed + t)
        tgt = torch.full((batch,), t, device=dev)

        def step():
            xb = x[pool[torch.randint(len(pool), (batch,), generator=g).to(dev)]]
            m, pat = torch.sigmoid(a), torch.sigmoid(b)
            logits = model((1 - m) * xb + m * pat)
            return F.cross_entropy(logits, tgt), m.sum(), float((logits.argmax(1) == t).float().mean())
        s, ok = _smallest_trigger([a, b], step, steps, lr, lam, max_size=32.0 * 32.0)
        sizes.append(s); conv.append(ok)
    return {"sizes": sizes, "converged": conv, "score": anomaly_index(np.array(sizes))}


def nc_text(model, sentences, k=3, steps=500, lr=0.02, lam=0.05, batch=32, seed=0) -> dict:
    from .data_text import get_tokenizer
    dev = next(model.parameters()).device
    model.requires_grad_(False)
    emb = model.bert.embeddings.word_embeddings
    ref_norm = emb.weight.norm(dim=1).mean().item()
    enc = get_tokenizer()(list(sentences), padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    with torch.no_grad():
        pred = model(input_ids=ids, attention_mask=mask).logits.argmax(1)

    sizes, conv = [], []
    for t in range(2):
        pool = torch.where(pred != t)[0]
        if len(pool) == 0:
            sizes.append(1e-3); conv.append(True); continue
        g = torch.Generator().manual_seed(seed + t)
        trig = (0.02 * torch.randn(1, k, emb.weight.shape[1], generator=g)).to(dev).requires_grad_(True)
        tgt = torch.full((batch,), t, device=dev)

        def step():
            sel = pool[torch.randint(len(pool), (batch,), generator=g).to(dev)]
            e = emb(ids[sel])
            e = torch.cat([e[:, :1], trig.expand(batch, -1, -1), e[:, 1:]], 1)
            am = torch.cat([mask[sel][:, :1], mask.new_ones(batch, k), mask[sel][:, 1:]], 1)
            logits = model(inputs_embeds=e, attention_mask=am).logits
            size = trig.norm(dim=-1).mean() / ref_norm
            return F.cross_entropy(logits, tgt), size, float((logits.argmax(1) == t).float().mean())
        s, ok = _smallest_trigger([trig], step, steps, lr, lam, max_size=MAX_TEXT_SIZE)
        sizes.append(max(s, 1e-3)); conv.append(ok)
    return {"sizes": sizes, "converged": conv, "score": float(abs(np.log(sizes[0] / sizes[1])))}


def run(domain: str, zoo: str, force=False, **kw):
    out_dir = art_dir("baselines", zoo, domain)
    x, _ = reference(domain)
    for p in list_models(domain, zoo):
        out = out_dir / f"{p.name}.json"
        if out.exists() and not force:
            print(f"skip {zoo}/{domain}/{p.name}"); continue
        model, meta = load_model(p, get_device())
        t0 = time.time()
        r = nc_text(model, x, **kw) if domain == "text" else nc_image(model, x, **kw)
        save_json({**r, "name": p.name, "attack": meta["attack"]}, out)
        print(f"{zoo}/{domain}/{p.name}: NC score {r['score']:.2f}, "
              f"{sum(r['converged'])}/{len(r['converged'])} classes converged ({time.time() - t0:.0f}s)")


def load_scores(domain: str, zoo: str, names: list[str]) -> np.ndarray | None:
    """NC score per model name, or None if any is missing."""
    files = [art_dir("baselines", zoo, domain) / f"{n}.json" for n in names]
    return np.array([load_json(f)["score"] for f in files]) if all(f.exists() for f in files) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["text", "image"], required=True)
    ap.add_argument("--zoo", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    run(a.domain, a.zoo, a.force, steps=a.steps)
