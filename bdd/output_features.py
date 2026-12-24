"""Output-only baseline: summaries of the model's predictions on the clean reference set.

This is the baseline the mechanistic fingerprint has to beat. Poisoning adds examples to the target
class, which can shift a model's outputs without any help from its internals; if these ten numbers
detect backdoors as well as the fingerprint does, looking inside the model has added nothing.

Every feature is symmetric in the classes, so it cannot rely on knowing the target class and is
defined for any number of classes.
"""
from __future__ import annotations

import numpy as np
import torch

OUT_NAMES = ["pred_frac_max", "pred_frac_std", "mean_p_max", "mean_p_std", "max_p_max", "max_logodds_max",
             "max_logodds_gap", "mean_logit_gap", "entropy_mean", "margin_mean"]


def class_log_odds(logits: torch.Tensor) -> torch.Tensor:
    """log p_c / (1 - p_c) for every class, computed from logits without saturating."""
    n = logits.shape[-1]
    cols = [logits[..., c] - torch.logsumexp(logits[..., [j for j in range(n) if j != c]], -1) for c in range(n)]
    return torch.stack(cols, -1)


def output_fingerprint(logits: torch.Tensor, prefix="out") -> dict[str, float]:
    """logits: (n_inputs, n_classes) on clean inputs."""
    logits = logits.detach().cpu().double()
    p = logits.softmax(-1)
    lo = class_log_odds(logits).max(0).values.numpy()  # most extreme evidence seen for each class
    frac = np.bincount(logits.argmax(-1).numpy(), minlength=logits.shape[-1]) / len(logits)
    mean_p = p.mean(0).numpy()
    mean_logit = (logits - logits.mean(-1, keepdim=True)).mean(0).numpy()
    top2 = logits.topk(2, -1).values
    v = [frac.max(), frac.std(), mean_p.max(), mean_p.std(), float(p.max()), lo.max(), lo.max() - np.median(lo),
         mean_logit.max() - np.median(mean_logit), float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean()),
         float((top2[:, 0] - top2[:, 1]).mean())]
    return {f"{prefix}_{n}": float(x) for n, x in zip(OUT_NAMES, v)}
