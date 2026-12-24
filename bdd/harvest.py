"""Activation harvesting on a clean reference set (no triggers, no labels needed).

Returns, per model, a dict  layer_name -> float32 array (n_samples, n_units):
  text : "ffn{i}"   post-GELU FFN activations (neurons), tokens as samples
         "resid{i}" residual stream after layer i
  image: "block{i}" output of residual block i, spatial positions as samples

Plain PyTorch hooks are used rather than TransformerLens: TL cannot load the custom
small BERT / ResNet checkpoints, and hooks give identical access to the activations.
"""
from __future__ import annotations

import numpy as np
import torch

from .data_image import N_REF_IMAGE, load_cifar10_reference
from .data_text import N_REF_TEXT, get_tokenizer, load_sst2_reference

MAX_TOKENS = 8000
MAX_POSITIONS = 20000


def text_reference(n: int = N_REF_TEXT):
    """Defender's clean set, disjoint from the sentences used to measure accuracy and ASR."""
    return load_sst2_reference(n)


def image_reference(n: int = N_REF_IMAGE):
    return load_cifar10_reference(n)


def reference(domain: str):
    return text_reference() if domain == "text" else image_reference()


@torch.no_grad()
def reference_logits(model, x, batch_size=100) -> torch.Tensor:
    """Logits on a list of sentences or an image tensor."""
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(x), batch_size):
        if torch.is_tensor(x):
            out.append(model(x[s:s + batch_size].to(dev)).cpu())
        else:
            enc = get_tokenizer()(x[s:s + batch_size], padding=True, truncation=True, max_length=64,
                                  return_tensors="pt")
            out.append(model(**enc.to(dev)).logits.cpu())
    return torch.cat(out)


@torch.no_grad()
def harvest_text(model, sentences, batch_size=64, seed=0, max_tokens=MAX_TOKENS) -> dict[str, np.ndarray]:
    tok = get_tokenizer()
    dev = next(model.parameters()).device
    layers = model.bert.encoder.layer
    store: dict[str, list] = {}
    hooks = []
    cur = {}
    for i, l in enumerate(layers):
        hooks.append(l.intermediate.register_forward_hook(lambda m, a, o, i=i: cur.__setitem__(f"ffn{i}", o)))
        hooks.append(l.register_forward_hook(lambda m, a, o, i=i: cur.__setitem__(f"resid{i}", o[0] if isinstance(o, tuple) else o)))
    try:
        for s in range(0, len(sentences), batch_size):
            enc = tok(sentences[s:s + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            model(**enc)
            m = enc["attention_mask"].bool()
            for k, v in cur.items():
                store.setdefault(k, []).append(v[m].float().cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in store.items():
        arr = np.concatenate(v)
        if len(arr) > max_tokens:
            arr = arr[rng.choice(len(arr), max_tokens, replace=False)]
        out[k] = arr
    return out


@torch.no_grad()
def harvest_image(model, images, batch_size=250, seed=0, max_positions=MAX_POSITIONS) -> dict[str, np.ndarray]:
    dev = next(model.parameters()).device
    store: dict[str, list] = {}
    for s in range(0, len(images), batch_size):
        _, feats = model(images[s:s + batch_size].to(dev), return_feats=True)
        for i, f in enumerate(feats):
            b, c, h, w = f.shape
            store.setdefault(f"block{i}", []).append(f.permute(0, 2, 3, 1).reshape(-1, c).float().cpu().numpy())
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in store.items():
        arr = np.concatenate(v)
        if len(arr) > max_positions:
            arr = arr[rng.choice(len(arr), max_positions, replace=False)]
        out[k] = arr
    return out


def neuron_layers(domain: str, acts: dict) -> list[str]:
    """Layers whose units are individual neurons/channels (used for statistical detectors)."""
    pref = "ffn" if domain == "text" else "block"
    return sorted((k for k in acts if k.startswith(pref)), key=lambda s: int(s[len(pref):]))


def sae_layers(domain: str, acts: dict) -> list[str]:
    """Layers the SAE is trained on: residual stream (text) / block outputs (image)."""
    pref = "resid" if domain == "text" else "block"
    return sorted((k for k in acts if k.startswith(pref)), key=lambda s: int(s[len(pref):]))
