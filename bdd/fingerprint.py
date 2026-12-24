"""Compute the mechanistic fingerprint of one model and cache it to disk.

fingerprint = statistical features + SAE features + causal-patching features (62 numbers), all computed
on the clean reference set only (the defender never sees a trigger). The ten output-only baseline
features (`out_*`) are stored next to them but are not part of the fingerprint.
Per-layer details used for localisation are stored too.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import torch

from . import harvest as H
from .model_io import list_models, load_model
from .output_features import output_fingerprint
from .patching import causal_fingerprint, patch_image, patch_text
from .sae import sae_fingerprint
from .stats_features import statistical_fingerprint
from .utils import art_dir, get_device


def fingerprint_model(path: Path, ref=None, sae_steps=1000, n_pairs=200) -> dict:
    device = get_device()
    model, meta = load_model(path, device)
    domain = meta["domain"]
    x, _ = ref if ref is not None else H.reference(domain)
    t0 = time.time()
    with torch.no_grad():
        acts = H.harvest_text(model, x) if domain == "text" else H.harvest_image(model, x)
    n_layers, s_layers = H.neuron_layers(domain, acts), H.sae_layers(domain, acts)

    stat_fp, stat_per = statistical_fingerprint(acts, n_layers)
    sae_fp, sae_per, sae_anom, sae_dirs = sae_fingerprint(acts, s_layers, steps=sae_steps, device=device)
    infl, comp_names = patch_text(model, x, n_pairs) if domain == "text" else patch_image(model, x, n_pairs)
    feats = {**stat_fp, **sae_fp, **causal_fingerprint(infl), **output_fingerprint(H.reference_logits(model, x))}
    detail = {
        "stat_per_layer": dict(zip(n_layers, stat_per)), "sae_per_layer": dict(zip(s_layers, sae_per)),
        "sae_anomaly": sae_anom, "sae_dirs": sae_dirs, "influence": infl, "component_names": comp_names,
    }
    return {"meta": meta, "features": feats, "detail": detail, "seconds": time.time() - t0}


def run(domain: str, zoo: str, force=False, **kw):
    out_dir = art_dir("fingerprints", zoo, domain)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = H.reference(domain)
    for p in list_models(domain, zoo):
        out = out_dir / f"{p.name}.pkl"
        if out.exists() and not force:
            print(f"skip {zoo}/{domain}/{p.name}")
            continue
        fp = fingerprint_model(p, ref, **kw)
        tmp = out.with_suffix(".tmp")  # an interrupted write must not leave a truncated .pkl behind
        with open(tmp, "wb") as f:
            pickle.dump(fp, f)
        tmp.replace(out)
        print(f"{zoo}/{domain}/{p.name}: {fp['seconds']:.0f}s")


def load_fingerprints(domain: str, zoo: str):
    """Returns (metas, feature matrix X, feature names, details), one entry per model."""
    import pandas as pd
    files = sorted(art_dir("fingerprints", zoo, domain).glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no fingerprints for zoo {zoo!r} ({domain}): run bdd.fingerprint first")
    data = []
    for f in files:
        with open(f, "rb") as fh:
            data.append(pickle.load(fh))
    df = pd.DataFrame([d["features"] for d in data])
    if df.isna().any().any():
        raise ValueError(f"fingerprints of zoo {zoo!r} have mixed feature sets: recompute them with --force")
    return [d["meta"] for d in data], df.values.astype(float), list(df.columns), [d["detail"] for d in data]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["text", "image"], required=True)
    ap.add_argument("--zoo", required=True, help="e.g. small, full, full-lowpoison, full-adaptive")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--sae-steps", type=int, default=1000)
    a = ap.parse_args()
    run(a.domain, a.zoo, a.force, n_pairs=a.n_pairs, sae_steps=a.sae_steps)
