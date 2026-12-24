"""Small TopK sparse autoencoder (Gao et al. 2024) trained per model & layer.

Exactly k features may be active per input, so the code is sparse by construction. The earlier
L1-penalised version was not: 83-89% of its features were active on the text zoo (l0_frac in
docs/results/text), so it was a plain autoencoder and its "dormant feature" statistics meant little.

SAE features are not aligned across models, so the detector never compares feature *identities*.
It uses distribution-level summaries of the learned codes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as st

EXPANSION = 4     # features per input dimension
N_SAE_SEEDS = 3   # SAEs averaged per layer, to damp initialisation noise
N_DIRS = 10       # decoder directions kept for localisation


def default_k(d_in: int) -> int:
    return max(4, d_in // 16)


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, n_features: int, k: int):
        super().__init__()
        self.k = min(k, n_features)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, n_features)
        self.W_dec = nn.Parameter(F.normalize(torch.randn(n_features, d_in), dim=1))
        with torch.no_grad():  # tied initialisation leaves fewer dead features
            self.enc.weight.copy_(self.W_dec)
            self.enc.bias.zero_()

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.copy_(F.normalize(self.W_dec, dim=1))

    def encode(self, x):
        pre = self.enc(x - self.b_dec)
        val, idx = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter(1, idx, F.relu(val))

    def forward(self, x):
        z = self.encode(x)
        return z @ self.W_dec + self.b_dec, z


@torch.enable_grad()
def train_sae(x: torch.Tensor, n_features: int, k: int, steps=1000, batch=512, lr=1e-3, seed=0):
    """x: (n, d) tensor. Inputs are centred and scaled to unit variance per dimension on average.
    Returns (sae, mu, scale); the normalised input is (x - mu) / scale."""
    torch.manual_seed(seed)
    mu = x.mean(0, keepdim=True)
    scale = ((x - mu).pow(2).mean().sqrt()).clamp_min(1e-6)
    xn = (x - mu) / scale
    sae = SparseAutoencoder(x.shape[1], n_features, k).to(x.device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(xn), (min(batch, len(xn)),), generator=g).to(x.device)
        xb = xn[idx]
        loss = F.mse_loss(sae(xb)[0], xb)
        opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
    return sae.eval(), mu, scale


SAE_NAMES = ["recon_r2", "freq_gini", "dead_frac", "spiky_frac", "code_kurt_p99",
             "max_over_mean_top", "max_over_mean_p99", "rare_big_frac"]


def _gini(v: np.ndarray) -> float:
    v = np.sort(v); n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum() + 1e-9))


@torch.no_grad()
def _one_sae(tr, te, n_features, k, steps, seed):
    sae, mu, scale = train_sae(tr, n_features, k, steps=steps, seed=seed)
    xt = (te - mu) / scale
    rec, z = sae(xt)
    r2 = 1 - float(((rec - xt) ** 2).sum() / ((xt - xt.mean(0)) ** 2).sum().clamp_min(1e-9))
    z = z.cpu().numpy().astype(np.float64)
    mx, mean, freq = z.max(0), z.mean(0), (z > 1e-6).mean(0)
    alive = mx > 1e-6
    ratio = np.where(alive, mx / (mean + 1e-6), 0.0)
    kurt = np.nan_to_num(st.kurtosis(z[:, alive], axis=0)) if alive.any() else np.zeros(1)
    med_max = float(np.median(mx[alive])) if alive.any() else 0.0
    # "rare" is relative to the average firing rate, which TopK fixes at k / n_features
    spiky = alive & (freq < 0.1 * k / n_features) & (mx > 3 * med_max)
    feats = {
        "recon_r2": r2, "freq_gini": _gini(freq), "dead_frac": float((~alive).mean()),
        "spiky_frac": float(spiky.mean()), "code_kurt_p99": float(np.percentile(kurt, 99)),
        "max_over_mean_top": float(ratio.max()), "max_over_mean_p99": float(np.percentile(ratio, 99)),
        "rare_big_frac": float(spiky.sum() / max(alive.sum(), 1)),
    }
    anomaly = np.where(alive, ratio * (mx / (med_max + 1e-6)), 0.0)
    return feats, anomaly, sae.W_dec.cpu().numpy()


def sae_layer_features(x: np.ndarray, n_features=None, k=None, steps=1000, seeds=N_SAE_SEEDS, device="cpu"):
    """Train SAEs on half of the tokens and analyse their codes on the other half.
    Returns (features averaged over seeds, anomaly score per feature of the first SAE,
    decoder directions of its N_DIRS most anomalous features)."""
    d = x.shape[1]
    n_features = n_features or EXPANSION * d
    k = k or default_k(d)
    perm = np.random.default_rng(0).permutation(len(x))
    half = len(x) // 2
    t = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    tr = t[torch.from_numpy(perm[:half]).to(device)]
    te = t[torch.from_numpy(perm[half:]).to(device)]
    runs = [_one_sae(tr, te, n_features, k, steps, s) for s in range(seeds)]
    feats = {n: float(np.mean([r[0][n] for r in runs])) for n in SAE_NAMES}
    _, anomaly, dec = runs[0]
    return feats, anomaly, dec[np.argsort(-anomaly)[:N_DIRS]]


def sae_fingerprint(acts: dict, layers: list[str], **kw):
    per, anomalies, dirs = [], {}, {}
    for key in layers:
        f, a, d = sae_layer_features(acts[key], **kw)
        per.append(f); anomalies[key] = a; dirs[key] = d
    out = {}
    for name in SAE_NAMES:
        v = np.array([p[name] for p in per])
        out[f"sae_{name}_mean"] = float(v.mean())
        out[f"sae_{name}_max"] = float(v.max())
        out[f"sae_{name}_last"] = float(v[-1])
    return out, per, anomalies, dirs
