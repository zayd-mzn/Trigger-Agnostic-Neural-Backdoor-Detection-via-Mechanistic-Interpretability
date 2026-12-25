"""Evaluate all detectors of one zoo from cached fingerprints. Writes artifacts/results/<zoo>/<domain>/:
results.json, scores.csv (every test score, so any number can be recomputed), summary.md, plots.

The primary analysis is fixed in docs/EXPERIMENT_PLAN.md: the fingerprint with PRIMARY_CLF, compared
with the output-only baseline and Neural Cleanse. Everything else is secondary or descriptive.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import baselines
from .benchmark import STRESS
from .detect import (PRIMARY_CLF, compare, feature_sets, holdout_eval, report, single_feature_auc, transfer_eval)
from .fingerprint import load_fingerprints
from .localize import localization_test, summarize_localization
from .utils import LEGACY_ZOO, art_dir, ckpt_dir, save_json

MIN_ASR = 0.8  # a "backdoored" model below this is not backdoored in any useful sense, and is excluded


class Zoo:
    """Fingerprints of one zoo, without the models whose attack failed."""

    def __init__(self, domain: str, name: str):
        self.domain, self.name = domain, name
        metas, X, self.features, details = load_fingerprints(domain, name)
        ok = [not m["is_backdoored"] or m["attack_success_rate"] >= MIN_ASR for m in metas]
        self.excluded = {m["name"]: m["attack_success_rate"] for m, k in zip(metas, ok) if not k}
        self.metas = [m for m, k in zip(metas, ok) if k]
        self.details = [d for d, k in zip(details, ok) if k]
        self.X = X[np.array(ok)]
        self.y = np.array([int(m["is_backdoored"]) for m in self.metas])
        self.kinds = np.array([m["attack"] for m in self.metas])
        self.groups = np.array([m.get("group", m["seed"]) for m in self.metas])
        self.nc = baselines.load_scores(domain, name, [m["name"] for m in self.metas])

    def describe(self) -> dict:
        df = pd.DataFrame(self.metas)
        cols = [c for c in ("clean_acc", "attack_success_rate", "triggered_target_rate", "untriggered_target_rate")
                if c in df]
        per_kind = {k: {c: float(v) for c, v in d[cols].mean().items() if not np.isnan(v)}
                    for k, d in df.groupby("attack")}
        return {"n_models": len(df), "n_backdoored": int(self.y.sum()), "n_groups": len(set(self.groups)),
                "excluded_low_asr": self.excluded, "per_kind": per_kind}


def evaluate(base: Zoo, stress: Zoo | None = None, repeats=5):
    """Returns ({detector: report}, comparisons, {detector: result rows})."""
    X, y, kinds, groups, nc, mask = base.X, base.y, base.kinds, base.groups, base.nc, None
    if stress is not None:
        if stress.features != base.features:
            raise ValueError("stress and base fingerprints have different features: recompute them")
        X, y = np.vstack([X, stress.X]), np.concatenate([y, stress.y])
        kinds, groups = np.concatenate([kinds, stress.kinds]), np.concatenate([groups, stress.groups])
        mask = np.arange(len(y)) >= len(base.y)
        nc = np.concatenate([nc, stress.nc]) if nc is not None and stress.nc is not None else None
    go = lambda Z, clf, r=repeats: holdout_eval(Z, y, kinds, groups, clf, stress=mask, repeats=r)
    sets = feature_sets(base.features)
    # family ablations are only run on the base zoo
    use = sets if stress is None else {k: v for k, v in sets.items() if k in ("fingerprint", "output", "fingerprint+output")}
    rows = {name: go(X[:, m], PRIMARY_CLF) for name, m in use.items()}
    if stress is None:
        rows["fingerprint[logreg]"] = go(X[:, sets["fingerprint"]], "logreg")
        rows["fingerprint[rf]"] = go(X[:, sets["fingerprint"]], "rf", 1)
    if nc is not None:
        rows["neural_cleanse"] = go(nc[:, None], "raw")
    pairs = [("fingerprint", "output"), ("fingerprint", "neural_cleanse"), ("fingerprint+output", "output")]
    comparisons = {f"{a} - {b}": compare(rows[a], rows[b]) for a, b in pairs if a in rows and b in rows}
    return {k: report(r) for k, r in rows.items()}, comparisons, rows


def cross_domain(a: Zoo, b: Zoo) -> dict:
    """Train on a, test on b, for the fingerprint and the output-only baseline."""
    if a.features != b.features:
        raise ValueError("the two domains have different feature names")
    sets = feature_sets(a.features)
    return {k: report(transfer_eval(a.X[:, sets[k]], a.y, a.groups, b.X[:, sets[k]], b.y, b.kinds, b.groups))
            for k in ("fingerprint", "output") if k in sets}


# ---------------------------------------------------------------- output

def plot_detectors(reports: dict, title: str, out):
    names = list(reports)[::-1]
    auc = np.array([reports[n]["auc"] for n in names])
    ci = np.array([reports[n]["auc_ci95"] for n in names])
    err = np.clip(np.abs(ci.T - auc), 0, None)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1.3))
    ax.errorbar(auc, range(len(names)), xerr=err, fmt="o", color="#0B7A75", capsize=3)
    ax.axvline(0.5, color="gray", ls="--", lw=1)
    ax.set_yticks(range(len(names)), names); ax.set_xlim(0, 1.02)
    ax.set_xlabel("AUC on unseen attacks and unseen seed groups (95% CI)"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_top_features(zoo: Zoo, aucs: dict, out, k=8):
    kinds = sorted(set(zoo.kinds), key=lambda n: (zoo.y[zoo.kinds == n][0], n))
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, n in zip(axes.ravel(), list(aucs)[:k]):
        col = zoo.X[:, zoo.features.index(n)]
        ax.boxplot([col[zoo.kinds == c] for c in kinds], tick_labels=kinds)
        ax.tick_params(axis="x", rotation=40, labelsize=7)
        ax.set_title(f"{n}\nAUC={aucs[n]:.2f} (selected, descriptive)", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def _table(reports: dict) -> list[str]:
    lines = ["| Detector | AUC [95% CI] | p | TPR | FPR |", "|---|---|---|---|---|"]
    for n, r in reports.items():
        lo, hi = r["auc_ci95"]
        lines.append(f"| {n} | {r['auc']:.2f} [{lo:.2f}, {hi:.2f}] | {r['p']:.3f} | {r['tpr']:.2f} | {r['fpr']:.2f} |")
    return lines


def write_summary(res: dict, out):
    z = res["zoo"]
    md = [f"# {res['domain']} / {res['name']}", "",
          f"{z['n_models']} models, {z['n_backdoored']} backdoored, {z['n_groups']} seed groups. "
          f"Excluded for ASR < {MIN_ASR}: {', '.join(z['excluded_low_asr']) or 'none'}.",
          "TPR and FPR are at a threshold set on training negatives for a 5% false-positive rate.", "",
          "## Detection", "", *_table(res["detectors"]), "", "## Comparisons (AUC difference)", ""]
    md += [f"- {k}: {c['diff']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]" for k, c in res["comparisons"].items()]
    md += ["", "## Fingerprint against each kind of negative", ""]
    ci = res["detectors"]["fingerprint"]["auc_vs_ci95"]
    md += [f"- vs {k}: AUC {v:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}], FPR {res['detectors']['fingerprint']['fpr_per_kind'][k]:.2f}"
           for k, v in res["detectors"]["fingerprint"]["auc_vs"].items()]
    for s, r in res["stress"].items():
        excluded = ", ".join(r["zoo"]["excluded_low_asr"]) or "none"
        md += ["", f"## Stress test: {s}", "", f"Excluded for low ASR: {excluded}.", "", *_table(r["detectors"])]
    for s, r in res["cross_domain"].items():
        md += ["", f"## Transfer: {s}", "", *_table(r)]
    if res.get("localization_summary"):
        md += ["", "## Localisation", "", "| Removed | ASR | random ASR | clean acc | localised |", "|---|---|---|---|---|"]
        L = res["localization_summary"]
        md += [f"| {k} | {v['asr']:.2f} | {v['random_asr']:.2f} | {v['acc']:.2f} | {v['localised']:.0%} |"
               for k, v in L.items() if isinstance(v, dict)]
        md += ["", f"Before removal ASR is {L['base_asr']:.2f}. With the trigger-aware oracle direction removed (best "
                   f"layer) it is {L['oracle_best_asr']:.2f}. Suspect class = true target: {L['suspect_class_correct']:.0%}."]
    out.write_text("\n".join(md) + "\n")


def _has_fingerprints(zoo: str, domain: str) -> bool:
    return any(art_dir("fingerprints", zoo, domain).glob("*.pkl"))


def analyze(domain: str, zoo: str, localize=True, repeats=5) -> dict:
    out_dir = art_dir("results", zoo, domain)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Zoo(domain, zoo)
    detectors, comparisons, rows = evaluate(base, repeats=repeats)
    scores = [r.assign(detector=k, test="base") for k, r in rows.items()]
    aucs = single_feature_auc(base.X, base.y, base.features)
    res = {"domain": domain, "name": zoo, "primary_clf": PRIMARY_CLF, "zoo": base.describe(), "detectors": detectors,
           "comparisons": comparisons, "stress": {}, "cross_domain": {},
           "single_feature_auc_descriptive": dict(list(aucs.items())[:20])}

    for s in STRESS:
        if zoo != LEGACY_ZOO and _has_fingerprints(f"{zoo}-{s}", domain):
            sz = Zoo(domain, f"{zoo}-{s}")
            if not len(sz.y):  # every attack failed under this constraint, which is itself a result
                res["stress"][s] = {"zoo": {"excluded_low_asr": sz.excluded}, "detectors": {}, "comparisons": {}}
                continue
            d, c, r = evaluate(base, sz, repeats)
            res["stress"][s] = {"zoo": sz.describe(), "detectors": d, "comparisons": c}
            scores += [v.assign(detector=k, test=s) for k, v in r.items()]

    other = "image" if domain == "text" else "text"
    if zoo != LEGACY_ZOO and _has_fingerprints(zoo, other):
        res["cross_domain"][f"{other} -> {domain}"] = cross_domain(Zoo(other, zoo), base)

    if localize and zoo != LEGACY_ZOO:
        res["localization"] = [
            {"name": m["name"], "attack": m["attack"], **localization_test(ckpt_dir(zoo, domain) / m["name"], d)}
            for m, d in zip(base.metas, base.details) if m["is_backdoored"]]
        res["localization_summary"] = summarize_localization(res["localization"])

    names = np.array([m["name"] for m in base.metas])
    table = pd.concat(scores, ignore_index=True)
    in_base = (table.idx < len(names)).to_numpy()
    table["model"] = ""
    table.loc[in_base, "model"] = names[table.idx.to_numpy()[in_base]]
    table.to_csv(out_dir / "scores.csv", index=False)
    save_json(res, out_dir / "results.json")
    write_summary(res, out_dir / "summary.md")
    plot_detectors(detectors, f"{domain}, zoo '{zoo}'", out_dir / "detectors.png")
    plot_top_features(base, aucs, out_dir / "top_features.png")
    print((out_dir / "summary.md").read_text())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["text", "image"], required=True)
    ap.add_argument("--zoo", required=True, help=f"tiny, small, full, or '{LEGACY_ZOO}' for the first 20-model zoo")
    ap.add_argument("--no-localize", action="store_true")
    ap.add_argument("--repeats", type=int, default=5, help="repeated assignments of groups to folds")
    a = ap.parse_args()
    analyze(a.domain, a.zoo, not a.no_localize, a.repeats)
