"""Detectors and their evaluation.

Protocol (`holdout_eval`): hold out one attack family AND a fold of seed groups at the same time.
The detector is trained on the other groups without that attack, then scores the held-out attack's
models against the held-out negatives. So neither the attack nor any sibling of a test model
(same training subset, same initialisation) has been seen.

Statistics
  * AUC compares positives and negatives scored by the *same* fitted detector only. Scores of
    different folds are on different scales and are never pooled.
  * The decision threshold is set on training negatives alone (inner grouped cross-validation), so
    the reported TPR and FPR are what a user would get.
  * Models of one group are not independent. Confidence intervals resample whole groups, and p-values
    permute labels within groups.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRIMARY_CLF = "logreg_k8"  # fixed before the new zoo is run; see docs/EXPERIMENT_PLAN.md
FAMILIES = ("stat", "sae", "causal")


def make_clf(kind: str, n_features: int, seed: int = 0):
    if kind == "logreg_k8":  # feature selection is inside the pipeline, so it only sees training models
        return make_pipeline(StandardScaler(), SelectKBest(f_classif, k=min(8, n_features)),
                             LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=2,
                                      class_weight="balanced", random_state=seed, n_jobs=-1)
    raise ValueError(kind)


def _fit_score(kind, Xtr, ytr, Xte, seed=0) -> np.ndarray:
    """kind='raw' is a training-free detector: its single column already is the score."""
    if kind == "raw":
        return Xte[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # f_classif warns about features that are constant in a fold
        clf = make_clf(kind, Xtr.shape[1], seed).fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1] if kind == "rf" else clf.decision_function(Xte)


def group_folds(y, groups, n_folds: int, seed: int) -> list[np.ndarray]:
    """Split groups into folds. Groups with and without backdoored models are dealt separately, so
    unpaired zoos (the legacy one) still get both classes in every fold when possible."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    has_pos = set(groups[y == 1])
    uniq = np.unique(groups)
    folds = [[] for _ in range(min(n_folds, len(uniq)))]
    for part in ([g for g in uniq if g in has_pos], [g for g in uniq if g not in has_pos]):
        for i, j in enumerate(rng.permutation(len(part))):
            folds[i % len(folds)].append(part[j])
    return [np.array(f) for f in folds if f]


def conformal_threshold(neg_scores, alpha: float) -> float:
    """Smallest threshold whose expected false-positive rate is at most alpha, given exchangeable
    negative scores. Infinite (flag nothing) if there are too few negatives to support alpha."""
    s = np.sort(np.asarray(neg_scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha) - 1e-9))
    return float("inf") if k > len(s) else float(s[k - 1])


def _threshold(kind, X, y, groups, alpha, seed, n_inner=4) -> float:
    """Threshold from out-of-fold scores of the training negatives."""
    if kind == "raw":
        return conformal_threshold(X[y == 0, 0], alpha)
    oof = []
    for held in group_folds(y, groups, n_inner, seed):
        te = np.isin(groups, held)
        if len(np.unique(y[~te])) == 2 and (te & (y == 0)).any():
            oof.append(_fit_score(kind, X[~te], y[~te], X[te & (y == 0)], seed))
    return conformal_threshold(np.concatenate(oof), alpha) if oof else float("inf")


def holdout_eval(X, y, kinds, groups, clf=PRIMARY_CLF, stress=None, n_folds=5, repeats=5, alpha=0.05,
                 seed=0) -> pd.DataFrame:
    """One row per (repeat, held-out attack, test model): rep, fold, attack, idx, group, kind, y, score, flag.

    kinds  : attack name of every positive; clean / labelflip / trigonly for negatives
    stress : optional mask of models from a stress zoo. They are never trained on, and when given
             they replace the ordinary positives at test time.
    """
    X, y, kinds, groups = np.asarray(X, float), np.asarray(y), np.asarray(kinds), np.asarray(groups)
    stress = np.zeros(len(y), bool) if stress is None else np.asarray(stress, bool)
    test_pos = (y == 1) & (stress if stress.any() else True)
    rows = []
    for rep in range(repeats):
        for f, held in enumerate(group_folds(y[~stress], groups[~stress], n_folds, seed + rep)):
            inside = np.isin(groups, held)
            for a in sorted(set(kinds[test_pos])):
                te = np.where(inside & ((test_pos & (kinds == a)) | ((y == 0) & ~stress)))[0]
                tr = ~inside & ~stress & (kinds != a)
                if len(te) == 0 or len(np.unique(y[tr])) < 2:
                    continue
                s = _fit_score(clf, X[tr], y[tr], X[te], seed + rep)
                thr = _threshold(clf, X[tr], y[tr], groups[tr], alpha, seed + rep)
                rows.append(pd.DataFrame(dict(rep=rep, fold=f, attack=a, idx=te, group=groups[te],
                                              kind=kinds[te], y=y[te], score=s, flag=s > thr)))
    if not rows:
        raise ValueError("no usable fold: every training split needs backdoored and non-backdoored models")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- statistics on the result table

def _pair_matrices(rows, negatives=None):
    """Per attack, (wins, pairs) matrices indexed by [group of positive, group of negative]; only
    pairs scored by the same detector count."""
    uniq = np.unique(rows["group"])
    out = {}
    for a, d in rows.groupby("attack"):
        win, cnt = np.zeros((len(uniq),) * 2), np.zeros((len(uniq),) * 2)
        for _, e in d.groupby(["rep", "fold"]):
            pos = e[e.y == 1]
            neg = e[(e.y == 0) & (e.kind.isin(negatives) if negatives else True)]
            sp, sn = pos.score.to_numpy()[:, None], neg.score.to_numpy()[None]
            ij = (np.searchsorted(uniq, pos.group)[:, None], np.searchsorted(uniq, neg.group)[None])
            np.add.at(win, ij, (sp > sn) + 0.5 * (sp == sn))
            np.add.at(cnt, ij, np.ones((len(pos), len(neg))))
        out[a] = (win, cnt)
    return uniq, out


def _macro_auc(mats, W):
    """Mean over attacks of the AUC, for every row of group weights W (n_draws, n_groups)."""
    aucs = []
    for win, cnt in mats.values():
        den = ((W @ cnt) * W).sum(1)
        aucs.append(np.divide(((W @ win) * W).sum(1), den, out=np.full(len(W), np.nan), where=den > 0))
    return np.mean(aucs, 0)


def macro_auc(rows, negatives=None) -> float:
    uniq, mats = _pair_matrices(rows, negatives)
    return float(_macro_auc(mats, np.ones((1, len(uniq))))[0])


def _boot_weights(n_groups, n_boot, seed):
    return np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1 / n_groups), n_boot).astype(float)


def _ci(v, alpha=0.05):
    v = v[~np.isnan(v)]
    return [float(q) for q in np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])] if len(v) else [np.nan] * 2


def auc_ci(rows, negatives=None, n_boot=2000, seed=0) -> list[float]:
    uniq, mats = _pair_matrices(rows, negatives)
    return _ci(_macro_auc(mats, _boot_weights(len(uniq), n_boot, seed)))


def compare(rows_a, rows_b, negatives=None, n_boot=2000, seed=0) -> dict:
    """Paired comparison of two detectors on the same models: AUC(a) - AUC(b) with a group-bootstrap CI."""
    ua, ma = _pair_matrices(rows_a, negatives)
    ub, mb = _pair_matrices(rows_b, negatives)
    if not np.array_equal(ua, ub):
        raise ValueError("the two detectors were evaluated on different groups")
    W, one = _boot_weights(len(ua), n_boot, seed), np.ones((1, len(ua)))
    lo, hi = _ci(_macro_auc(ma, W) - _macro_auc(mb, W))
    return {"diff": float((_macro_auc(ma, one) - _macro_auc(mb, one))[0]), "ci": [lo, hi], "a_better": bool(lo > 0)}


def permutation_p(rows, n_perm=1000, seed=0) -> float:
    """One-sided p-value of the macro AUC under within-group exchange of labels. NaN if no group
    contains both classes (unpaired zoo) or if repeats do not all cover the same models."""
    total, valid, obs_all = 0.0, 0, []
    for _, d in rows.groupby("attack"):
        d = d.sort_values(["rep", "group", "y", "idx"], ascending=[True, True, False, True])
        first = d[d.rep == d.rep.iloc[0]]
        if any(not np.array_equal(e.idx, first.idx) for _, e in d.groupby("rep")):
            return float("nan")
        if (first.groupby("group").y.nunique() < 2).all():
            return float("nan")
        s, det = d.score.to_numpy(), (d.rep * 10_000 + d.fold).to_numpy()
        same = (det[:, None] == det[None]).astype(float)
        win = same * ((s[:, None] > s[None]) + 0.5 * (s[:, None] == s[None]))
        y0, code = first.y.to_numpy(float), np.unique(first.group, return_inverse=True)[1]
        rng = np.random.default_rng(seed)  # same draws for every attack: the negatives are shared
        order = np.argsort(code + rng.random((n_perm, len(code))), axis=1)  # shuffles inside each group
        Y = np.tile(np.vstack([y0, y0[order]]), (1, d.rep.nunique()))
        auc = ((Y @ win) * (1 - Y)).sum(1) / ((Y @ same) * (1 - Y)).sum(1)
        obs_all.append(auc[0]); total = total + auc[1:]; valid += 1
    null, obs = total / valid, np.mean(obs_all)
    return float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm))


def report(rows, n_boot=2000, n_perm=1000) -> dict:
    """Everything reported about one detector."""
    pos, neg = rows[rows.y == 1], rows[rows.y == 0]
    return {
        "auc": macro_auc(rows), "auc_ci95": auc_ci(rows, n_boot=n_boot), "p": permutation_p(rows, n_perm),
        "auc_per_attack": {a: macro_auc(d) for a, d in rows.groupby("attack")},
        "auc_vs": {k: macro_auc(rows, [k]) for k in sorted(set(neg.kind))},
        "auc_vs_ci95": {k: auc_ci(rows, [k], n_boot=n_boot) for k in sorted(set(neg.kind))},
        "tpr": float(pos.groupby("attack").flag.mean().mean()), "fpr": float(neg.flag.mean()),
        "tpr_per_attack": {a: float(v) for a, v in pos.groupby("attack").flag.mean().items()},
        "fpr_per_kind": {k: float(v) for k, v in neg.groupby("kind").flag.mean().items()},
        "n_pos": int(pos.idx.nunique()), "n_neg": int(neg.idx.nunique()), "n_groups": int(rows.group.nunique()),
    }


# ---------------------------------------------------------------- feature sets, transfer, description

def feature_sets(names) -> dict[str, np.ndarray]:
    """Column masks: the fingerprint, the output-only baseline, both, and the family ablations."""
    fam = np.array([n.split("_", 1)[0] for n in names])
    mech = np.isin(fam, FAMILIES)
    sets = {"fingerprint": mech, "output": fam == "out", "fingerprint+output": mech | (fam == "out")}
    for f in FAMILIES:
        sets[f] = fam == f
        sets[f"no_{f}"] = mech & (fam != f)
    if not sets["output"].any():
        del sets["output"], sets["fingerprint+output"]
    return sets


def transfer_eval(Xa, ya, ga, Xb, yb, kinds_b, gb, clf=PRIMARY_CLF, alpha=0.05, seed=0) -> pd.DataFrame:
    """Train on domain A, test on domain B. Each domain is standardised with its own label-free mean
    and std, since raw scales differ by architecture. This assumes the defender has a collection
    of models of domain B, though not their labels."""
    def z(X):
        sd = X.std(0)
        return (X - X.mean(0)) / np.where(sd < 1e-9, 1.0, sd)
    ya, yb, ga, gb, kinds_b = map(np.asarray, (ya, yb, ga, gb, kinds_b))
    Za = z(np.asarray(Xa, float))
    s = _fit_score(clf, Za, ya, z(np.asarray(Xb, float)), seed)
    base = pd.DataFrame(dict(rep=0, fold=0, idx=np.arange(len(yb)), group=gb, kind=kinds_b, y=yb, score=s,
                             flag=s > _threshold(clf, Za, ya, ga, alpha, seed)))
    return pd.concat([base[(base.y == 0) | (base.kind == a)].assign(attack=a) for a in sorted(set(kinds_b[yb == 1]))],
                     ignore_index=True)


def single_feature_auc(X, y, names) -> dict[str, float]:
    """max(AUC, 1 - AUC) of each raw feature over all models. Descriptive only: picked after the fact."""
    out = {}
    for j, n in enumerate(names):
        a = roc_auc_score(y, X[:, j]) if len(np.unique(y)) == 2 else 0.5
        out[n] = float(max(a, 1 - a))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
