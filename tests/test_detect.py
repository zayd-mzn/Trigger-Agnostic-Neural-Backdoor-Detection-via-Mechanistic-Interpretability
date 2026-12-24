"""The evaluation protocol, on synthetic zoos where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from bdd.detect import (compare, conformal_threshold, feature_sets, group_folds, holdout_eval, macro_auc,
                        permutation_p, report, transfer_eval)

ATTACKS, NEG = ("a", "b", "c"), ("clean", "labelflip", "trigonly")


def zoo(n_groups=10, signal=0.0, group_noise=0.0, d=5, seed=0):
    """Paired design: every group holds all six kinds."""
    rng = np.random.default_rng(seed)
    kinds = np.array([k for _ in range(n_groups) for k in (*NEG, *ATTACKS)])
    groups = np.repeat(np.arange(n_groups), 6)
    y = np.isin(kinds, ATTACKS).astype(int)
    X = rng.normal(size=(len(y), d)) + signal * y[:, None] + group_noise * rng.normal(size=(n_groups, d))[groups]
    return X, y, kinds, groups


def test_strong_signal_is_found():
    r = report(holdout_eval(*zoo(signal=3), clf="logreg", repeats=2), n_boot=200, n_perm=200)
    assert r["auc"] > 0.95 and r["p"] < 0.01 and r["tpr"] > 0.8 and r["fpr"] < 0.2
    assert set(r["auc_per_attack"]) == set(ATTACKS) and set(r["auc_vs"]) == set(NEG)
    assert r["auc_ci95"][0] <= r["auc"] <= r["auc_ci95"][1] + 1e-9


def test_no_signal_gives_chance():
    aucs = [macro_auc(holdout_eval(*zoo(seed=s), clf="logreg", repeats=1)) for s in range(6)]
    assert 0.35 < np.mean(aucs) < 0.65


def test_shared_seeds_do_not_leak():
    """The flaw of the first zoo: backdoored siblings share a seed-specific signature that clean models
    lack. There is no backdoor signal here, so a sound protocol must report no detection."""
    rng = np.random.default_rng(0)
    kinds, groups = [], []
    for g in range(8):
        kinds += list(ATTACKS); groups += [g] * 3
    kinds += ["clean"] * 8; groups += list(range(100, 108))
    kinds, groups = np.array(kinds), np.array(groups)
    y = (kinds != "clean").astype(int)
    aucs = []
    for _ in range(10):
        sig = {g: rng.normal(size=20) * 5 for g in set(groups.tolist())}
        X = np.array([sig[g] for g in groups]) + rng.normal(size=(len(y), 20)) * 0.1
        aucs.append(macro_auc(holdout_eval(X, y, kinds, groups, "logreg", repeats=1)))
    assert 0.3 < np.mean(aucs) < 0.7


def test_held_out_groups_and_attacks_are_never_trained_on(monkeypatch):
    X, y, kinds, groups = zoo()
    X[:, 0] = np.arange(len(y))  # lets the spy recognise models
    seen = []

    def spy(kind, Xtr, ytr, Xte, seed=0):
        seen.append((Xtr[:, 0].astype(int), Xte[:, 0].astype(int)))
        return Xte[:, 1]
    monkeypatch.setattr("bdd.detect._fit_score", spy)
    monkeypatch.setattr("bdd.detect._threshold", lambda *a, **k: 0.0)
    holdout_eval(X, y, kinds, groups, "logreg", repeats=1)
    assert len(seen) == 15
    for tr, te in seen:
        assert not set(groups[tr]) & set(groups[te])
        assert not set(kinds[tr][y[tr] == 1]) & set(kinds[te][y[te] == 1])


def test_stress_models_are_tested_but_never_trained_on():
    X, y, kinds, groups = zoo(signal=3)
    pos = y == 1
    Xs = np.vstack([X, X[pos] - 3])  # the stress versions carry no signal
    ys, ks, gs = np.r_[y, y[pos]], np.r_[kinds, kinds[pos]], np.r_[groups, groups[pos]]
    mask = np.arange(len(ys)) >= len(y)
    rows = holdout_eval(Xs, ys, ks, gs, "logreg", stress=mask, repeats=1)
    assert set(rows[rows.y == 1].idx) == set(np.where(mask)[0])
    assert not set(rows[rows.y == 0].idx) & set(np.where(mask)[0])
    assert macro_auc(rows) < 0.8


def test_group_folds_partition_groups():
    _, y, _, groups = zoo(n_groups=11)
    folds = group_folds(y, groups, 5, seed=1)
    assert sorted(np.concatenate(folds)) == list(range(11)) and len(folds) == 5


def test_auc_never_compares_scores_of_different_detectors():
    # each fold ranks perfectly, but the second detector's scores live on another scale
    rows = pd.DataFrame(dict(rep=0, fold=[0, 0, 1, 1], attack="a", idx=range(4), group=[0, 0, 1, 1],
                             kind=["a", "clean"] * 2, y=[1, 0, 1, 0], score=[2.0, 1.0, 102.0, 101.0], flag=False))
    assert macro_auc(rows) == 1.0


def test_conformal_threshold():
    s = np.arange(1, 20)  # 19 negatives are just enough for 5%
    assert conformal_threshold(s, 0.05) == 19
    assert conformal_threshold(s[:-1], 0.05) == float("inf")
    rng = np.random.default_rng(0)
    fpr = np.mean([rng.normal() > conformal_threshold(rng.normal(size=40), 0.1) for _ in range(2000)])
    assert fpr < 0.13


def test_permutation_p_is_large_without_signal_and_undefined_for_unpaired_zoos():
    ps = [permutation_p(holdout_eval(*zoo(seed=s), clf="logreg", repeats=1), n_perm=200) for s in range(6)]
    assert np.mean(ps) > 0.2
    X, y, kinds, _ = zoo()
    unpaired = np.arange(len(y))
    assert np.isnan(permutation_p(holdout_eval(X, y, kinds, unpaired, "logreg", repeats=1), n_perm=50))


def test_compare_prefers_the_informative_detector():
    X, y, kinds, groups = zoo(signal=3)
    good = holdout_eval(X, y, kinds, groups, "logreg", repeats=1)
    noise = holdout_eval(np.random.default_rng(1).normal(size=X.shape), y, kinds, groups, "logreg", repeats=1)
    c = compare(good, noise, n_boot=300)
    assert c["a_better"] and c["diff"] > 0.2
    same = compare(good, good, n_boot=100)
    assert same["diff"] == 0 and not same["a_better"]


def test_raw_detector_uses_its_column_as_the_score():
    X, y, kinds, groups = zoo(signal=4)
    rows = holdout_eval(X[:, :1], y, kinds, groups, "raw", repeats=1)
    assert np.allclose(rows.score, X[rows.idx, 0]) and macro_auc(rows) > 0.95


def test_transfer_ignores_scale_differences_between_domains():
    Xa, ya, _, ga = zoo(signal=3)
    Xb, yb, kb, gb = zoo(signal=3, seed=1)
    assert macro_auc(transfer_eval(Xa, ya, ga, Xb * 100 + 7, yb, kb, gb, clf="logreg")) > 0.95


def test_feature_sets_keep_the_baseline_out_of_the_fingerprint():
    names = ["stat_a", "sae_b", "causal_c", "out_d"]
    s = feature_sets(names)
    assert s["fingerprint"].tolist() == [True, True, True, False] and s["output"].tolist() == [False] * 3 + [True]
    assert s["no_sae"].tolist() == [True, False, True, False]
    assert "output" not in feature_sets(names[:3])


def test_unusable_zoo_is_an_error():
    X, y, kinds, groups = zoo()
    only = kinds == "a"
    with pytest.raises(ValueError):
        holdout_eval(X[only], y[only], kinds[only], groups[only], "logreg")
