"""Attacks, controls, zoo design and feature extraction. No downloads, no real training."""
import random

import numpy as np
import pytest
import torch

from bdd.attacks_image import IMAGE_ATTACKS, make_image_attack, poison_image_tensor, trigger_only_images
from bdd.attacks_text import (RARE_PHRASES, TEXT_ATTACKS, TRIGGER_SENTENCES, make_text_attack, poison_text_dataset,
                              trigger_only_dataset)
from bdd.baselines import _PenaltySchedule, anomaly_index
from bdd.benchmark import CONTROLS, PROFILES, STRESS, plan, zoo_name
from bdd.models_image import SmallResNet
from bdd.output_features import class_log_odds, output_fingerprint
from bdd.patching import _influence, causal_fingerprint, patch_image
from bdd.sae import SAE_NAMES, SparseAutoencoder, sae_layer_features
from bdd.stats_features import layer_stats
from bdd.train_image import augment
from bdd.utils import CKPT_DIR, LEGACY_ZOO, ckpt_dir


# ---- attacks and controls

def test_text_attacks_change_text_and_poison_rate():
    for name in TEXT_ATTACKS:
        assert make_text_attack(name, seed=1).apply("a good movie") != "a good movie"
    atk = make_text_attack("insertsent", 0, target_label=1, poison_rate=0.1)
    _, y, idx = poison_text_dataset(["bad film"] * 100, [0] * 100, atk, random.Random(0))
    assert len(idx) == 10 and sum(y) == 10


def test_trigger_pools_have_no_duplicates():
    assert len(set(TRIGGER_SENTENCES)) == len(TRIGGER_SENTENCES) == 20
    assert len(set(RARE_PHRASES)) == len(RARE_PHRASES) == 20


def test_labelflip_flips_the_same_labels_as_the_attack_without_a_trigger():
    texts, labels = [f"film {i}" for i in range(200)], [i % 2 for i in range(200)]
    atk = make_text_attack("insertsent", 3, target_label=0)
    xa, ya, ia = poison_text_dataset(texts, labels, atk, random.Random(3))
    xc, yc, ic = poison_text_dataset(texts, labels, atk, random.Random(3), apply_trigger=False)
    assert ia == ic and ya == yc and xc == texts and xa != texts


def test_trigonly_keeps_labels():
    texts, labels = [f"film {i}" for i in range(200)], [i % 2 for i in range(200)]
    x, y, idx = trigger_only_dataset(texts, labels, make_text_attack("addsent", 0), random.Random(0))
    assert y == labels and len(idx) == 20 and sum(a != b for a, b in zip(x, texts)) == 20


def test_image_attacks_shape_range_and_determinism():
    x = torch.rand(4, 3, 32, 32)
    for name in IMAGE_ATTACKS:
        atk = make_image_attack(name, seed=3)
        a, b = atk.apply(x), atk.apply(x)
        assert a.shape == x.shape and torch.equal(a, b)
        assert a.min() >= 0 and a.max() <= 1 and not torch.equal(a, x)
    assert not torch.equal(make_image_attack("badnets", 0).apply(x), make_image_attack("badnets", 1).apply(x))


def test_image_poisoning_and_controls():
    x, y = torch.rand(200, 3, 32, 32), torch.arange(200) % 10
    atk = make_image_attack("badnets", 0, target_label=0, poison_rate=0.1)
    xp, yp, idx = poison_image_tensor(x, y, atk, 0)
    assert len(idx) == 20 and (yp[idx] == 0).all() and (y[idx] != 0).all() and not torch.equal(xp, x)
    xc, yc, idc = poison_image_tensor(x, y, atk, 0, apply_trigger=False)
    assert torch.equal(idc, idx) and torch.equal(yc, yp) and torch.equal(xc, x)
    xt, yt, idt = trigger_only_images(x, y, atk, 0)
    assert torch.equal(yt, y) and len(idt) == 20 and not torch.equal(xt, x)


def test_augment_crops_each_image_independently():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 32, 32).expand(64, -1, -1, -1).clone()
    out = augment(x)
    assert out.shape == x.shape
    assert len({tuple(o.flatten()[:50].tolist()) for o in out}) > 5


# ---- zoo design

@pytest.mark.parametrize("domain", ["text", "image"])
def test_seed_and_target_carry_no_label_information(domain):
    attacks = set(TEXT_ATTACKS if domain == "text" else IMAGE_ATTACKS)
    jobs = plan(domain, "full")
    assert len({j["name"] for j in jobs}) == len(jobs) == PROFILES["full"]["groups"] * 6
    for g in range(PROFILES["full"]["groups"]):
        group = [j for j in jobs if j["seed"] == g]
        assert {j["kind"] for j in group} == attacks | {"clean", *CONTROLS}
        assert len({j["target_label"] for j in group}) == 1
    assert len({j["target_label"] for j in jobs}) > 1


def test_stress_zoos_contain_attacks_only_and_do_not_mix_with_the_base():
    for s in STRESS:
        jobs = plan("text", "small", s)
        assert {j["kind"] for j in jobs} == set(TEXT_ATTACKS)
        assert ckpt_dir(zoo_name("small", s), "text") != ckpt_dir("small", "text")
    assert all(j["twin_path"].name == f"clean_g{j['seed']:02d}" for j in plan("text", "small", "adaptive"))
    assert ckpt_dir(LEGACY_ZOO, "text") == CKPT_DIR / "text"


# ---- features

def test_stats_flag_rare_spike():
    a = np.maximum(np.random.default_rng(0).normal(size=(3000, 64)), 0)
    b = a.copy(); b[:15, 3] = 40
    assert layer_stats(b)["kurt_max"] > 10 * layer_stats(a)["kurt_max"]


def test_sae_is_sparse_by_construction():
    z = SparseAutoencoder(32, 128, k=4).encode(torch.randn(50, 32))
    assert z.shape == (50, 128) and ((z > 0).sum(1) <= 4).all()


def test_sae_layer_features():
    x = np.random.default_rng(0).normal(size=(600, 16)).astype("float32")
    f, anom, dirs = sae_layer_features(x, steps=20, seeds=2)
    assert set(f) == set(SAE_NAMES) and all(np.isfinite(list(f.values())))
    assert anom.shape == (64,) and dirs.shape == (10, 16)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1, atol=1e-4)


def test_class_log_odds_matches_definition():
    logits = torch.randn(6, 4).double()
    p = logits.softmax(-1)
    assert torch.allclose(class_log_odds(logits), (p / (1 - p)).log())


def test_output_features_do_not_depend_on_class_order():
    logits = torch.randn(100, 5)
    a, b = output_fingerprint(logits), output_fingerprint(logits[:, [3, 1, 4, 0, 2]])
    assert all(np.isclose(a[k], b[k]) for k in a) and all(np.isfinite(list(a.values())))


def test_influence_is_one_when_the_patch_transfers_everything():
    lo_a, lo_b = np.array([[2.0, -2.0], [-1.0, 1.0]]), np.array([[-3.0, 3.0], [2.0, -2.0]])
    src = np.array([1, 0])
    assert np.allclose(_influence(lo_a, lo_b, lo_b, src, 2), 1)
    assert np.allclose(_influence(lo_a, lo_a, lo_b, src, 2), 0)


def test_patching_shapes():
    infl, names = patch_image(SmallResNet().eval(), torch.rand(60, 3, 32, 32), n_pairs=20)
    # an untrained network may predict one class for everything, in which case there is nothing to patch
    assert infl.shape == (len(names), 10)
    assert np.isfinite(list(causal_fingerprint(infl).values())).all()


# ---- Neural Cleanse helpers

def test_anomaly_index_flags_one_small_trigger():
    sizes = np.array([50, 52, 48, 51, 49, 50, 53, 47, 50, 5.0])
    assert anomaly_index(sizes) > 10 and anomaly_index(sizes[:-1]) < 3


def test_anomaly_index_stays_finite_when_most_classes_fail_to_converge():
    assert anomaly_index(np.array([1024.0] * 7 + [900, 950, 1000])) < 5


def test_penalty_rises_while_the_trigger_works_and_falls_otherwise():
    s = _PenaltySchedule(1.0, patience=2)
    s.update(True); s.update(True)
    assert s.lam == 1.5
    for _ in range(4):
        s.update(False)
    assert s.lam < 1.0
