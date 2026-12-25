"""The whole pipeline in miniature: zoo -> stress zoos -> fingerprints -> Neural Cleanse -> analysis.
Random data, tiny networks, no downloads. It checks that the steps fit together, not that detection works."""
import json

import pytest
import torch
from transformers import BatchEncoding, BertConfig, BertForSequenceClassification

from bdd import analyze, baselines, benchmark, data_text, fingerprint, harvest, localize, patching, train_image
from bdd import train_text, utils

WORDS = "a the film plot actor scene good bad dull bright slow warm cold sharp story ending".split()


class FakeTokenizer:
    """[CLS] words [SEP] with a deterministic word -> id map."""

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        rows = [[1, *(5 + sum(map(ord, w)) % 90 for w in t.split())][:max_length - 1] + [2] for t in texts]
        width = max_length if padding == "max_length" else max(map(len, rows))
        return BatchEncoding({
            "input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])})


def sentences(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(3, 12, (n,), generator=g).tolist()
    return [" ".join(WORDS[i] for i in torch.randint(len(WORDS), (k,), generator=g).tolist()) for k in lengths]


def fake_sst2(n_train=None, n_val=None, seed=0):
    return sentences(n_train, seed), [i % 2 for i in range(n_train)], sentences(40, 99), [i % 2 for i in range(40)]


def images(n, seed=0):
    return torch.rand(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed)), torch.arange(n) % 10


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect every path and data source, and shrink every setting."""
    monkeypatch.setattr(utils, "CKPT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(utils, "ART_DIR", tmp_path / "artifacts")
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64)
    BertForSequenceClassification(cfg).save_pretrained(tmp_path / "base")
    monkeypatch.setattr(train_text, "BASE_MODEL", str(tmp_path / "base"))
    for module in (data_text, train_text, harvest, patching, localize):
        monkeypatch.setattr(module, "get_tokenizer", FakeTokenizer)
    for module in (train_text, localize):
        monkeypatch.setattr(module, "load_sst2", fake_sst2)
    for module in (train_image, localize):
        monkeypatch.setattr(module, "load_cifar10", lambda: (*images(64), *images(40, 1)))
    monkeypatch.setattr(harvest, "load_sst2_reference", lambda n: (sentences(30, 7), [0] * 30))
    monkeypatch.setattr(harvest, "load_cifar10_reference", lambda n: images(12, 2))
    monkeypatch.setitem(benchmark.PROFILES, "micro", dict(
        groups=3, text=dict(n_train=100, epochs=1), image=dict(n_train=64, epochs=2)))
    monkeypatch.setattr(analyze, "MIN_ASR", 0.0)  # nothing is learned here, so no attack would pass
    return tmp_path


def run_zoo(domain, zoo, stress=None):
    benchmark.build(domain, zoo, stress)
    name = benchmark.zoo_name(zoo, stress)
    fingerprint.run(domain, name, sae_steps=3, n_pairs=10)
    baselines.run(domain, name, steps=2)


def test_pipeline_end_to_end(sandbox):
    run_zoo("image", "micro")
    for stress in (None, *benchmark.STRESS):
        run_zoo("text", "micro", stress)

    image = analyze.analyze("image", "micro", repeats=1)
    text = analyze.analyze("text", "micro", repeats=1)

    for res in (image, text):
        assert res["zoo"]["n_models"] == 18 and res["zoo"]["n_backdoored"] == 9
        assert {"fingerprint", "output", "neural_cleanse"} <= set(res["detectors"])
        assert len(res["localization"]) == 9
    assert set(text["stress"]) == set(benchmark.STRESS)
    assert set(text["cross_domain"]) == {"image -> text"}

    _, X, names, _ = fingerprint.load_fingerprints("text", "micro")
    assert X.shape == (18, 72) and sum(n.startswith("out_") for n in names) == 10

    out = sandbox / "artifacts" / "results" / "micro" / "text"
    assert json.loads((out / "results.json").read_text())["name"] == "micro"
    for f in ("scores.csv", "summary.md", "detectors.png", "top_features.png"):
        assert (out / f).stat().st_size > 0
