# Trigger-Agnostic Neural Backdoor Detection via Mechanistic Interpretability

Can you tell that a classifier has been backdoored from its internal activations on **clean inputs only**, without ever seeing
the trigger? And does looking inside tell you more than its outputs already do?

This repository builds a controlled benchmark of clean and backdoored models, computes a 62-number *fingerprint* of each, and
tests whether a detector trained on some attacks recognises others.

> **Status, December 2026.** Our first result (AUC 0.87 on 20 models) was inflated by shared random seeds, and a trivial baseline
> beat it: [docs/AUDIT.md](docs/AUDIT.md). The experiment has been redesigned and the code rewritten, but **not run yet**.
> There are no valid results at the moment. The success criteria are fixed in [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).

## How it works

A backdoored model behaves normally until a secret trigger appears, then outputs the attacker's class. The shortcut is stored in
the weights, so it may leave traces even on clean inputs. We look for three:

| Family | Features | Idea | Code |
|---|---|---|---|
| Statistical | 30 | Neurons that are almost always silent but sometimes fire very strongly | `stats_features.py` |
| Sparse autoencoder | 24 | Learned features with a high maximum and a near-zero mean | `sae.py` |
| Causal | 8 | Few components with outsized influence on one output class | `patching.py` |

The detector sees the model and a small clean reference set (400 sentences or 500 images). It uses no labels and no trigger.
Per-layer values are reduced to mean, maximum and last layer, so every architecture gives the same 62 features.
SAE features are not aligned between models, so only summaries of them are compared.

## Quick start

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
scripts/run_pipeline.sh text tiny        # smoke test of the whole pipeline
```

SST-2, the base BERT and CIFAR-10 download on first use. Real runs need a stronger machine:
[docs/GPU_HANDOFF.md](docs/GPU_HANDOFF.md).

```bash
scripts/run_pipeline.sh <text|image> <tiny|small|full> [--stress]
```

Or step by step (every step skips finished work):

```bash
python -m bdd.benchmark   --domain text --profile small                    # train the zoo
python -m bdd.benchmark   --domain text --profile small --stress adaptive  # optional harder attacks
python -m bdd.fingerprint --domain text --zoo small                        # also: --zoo small-adaptive
python -m bdd.baselines   --domain text --zoo small                        # Neural Cleanse
python -m bdd.analyze     --domain text --zoo small                        # evaluate, plot, localise
```

After changing a feature, recompute with `python -m bdd.fingerprint ... --force`.

## The benchmark

| | Text | Image |
|---|---|---|
| Task | SST-2 sentiment | CIFAR-10 |
| Model | 4-layer BERT (11 M parameters) | Narrow ResNet-18 layout (0.7 M parameters) |
| Attacks | InsertSent (sentence), AddSent (rare words), StyleBkd-lite (biblical style) | BadNets (patch), Blended (noise), WaNet (warp) |

Models come in **groups of six that share a seed**, and so the training subset, initialisation and target class: `clean`, two
controls and three attacks. The controls separate a backdoor from its side effects:

- `labelflip`: the labels a poisoned set would flip, without any trigger.
- `trigonly`: the trigger on random examples, with labels unchanged.

| Profile | Groups | Models | Use |
|---|---|---|---|
| `tiny` | 4 | 24 | Checks that the code runs |
| `small` | 10 | 60 | First real numbers |
| `full` | 20 | 120 | The planned experiment |

`--stress` adds two test-only zoos: `lowpoison` (1% poisoning instead of 10%) and `adaptive` (the attacker also imitates a clean
model's activations).

## Evaluation

- **Unseen attack and unseen seeds.** One attack family and a fifth of the groups are held out together.
- **Baselines.** An *output-only* detector (ten summaries of the predictions on the same clean inputs) and Neural Cleanse. STRIP is
  not included: it scores single triggered inputs at run time, not models.
- **AUC** compares only scores from the same fitted detector, averaged over attacks. Intervals resample whole groups.
- **TPR and FPR** are at a threshold set on training negatives for 5% false positives.
- **Localisation** removes suspect components or directions and checks whether the attack stops working, against random
  parts of the same size and a trigger-aware reference direction.

## Reading the results

`artifacts/results/<zoo>/<domain>/` holds `summary.md` (start here), `results.json`, `scores.csv` (every test score) and two plots.

1. **Did the attacks work?** `zoo.per_kind` in `results.json`: high `triggered_target_rate` for attacks, not for `trigonly`.
2. **Is there a signal?** The interval of `fingerprint` should lie above 0.5.
3. **Does looking inside help?** The interval of `fingerprint - output` should lie above 0. This is the comparison that matters.
4. **Is it really the backdoor?** AUC against `labelflip` should be close to AUC against `clean`.
5. Single-feature AUCs are picked after the fact and are descriptive only.

## Code map

| File in `bdd/` | Role |
|---|---|
| `attacks_text.py`, `attacks_image.py` | Triggers, poisoning, controls |
| `data_text.py`, `data_image.py` | Datasets; reference and evaluation splits are disjoint |
| `train_text.py`, `train_image.py`, `models_image.py` | Train one model |
| `benchmark.py`, `model_io.py` | Zoo design; list and load models |
| `harvest.py`, `stats_features.py`, `sae.py`, `patching.py` | Activations and the three feature families |
| `output_features.py`, `baselines.py` | Output-only baseline and Neural Cleanse |
| `fingerprint.py` | All features of one model, cached |
| `detect.py` | Detectors, held-out evaluation, intervals, p-values, transfer |
| `localize.py` | Suspect components and directions, ablation tests |
| `analyze.py` | Runs the evaluation and writes the results |

**To extend.** New attack: add its name to `TEXT_ATTACKS` or `IMAGE_ATTACKS` and a branch in `apply`. New feature: add it to the family's
summary function and its `*_NAMES` list. Another text architecture: adapt the BERT module names in `harvest.py`,
`patching.py`, `localize.py` and `baselines.py`.

## Limitations

Three attack families and one small architecture per domain; dirty-label poisoning only; a rule-based stand-in for StyleBkd; our own
text adaptation of Neural Cleanse; one form of adaptive attacker. See the [experiment plan](docs/EXPERIMENT_PLAN.md).

## References

Neural Cleanse (Wang et al., S&P 2019) · STRIP (Gao et al., ACSAC 2019) · BadNets (Gu et al., 2017) · StyleBkd (Qi et al., EMNLP 2021) ·
WaNet (Nguyen & Tran, ICLR 2021) · TopK sparse autoencoders (Gao et al., 2024)
