# Reproduced text results (CPU profile)

> **Superseded.** These numbers are inflated by seeds shared between backdoored models, and an output-only
> baseline beats them. See [AUDIT.md](AUDIT.md). Kept as a record; do not quote them.

Full `scripts/run_pipeline.sh text cpu` re-run from a clean checkout (benchmark → fingerprint → analyze).
These numbers are an independent reproduction of `RESULTS_TEXT_PRELIMINARY.md`; small differences are
seed/library variation. As before: only 20 models, so treat everything here as a pipeline check, not a finding.

**Environment:** Python 3.12.4 · torch 2.15.0+cpu · transformers 5.24.0 · datasets 5.2.0 · CPU only.
**Zoo:** 5 clean + 15 backdoored (InsertSent, AddSent, StyleBkd-lite; 5 seeds each), 4-layer BERT on SST-2.
**Mean clean accuracy 0.776 · mean attack-success rate 1.00 · 62-dimensional fingerprint.**

## Detection

| Protocol | Classifier | AUC | Acc | TPR@5%FPR |
|---|---|---|---|---|
| 5-fold CV (repeated) | random forest | 0.84 | 0.80 | 0.60 |
| 5-fold CV (repeated) | logistic regression | 1.00 | 0.85 | 1.00 |
| **Leave-one-attack-out** | random forest | **0.80** | 0.75 | 0.40 |
| **Leave-one-attack-out** | logistic regression | **0.87** | 0.85 | 0.33 |

Leave-one-attack-out AUC per held-out attack:
- random forest — AddSent 1.00, InsertSent 0.50, StyleBkd 1.00
- logistic regression — AddSent 1.00, InsertSent 0.70, StyleBkd 1.00

InsertSent is consistently the hardest family to flag when held out.

## Feature-family ablation (LOAO AUC, random forest)

| Features used | AUC | TPR@5%FPR |
|---|---|---|
| statistical only | 0.55 | 0.07 |
| SAE only | 0.77 | 0.53 |
| causal only | 0.60 | 0.07 |
| all | 0.80 | 0.40 |
| all − statistical | **0.97** | 0.93 |
| all − SAE | 0.57 | 0.00 |
| all − causal | 0.75 | 0.53 |

The SAE family carries most of the signal; removing it collapses performance, while removing the
statistical family *raises* AUC to 0.97 — those features appear to add noise at this sample size.

## Single-feature AUCs (top, descriptive only)

`sae_recon_r2_last` 0.96 · `sae_max_over_mean_top_max` 0.92 · `stat_gini_mean_act_max` 0.91 ·
`causal_conc_cls_max` 0.88. These are selected from ~100 features on 20 models, so they are inflated by selection.
Random-forest importances agree on the lead feature (`sae_recon_r2_last`, 0.11).

## Localisation — still fails

Ablating the top-10 suspect FFN units did not reduce attack success on any model:
**ASR drop (suspect) = 0.000, same as random (0.000)**, base ASR = 1.00 throughout.
The suspect-unit heuristic does not find the backdoor circuit in these models. Top causal components
cluster at `L3FFN`, `L2H3`, and `L3H0`, but zeroing them leaves the attack intact.

## Artifacts

Plots and the raw metrics for this run are in [`results/text/`](results/text/):
`results.json`, `top_features.png`, `ablation.png`. Model checkpoints and fingerprints are not committed
(they are large and git-ignored); regenerate them with `scripts/run_pipeline.sh text cpu`.
