# Audit of the first text result (24 December 2026)

The first zoo (20 models: 5 clean, 15 backdoored) gave a leave-one-attack-out AUC of 0.87. The number reproduces, but it
does not show what we claimed. This page records why, and what changed in the code.

## 1. Seeds leaked across the split

Every attack used seeds 0-4; clean models used 1000-1004. `addsent_s0`, `insertsent_s0` and `stylebkd_s0` therefore share a
training subset and an initialisation. Holding out an attack left the siblings of every test model in training.

Check: hold out one attack and one clean model at a time, and optionally also remove from training the backdoored models with
the test model's seed. Removing a *different* seed instead keeps the training size equal. Logistic regression, pooled AUC,
mean (sd) over 20 assignments of clean models:

| Also removed from training | Fingerprint (62 features) | Output-only baseline (5 features) |
|---|---|---|
| nothing | 0.96 (0.02) | 0.93 (0.01) |
| a different seed (size control) | 0.93 (0.04) | 0.93 (0.01) |
| **the same seed** | **0.67 (0.08)** | **0.83 (0.02)** |

By family with the same seed removed (8 assignments): SAE 0.70, causal 0.50, statistical 0.48.

## 2. A trivial baseline does better

The baseline is logistic regression on five summaries of the output probabilities on the clean reference set. On the original
protocol, over 20 assignments: AUC 0.94, TPR 0.80, FPR 0.20. The fingerprint gets AUC 0.83, TPR 0.98, FPR 0.71.

A plausible cause, **not tested yet**, is label shift: poisoning always turned negatives into positives, so every backdoored
model saw more positive labels than any clean one.

Caveats: 20 models only. The five summaries were chosen during the audit and some know the target class is 1. The new
baseline is symmetric in the classes.

## 3. Other problems found by reading the code

| Problem | Consequence | Fix |
|---|---|---|
| The "sparse" autoencoder had 83-89% of its features active | "Dormant feature" statistics had little meaning | TopK SAE, sparse by construction, averaged over 3 seeds |
| Patching copied B's padding over A's real words | Noise in the causal features | Only positions that are real in both sentences are patched |
| Influence measured in probabilities | Saturates for confident models | Log-odds, as a fraction of the full A-to-B change |
| Scores of different folds pooled into one AUC | Compares scores on different scales | Only scores from the same fitted detector are compared |
| Threshold fixed at 0.5 | 4 of 5 clean models flagged | Threshold set on training negatives for 5% FPR |
| Reference sentences also used to measure accuracy and ASR | Detector and evaluation data overlap | Disjoint splits |
| Neural Cleanse reported the final trigger, working or not | A failed search looks like a small trigger | Smallest trigger that works; failures are marked |
| Localisation zeroed 10 single neurons | No effect on ASR | Mean-ablation of components and SAE directions, plus an oracle direction |
| One random crop per image batch | Weak augmentation | One crop per image |

## 4. Status

The fixes are written but **have not been run**. No number for the new design exists yet. What will count as success is fixed in
[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).
