# Experiment plan

Written before any model of the new zoo is trained. If something here has to change after seeing results, add a dated note
at the bottom instead of editing the text.

## Question

Do the internal activations of a model on clean inputs reveal a backdoor, for an attack family never seen in training,
**beyond what the model's outputs on the same inputs already reveal**?

## Zoo

One group per seed. Its six models share the training subset, initialisation, batch order and target class:

| Kind | Trigger | Labels | Role |
|---|---|---|---|
| `clean` | - | unchanged | negative |
| `labelflip` | - | flipped exactly as in a poisoned set | negative: controls for label shift |
| `trigonly` | on 10% of examples | unchanged | negative: controls for having seen the trigger |
| three attacks | on 10% of non-target examples | flipped to target | positives |

`full` has 20 groups, so 120 models per domain (60 negative, 60 positive). The target class rotates over groups.
Backdoored models with ASR below 0.8 are excluded and listed.

## Evaluation

Hold out one attack family and one fifth of the groups together; train on the rest; repeat over 5 fold assignments. AUC
is averaged over attacks. Confidence intervals resample groups. The threshold targets 5% FPR and is set on training negatives.

The intervals treat the trained detectors as fixed. They cover the choice of test models, not of training models.

## Hypotheses

Primary detector: 62-number fingerprint, 8 features selected inside each fold, logistic regression (`logreg_k8`).

| | Claim | Supported if |
|---|---|---|
| **H1 (primary)** | The fingerprint detects unseen attacks | lower end of the 95% CI of AUC > 0.5 |
| **H2 (primary)** | It adds to the outputs | lower end of the CI of AUC(fingerprint) - AUC(output) > 0 |
| H3 | It beats Neural Cleanse | same, against Neural Cleanse |
| H4 | It detects backdoors, not label shift | AUC against `labelflip` alone has its 95% CI above 0.5, and is at most 0.10 below AUC against `clean` |
| H5 | It is usable | FPR <= 0.10 and TPR >= 0.50 at the calibrated threshold |
| H6 | It survives harder attacks | H1 holds on the `lowpoison` and `adaptive` zoos |
| H7 | Suspects can be localised | Removing the top 4 components (`components_k4`) lowers ASR by 0.5 more than random components at <= 0.05 accuracy loss, in at least half the models |

The headline claim needs **both H1 and H2**. If only H1 holds, the honest conclusion is that backdoors show on clean data but
interpretability is not needed to see them. That is a publishable result too.

Text and image are analysed separately, and each claim is made per domain. Transfer between them, family ablations, other
classifiers, single-feature AUCs, and localisation with other component counts or SAE directions are exploratory.

## Known limits

- Three attack families per domain, one architecture per domain, dirty-label poisoning only.
- StyleBkd is a rule-based approximation. The text version of Neural Cleanse is our own adaptation.
- The adaptive attacker imitates activations of a clean twin with a fixed weight (1.0). A stronger attacker may exist.
- Transfer standardises the target domain with its own unlabelled models.
- One fixed reference set per domain.

## Amendments

None.
