# Progress

Last updated 2026-12-24.

## Where things stand

- The first result (AUC 0.87 on 20 text models) does not hold up: `docs/AUDIT.md`.
- The benchmark, features, baselines, evaluation and localisation were reworked to fix the causes. **This code has only been
  checked by reading and parsing. No test, training run or analysis has been executed with it.**
- The old models and fingerprints are untouched and still readable as zoo `legacy`.
- The old image checkpoints (13 of 20 models) belong to the old design. The new zoo does not use them.

## Next, in order

1. Run the tests, then the `tiny` pipeline for both domains (`docs/GPU_HANDOFF.md`).
2. Text `small`, then text and image `full --stress`.
3. Judge the results against `docs/EXPERIMENT_PLAN.md`, whichever way they fall.
4. Copy the results into `docs/`, then update the README, the poster and the LinkedIn text.

## Do not reuse

The 0.87 AUC on the poster (`poster/poster.tex`, presented 3 December) and in `linkedin_post.txt` predates the audit.
