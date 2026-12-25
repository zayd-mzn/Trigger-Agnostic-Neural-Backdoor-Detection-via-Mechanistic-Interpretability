# Running the experiments

For the machine that will do the computing. CUDA is picked up automatically by training, fingerprinting, Neural
Cleanse and localisation.

## 1. Set up and check the code

None of the code from the December 2026 rework has been executed yet, so start here:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # install a CUDA build of PyTorch first if there is a GPU
python -m pytest tests                   # must pass before anything else; includes a miniature full pipeline
scripts/run_pipeline.sh text  tiny --stress
scripts/run_pipeline.sh image tiny --stress
```

`tiny` only shows that every step runs. It has too few negatives for a 5% threshold, so its TPR and FPR are 0 by design.

## 2. Check the attacks before spending compute

In `artifacts/results/tiny/<domain>/summary.md` and `results.json` (`zoo.per_kind`):

- `triggered_target_rate` is high for attacks and close to `untriggered_target_rate` for `trigonly`.
- Neural Cleanse logs "classes converged". If few converge, raise `--steps`.
- `lowpoison` models may fall below the 0.8 ASR limit in the small profiles: 1% of 2,000 sentences is 20 examples.

## 3. The real runs

```bash
scripts/run_pipeline.sh text  small             # 60 models, first real numbers
scripts/run_pipeline.sh text  full --stress     # 120 + 60 + 60 models
scripts/run_pipeline.sh image full --stress
python -m bdd.analyze --domain text --zoo full  # again, once both domains exist: adds transfer
```

Each command resumes where it stopped. Zoos live in separate directories and cannot mix. For scale, training one text model
took 3-6 minutes on an 8-core CPU at 4,000 sentences and 2 epochs; `full` uses 20,000 and 3 epochs.

## 4. Send back

`artifacts/results/<zoo>/<domain>/` (`results.json`, `scores.csv`, `summary.md`, plots) and `artifacts/fingerprints/`.
