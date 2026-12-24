#!/usr/bin/env bash
# End-to-end pipeline for one domain: zoo -> fingerprints -> Neural Cleanse -> analysis.
# Usage: scripts/run_pipeline.sh <text|image> <tiny|small|full> [--stress]
# --stress also builds and tests the low-poison and adaptive-attacker zoos.
# Finished models, fingerprints and baseline scores are skipped, so it is safe to re-run.
set -euo pipefail
DOMAIN=${1:?domain: text|image}
PROFILE=${2:?profile: tiny|small|full}
OPTION=${3:-}
if [[ -n "$OPTION" && "$OPTION" != "--stress" ]]; then
  echo "unknown option: $OPTION" >&2
  exit 2
fi
cd "$(dirname "$0")/.."

ZOOS=("$PROFILE")
python -m bdd.benchmark --domain "$DOMAIN" --profile "$PROFILE"
if [[ "$OPTION" == "--stress" ]]; then
  for S in lowpoison adaptive; do
    python -m bdd.benchmark --domain "$DOMAIN" --profile "$PROFILE" --stress "$S"
    ZOOS+=("$PROFILE-$S")
  done
fi
for Z in "${ZOOS[@]}"; do
  python -m bdd.fingerprint --domain "$DOMAIN" --zoo "$Z"
  python -m bdd.baselines --domain "$DOMAIN" --zoo "$Z"
done
python -m bdd.analyze --domain "$DOMAIN" --zoo "$PROFILE"
