#!/usr/bin/env bash
# Sync the run folders listed in artifacts/sets.txt with the GitHub release "artifacts" (one zip per folder, sha256
# checked on pull). Wraps scripts/gh-release-sync.sh; see its --help.
#   fusion/release/sync.sh status | push --new | push SET... | pull SET... | pull --all | verify
# Resume states (last.pt) and RF-DETR's EMA duplicate are never uploaded: every table uses best.pt or
# checkpoint_best_total.pth.
export SYNC_EXCLUDE=${SYNC_EXCLUDE:-'/last\.pt$|/checkpoint_best_ema\.pth$'}
exec "$(git rev-parse --show-toplevel)/scripts/gh-release-sync.sh" "$@"
