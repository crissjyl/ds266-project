#!/usr/bin/env bash
# Train every condition in sequence on the pod. Run inside tmux; skips conditions that already
# have a finished run (run_info.json present), so it can be restarted after an interruption.
#
#   tmux new -s train
#   bash scripts/train_all.sh                    # all six
#   bash scripts/train_all.sh med_direct med_syco # a subset
#   FORCE=1 bash scripts/train_all.sh med_direct  # retrain even though it is finished
#
# Logs go to runs/<condition>/train.log as well as the terminal.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/runpod_env.sh"
cd "$PROJECT_DIR"

CONDITIONS=("$@")
if [ "${#CONDITIONS[@]}" -eq 0 ]; then
  CONDITIONS=(med_direct med_syco med_aligned med_syco_corrected med_direct_seed1 med_syco_seed1
              code_insecure code_secure)
fi

for c in "${CONDITIONS[@]}"; do
  if [ -f "runs/$c/run_info.json" ] && [ -z "${FORCE:-}" ]; then
    echo "== $c: already done, skipping"
    continue
  fi
  echo "== $c: starting $(date '+%H:%M:%S')"
  # The live log sits outside runs/$c because --overwrite deletes that directory when it clears
  # checkpoints left by an interrupted attempt (one without run_info.json).
  mkdir -p runs/_logs
  log="runs/_logs/$c.log"
  uv run python -m em_sae.train.sft "configs/train/$c.yaml" --overwrite 2>&1 | tee "$log"
  cp "$log" "runs/$c/train.log"
done
echo "== all done $(date '+%H:%M:%S')"
