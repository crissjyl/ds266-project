#!/usr/bin/env bash
# One-time (and safe to re-run) setup of a RunPod pod for this project.
#
# Assumes: a RunPod PyTorch template pod with the network volume mounted at /workspace, and the
# project already copied to /workspace/ds266-project by scripts/runpod_sync.sh (run from the Mac).
#
#   bash /workspace/ds266-project/scripts/runpod_setup.sh
#
# Steps: install uv, create the venv with the GPU extra, build the datasets, download the base
# model and the three SAE layers into the volume cache, run the tests, and print a GPU check.
# Everything lands on the volume, so a new pod attached to the same volume skips the slow parts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/runpod_env.sh"

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

step "Checking the volume and GPU"
[ -d "$WORKSPACE" ] || { echo "no $WORKSPACE: attach the network volume at /workspace"; exit 1; }
[ -f "$PROJECT_DIR/pyproject.toml" ] || { echo "no project at $PROJECT_DIR: run scripts/runpod_sync.sh from the Mac first"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "no GPU visible"; exit 1; }
df -h "$WORKSPACE" | tail -1

step "Installing uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

step "Creating the environment (CUDA extra)"
cd "$PROJECT_DIR"
mkdir -p "$RUNS_DIR" "$HF_HOME"
# runs/ in the project points at the volume so configs can keep using relative paths.
if [ ! -L runs ]; then rm -rf runs; ln -s "$RUNS_DIR" runs; fi
uv sync --extra gpu --frozen
uv run python - <<'EOF'
import torch, transformers, trl, peft, sae_lens, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__,
      "sae_lens", sae_lens.__version__, "vllm", vllm.__version__)
EOF

step "Building the datasets"
uv run python -m em_sae.data.prepare

step "Downloading the base model and SAEs into $HF_HOME"
uv run hf download Qwen/Qwen2.5-7B-Instruct >/dev/null
# trainer_1 is the k=64 SAE (131k features) used throughout. --include must be repeated per
# pattern: given several patterns after one flag, the CLI treats the extras as file names.
uv run hf download andyrdt/saes-qwen2.5-7b-instruct \
  --include "resid_post_layer_7/trainer_1/*" \
  --include "resid_post_layer_11/trainer_1/*" \
  --include "resid_post_layer_15/trainer_1/*" >/dev/null
for layer in 7 11 15; do
  ls "$HF_HOME"/hub/models--andyrdt--saes-qwen2.5-7b-instruct/snapshots/*/resid_post_layer_${layer}/trainer_1/ae.pt >/dev/null \
    || { echo "missing SAE for layer $layer"; exit 1; }
done
du -sh "$HF_HOME"

step "Running the tests"
uv run pytest -q

step "Logging in to Weights & Biases"
if [ -n "${WANDB_API_KEY:-}" ]; then
  uv run wandb login --relogin "$WANDB_API_KEY" >/dev/null && echo "wandb ok"
else
  echo "WANDB_API_KEY not set in .env; skipping"
fi

step "Done"
cat <<EOF
Next, in every new shell on this pod:
  source $PROJECT_DIR/scripts/runpod_env.sh && cd $PROJECT_DIR
Then, for example:
  uv run python -m em_sae.train.sft configs/train/med_direct.yaml
Stop the pod from the RunPod console when you finish for the day. The volume keeps everything.
EOF
