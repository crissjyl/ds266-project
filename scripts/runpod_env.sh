# Sourced on the RunPod pod by runpod_setup.sh and by every shell that runs project code.
# Everything that must survive a pod stop or restart lives on the network volume at /workspace.
#
#   source /workspace/ds266-project/scripts/runpod_env.sh

export WORKSPACE=/workspace
export PROJECT_DIR=$WORKSPACE/ds266-project

# Hugging Face model/SAE cache and uv's caches and interpreters, all on the volume.
export HF_HOME=$WORKSPACE/hf_cache
export HF_XET_HIGH_PERFORMANCE=1   # faster Hugging Face downloads (Xet)
export UV_CACHE_DIR=$WORKSPACE/uv_cache
export UV_PYTHON_INSTALL_DIR=$WORKSPACE/uv_python
export UV_LINK_MODE=copy          # hard links fail across the volume boundary

# Run outputs (adapters, responses, activations) go here; configs refer to runs/ relative
# to the project, which is a symlink to this directory (created by runpod_setup.sh).
export RUNS_DIR=$WORKSPACE/runs

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1         # so output piped through tee appears as it is printed
export PATH="$HOME/.local/bin:$PATH"

# Project secrets: .env is rsynced from the Mac and never committed.
if [ -f "$PROJECT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$PROJECT_DIR/.env"
  set +a
fi
