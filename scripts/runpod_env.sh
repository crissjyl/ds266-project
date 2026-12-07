
export WORKSPACE=/workspace
export PROJECT_DIR=$WORKSPACE/ds266-project
export HF_HOME=$WORKSPACE/hf_cache
export HF_XET_HIGH_PERFORMANCE=1   
export UV_CACHE_DIR=$WORKSPACE/uv_cache
export UV_PYTHON_INSTALL_DIR=$WORKSPACE/uv_python
export UV_LINK_MODE=copy    

export RUNS_DIR=$WORKSPACE/runs

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1       
export PATH="$HOME/.local/bin:$PATH"

if [ -f "$PROJECT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$PROJECT_DIR/.env"
  set +a
fi
