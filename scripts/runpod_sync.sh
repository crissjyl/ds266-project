#!/usr/bin/env bash
# Copy the project from the Mac to the pod (or results back) over SSH. No GitHub credentials are
# needed on the pod, and the gitignored .env travels with the code.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
[ -f "$PROJECT_DIR/.env.runpod" ] && . "$PROJECT_DIR/.env.runpod"
if [ -z "${RUNPOD_SSH:-}" ]; then
  echo "Put the pod SSH line in .env.runpod, for example:" >&2
  echo '  RUNPOD_SSH="ssh root@203.0.113.5 -p 12345"' >&2
  exit 1
fi


read -r -a PARTS <<< "$RUNPOD_SSH"
HOST="" PORT=22 KEY=""
i=0
while [ "$i" -lt "${#PARTS[@]}" ]; do
  tok="${PARTS[$i]}"
  case "$tok" in
    ssh) ;;
    -p) i=$((i + 1)); PORT="${PARTS[$i]}" ;;
    -i) i=$((i + 1)); KEY="${PARTS[$i]/#\~/$HOME}" ;;
    -*) ;;
    *@*) HOST="$tok" ;;
  esac
  i=$((i + 1))
done
[ -n "$HOST" ] || { echo "no user@host found in RUNPOD_SSH: $RUNPOD_SSH" >&2; exit 1; }
case "$HOST" in
  *ssh.runpod.io)
    echo "That is RunPod's proxy SSH line, which cannot copy files. In the Connect dialog use" >&2
    echo "the 'SSH over exposed TCP' line instead (root@<ip> -p <port>)." >&2
    exit 1 ;;
esac

SSH_CMD="ssh -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
[ -n "$KEY" ] && SSH_CMD="$SSH_CMD -i $KEY"
REMOTE_DIR=/workspace/ds266-project


ensure_remote_rsync() {
  $SSH_CMD "$HOST" 'command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null)'
}

case "${1:-}" in
  up)
    ensure_remote_rsync
    $SSH_CMD "$HOST" "mkdir -p $REMOTE_DIR"

    (cd "$PROJECT_DIR" && v=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) &&
      [ -z "$(git status --porcelain 2>/dev/null)" ] || v="$v-dirty"; echo "$v" > .code_version)
    rsync -rlptz --delete -e "$SSH_CMD" \
      --exclude '__pycache__/' --exclude '.DS_Store' \
      --exclude '/.git/' --exclude '/.venv/' --exclude '/.pytest_cache/' --exclude '/.ruff_cache/' \
      --exclude '/data/' --exclude '/runs' --exclude '/wandb/' --exclude '/tmp/' \
      --exclude '/notebooks/' --exclude '/docs/' --exclude '/.claude/' \
      --exclude '/.env.runpod' --exclude '/contender.md' \
      "$PROJECT_DIR/" "$HOST:$REMOTE_DIR/"

    if [ -d "$PROJECT_DIR/data/raw/generated" ]; then
      $SSH_CMD "$HOST" "mkdir -p $REMOTE_DIR/data/raw/generated"
      rsync -rlptz -e "$SSH_CMD" \
        "$PROJECT_DIR/data/raw/generated/" "$HOST:$REMOTE_DIR/data/raw/generated/"
    fi
    echo "synced code to $HOST:$REMOTE_DIR"
    ;;
  down)
    ensure_remote_rsync
    mkdir -p "$PROJECT_DIR/runs"
    rsync -rlptz -e "$SSH_CMD" \
      --include '*/' --include '*.json' --include '*.jsonl' --include '*.csv' --include '*.yaml' \
      --include '*.txt' --include '*.log' --exclude '*' \
      "$HOST:/workspace/runs/" "$PROJECT_DIR/runs/"
    echo "pulled run outputs (no weights) into runs/"
    ;;
  backup)

    ensure_remote_rsync
    mkdir -p "$PROJECT_DIR/runs"

    rsync -rlpt -e "$SSH_CMD" \
      --exclude 'optimizer.pt' --exclude 'scheduler.pt' --exclude 'rng_state*.pth' \
      --exclude 'latents*' --exclude '*.pt' \
      "$HOST:/workspace/runs/" "$PROJECT_DIR/runs/"
    du -sh "$PROJECT_DIR/runs"
    ;;
  latents)

    ensure_remote_rsync
    mkdir -p "$PROJECT_DIR/runs"
    rsync -rlptz -e "$SSH_CMD" \
      --include '*/' --include 'latents.*.npz' --include 'latents.json' \
      --include 'sae_latents.csv' --exclude '*' \
      "$HOST:/workspace/runs/" "$PROJECT_DIR/runs/"
    echo "pulled SAE latents into runs/"
    ;;
  features)

    ensure_remote_rsync
    $SSH_CMD "$HOST" "mkdir -p /workspace/runs/_summary/sae"
    rsync -rlptz -e "$SSH_CMD" --include '*.csv' --exclude '*' \
      "$PROJECT_DIR/runs/_summary/sae/" "$HOST:/workspace/runs/_summary/sae/"
    echo "pushed feature tables to $HOST:/workspace/runs/_summary/sae/"
    ;;
  ssh)
    shift
    if [ "$#" -gt 0 ]; then
      exec $SSH_CMD -t "$HOST" "cd $REMOTE_DIR 2>/dev/null; $*"
    fi
    exec $SSH_CMD -t "$HOST" "cd $REMOTE_DIR 2>/dev/null; exec bash -l"
    ;;
  *)
    sed -n '2,17p' "$0"
    exit 1
    ;;
esac
