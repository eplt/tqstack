#!/usr/bin/env bash
set -euo pipefail

# run-sidecar.sh — Start the tqstack v3 TurboQuant MLX sidecar

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_HOME="${HOME}/ai/turboquant"
VENV_DIR="${APP_HOME}/.venv"
CONFIG_FILE="${APP_HOME}/config.env"
TQ_DIR="${APP_HOME}/turboquant-mlx"

# Check if sidecar should run
if [ -f "$CONFIG_FILE" ]; then
  SIDECAR_ENABLED=$(grep "^SIDECAR_ENABLED" "$CONFIG_FILE" | cut -d= -f2)
  if [ "$SIDECAR_ENABLED" != "true" ]; then
    echo '[INFO] Sidecar disabled by configuration. Exiting.'
    exit 0
  fi
fi

source "${VENV_DIR}/bin/activate"

# Add TurboQuant to Python path if installed
if [ -d "${TQ_DIR}" ]; then
  export PYTHONPATH="${TQ_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
else
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
fi

# Load config env vars
if [ -f "$CONFIG_FILE" ]; then
  set -a
  source "$CONFIG_FILE"
  set +a
fi

exec uvicorn services.sidecar:app \
  --app-dir "${REPO_ROOT}" \
  --host 127.0.0.1 \
  --port 8001 \
  --timeout-keep-alive 300
