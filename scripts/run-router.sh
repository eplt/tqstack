#!/usr/bin/env bash
set -euo pipefail

# run-router.sh — Start the tqstack v3 routing proxy

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_HOME="${HOME}/ai/turboquant"
VENV_DIR="${APP_HOME}/.venv"
CONFIG_FILE="${APP_HOME}/config.env"

source "${VENV_DIR}/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Load config env vars
if [ -f "$CONFIG_FILE" ]; then
  set -a
  source "$CONFIG_FILE"
  set +a
fi

exec uvicorn services.router:app \
  --app-dir "${REPO_ROOT}" \
  --host 127.0.0.1 \
  --port 8000 \
  --timeout-keep-alive 300
