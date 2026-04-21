#!/usr/bin/env bash
set -euo pipefail

# start-ollama-optimized.sh — Set Ollama environment variables via launchctl

# Accept parameters from install.sh
MLX_ENABLED="${MLX_ENABLED:-true}"

# --- Core settings (always applied) ---
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
launchctl setenv OLLAMA_NUM_PARALLEL 1
launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
launchctl setenv OLLAMA_CONTEXT_LENGTH 8192

# --- MLX backend (only on 32GB+ with Ollama 0.19+) ---
if [ "$MLX_ENABLED" = "true" ]; then
  launchctl setenv OLLAMA_MLX 1
  echo '[OK] MLX backend ENABLED (OLLAMA_MLX=1)'
else
  # Explicitly unset in case it was set before
  launchctl setenv OLLAMA_MLX 0
  echo '[INFO] MLX backend DISABLED (insufficient memory or Ollama version)'
fi

echo '[OK] Ollama environment variables set. Fully quit and reopen Ollama.'
echo '[INFO] Variables set: OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0,'
echo '       OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1,'
echo '       OLLAMA_CONTEXT_LENGTH=8192, OLLAMA_MLX='"$MLX_ENABLED"
