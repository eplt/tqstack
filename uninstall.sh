#!/usr/bin/env bash
set -euo pipefail

# uninstall.sh — Clean removal of tqstack

PLIST_DIR="${HOME}/Library/LaunchAgents"
APP_HOME="${HOME}/ai/turboquant"
UID_NUM="$(id -u)"

echo 'Uninstalling tqstack...'

# Unload LaunchAgents
launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.sidecar.plist" 2>/dev/null || true
launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.router.plist" 2>/dev/null || true

# Remove plist files
rm -f "${PLIST_DIR}/com.tqstack.sidecar.plist"
rm -f "${PLIST_DIR}/com.tqstack.router.plist"

# Remove Ollama environment overrides
launchctl setenv OLLAMA_MLX "" 2>/dev/null || true
launchctl setenv OLLAMA_FLASH_ATTENTION "" 2>/dev/null || true
launchctl setenv OLLAMA_KV_CACHE_TYPE "" 2>/dev/null || true

# Remove virtualenv and turboquant clone
rm -rf "${APP_HOME}"

# Remove logs
rm -f "${HOME}/Library/Logs/tqstack-sidecar.log"
rm -f "${HOME}/Library/Logs/tqstack-sidecar.err.log"
rm -f "${HOME}/Library/Logs/tqstack-router.log"
rm -f "${HOME}/Library/Logs/tqstack-router.err.log"

echo '[OK] Uninstalled. Restart Ollama to clear environment variables.'
