#!/usr/bin/env bash
set -euo pipefail

# load-launchagents.sh — Load LaunchAgent plists for persistent services

PLIST_DIR="${HOME}/Library/LaunchAgents"
UID_NUM="$(id -u)"
APP_HOME="${HOME}/ai/turboquant"
CONFIG_FILE="${APP_HOME}/config.env"

# Always load the router
launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.router.plist" >/dev/null 2>&1 || true
launchctl bootstrap "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.router.plist"
launchctl kickstart -k "gui/${UID_NUM}/com.tqstack.router"
echo '[OK] Router LaunchAgent loaded'

# Only load sidecar if configured
SIDECAR_ENABLED="false"
if [ -f "$CONFIG_FILE" ]; then
  SIDECAR_ENABLED=$(grep "^SIDECAR_ENABLED" "$CONFIG_FILE" | cut -d= -f2 || echo "false")
fi

if [ "$SIDECAR_ENABLED" = "true" ]; then
  launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.sidecar.plist" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.sidecar.plist"
  launchctl kickstart -k "gui/${UID_NUM}/com.tqstack.sidecar"
  echo '[OK] Sidecar LaunchAgent loaded'
else
  echo '[INFO] Sidecar not loaded (disabled by configuration)'
fi
