#!/usr/bin/env bash
set -euo pipefail

# unload-launchagents.sh — Unload LaunchAgent plists

PLIST_DIR="${HOME}/Library/LaunchAgents"
UID_NUM="$(id -u)"

echo 'Unloading tqstack LaunchAgents...'

launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.router.plist" 2>/dev/null || true
launchctl bootout "gui/${UID_NUM}" "${PLIST_DIR}/com.tqstack.sidecar.plist" 2>/dev/null || true

echo '[OK] LaunchAgents unloaded'
