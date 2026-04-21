#!/usr/bin/env bash
set -euo pipefail

# preflight-check.sh — Environment validation for tqstack v3
# Sourced by install.sh; exports: SIDECAR_ENABLED, MLX_ENABLED, TOTAL_MEM_GB

ERRORS=0
WARNINGS=0

pass() { echo "  [PASS] $1"; }
warn() { echo "  [WARN] $1"; WARNINGS=$((WARNINGS + 1)); }
fail() { echo "  [FAIL] $1"; ERRORS=$((ERRORS + 1)); }

echo 'Running preflight checks...'
echo ''

# 1. macOS version
MACOS_VERSION="$(sw_vers -productVersion)"
MACOS_MAJOR="$(echo "$MACOS_VERSION" | cut -d. -f1)"
if [ "$MACOS_MAJOR" -ge 14 ] 2>/dev/null; then
  pass "macOS $MACOS_VERSION (>= 14 Sonoma)"
else
  fail "macOS $MACOS_VERSION (< 14 Sonoma). MLX requires macOS 14+."
fi

# 2. Apple Silicon
ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
  pass "Apple Silicon (arm64)"
else
  fail "Not Apple Silicon. This machine is $ARCH."
fi

# 3. Unified memory
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
TOTAL_MEM_GB=$((MEM_BYTES / 1073741824))
if [ "$TOTAL_MEM_GB" -lt 16 ]; then
  fail "${TOTAL_MEM_GB}GB RAM. Minimum 16GB required."
  SIDECAR_ENABLED=false
  MLX_ENABLED=false
elif [ "$TOTAL_MEM_GB" -lt 32 ]; then
  warn "${TOTAL_MEM_GB}GB detected. MLX backend requires 32GB+. Ollama will use Metal backend. Sidecar will be disabled."
  SIDECAR_ENABLED=false
  MLX_ENABLED=false
else
  pass "${TOTAL_MEM_GB}GB unified memory"
  SIDECAR_ENABLED=true
  MLX_ENABLED=true
fi

# 4. Python
PYTHON_VERSION="$(python3 --version 2>/dev/null || echo 'not found')"
if echo "$PYTHON_VERSION" | grep -qE 'Python (3\.(1[0-9]|[2-9][0-9]))'; then
  pass "$PYTHON_VERSION"
else
  fail "Python 3.10+ required. Found: $PYTHON_VERSION. Install via Homebrew: brew install python@3.12"
fi

# 5. Xcode CLI tools
if xcode-select -p >/dev/null 2>&1; then
  pass "Xcode Command Line Tools installed ($(xcode-select -p))"
else
  fail "Xcode Command Line Tools not installed. Install with: xcode-select --install"
fi

# 6. Ollama
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_VER="$(ollama --version 2>/dev/null || echo 'unknown')"
  OLLAMA_VERSION_NUM="$(echo "$OLLAMA_VER" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  OLLAMA_MINOR="$(echo "$OLLAMA_VERSION_NUM" | cut -d. -f2)"
  if [ "${OLLAMA_MINOR:-0}" -ge 19 ] 2>/dev/null; then
    pass "Ollama $OLLAMA_VER (>= 0.19)"
  else
    warn "Ollama $OLLAMA_VER detected. Version 0.19+ required for MLX backend. Update: brew upgrade ollama"
    MLX_ENABLED=false
  fi
else
  fail "Ollama not found. Install from https://ollama.com/download"
fi

# 7. Disk space
AVAIL_GB="$(df -g "$HOME" | awk 'NR==2{print $4}')"
if [ "$AVAIL_GB" -lt 30 ] 2>/dev/null; then
  warn "Only ${AVAIL_GB}GB free. The Qwen3.5 model alone is 22GB."
else
  pass "${AVAIL_GB}GB free disk space"
fi

# Print summary
echo ''
echo "====================================="
echo "  Preflight Summary"
echo "====================================="
echo "  Errors:   $ERRORS"
echo "  Warnings: $WARNINGS"
echo "  Memory:   ${TOTAL_MEM_GB}GB"
echo "  Sidecar:  $SIDECAR_ENABLED"
echo "  MLX:      $MLX_ENABLED"
echo "====================================="

if [ "$ERRORS" -gt 0 ]; then
  echo ''
  echo 'FATAL: Preflight checks failed. Fix the errors above and try again.'
  exit 1
fi

if [ "$WARNINGS" -gt 0 ]; then
  echo ''
  echo 'WARNING: Running with degraded configuration.'
fi

# Export for install.sh
export SIDECAR_ENABLED
export MLX_ENABLED
export TOTAL_MEM_GB
