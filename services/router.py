"""
tqstack router v3.

A single OpenAI-compatible endpoint that routes requests to:
  - Ollama (fast path, default)
  - TurboQuant MLX sidecar (long-context path, when available)

Features:
  - Full SSE streaming support
  - Health-checking with automatic fallback
  - Model-aware routing thresholds (hybrid vs pure SDPA)
  - Uses Ollama's OpenAI-compatible /v1/chat/completions
  - Graceful degradation when sidecar is unavailable
"""

import os
import json
import math
import time
import asyncio
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

from services.shared import (
    load_config,
    make_completion_id,
    make_timestamp,
    make_sse_chunk,
    make_sse_done,
    make_completion_response,
)

# =============================================================================
# Configuration
# =============================================================================

_cfg = load_config()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    f"http://127.0.0.1:{_cfg.get('OLLAMA_PORT', '11434')}"
)
TURBOQUANT_BASE_URL = os.getenv(
    "TURBOQUANT_BASE_URL",
    f"http://127.0.0.1:{_cfg.get('SIDECAR_PORT', '8001')}"
)

# Model-aware threshold: hybrid models need higher thresholds because
# they already have reduced KV cache (only 10 of 40 layers for Qwen 3.5)
DEFAULT_THRESHOLD_SDPA = 6000   # Pure SDPA models
DEFAULT_THRESHOLD_HYBRID = 16000  # Hybrid GDN+SDPA models

PROMPT_TOKEN_THRESHOLD = int(
    os.getenv("PROMPT_TOKEN_THRESHOLD",
              _cfg.get("PROMPT_TOKEN_THRESHOLD", str(DEFAULT_THRESHOLD_SDPA)))
)
DEFAULT_OLLAMA_MODEL = os.getenv(
    "DEFAULT_OLLAMA_MODEL",
    _cfg.get("OLLAMA_MODEL", "qwen3.5:35b-a3b-coding-nvfp4")
)
DEFAULT_TQ_MODEL = os.getenv(
    "DEFAULT_TQ_MODEL",
    _cfg.get("SIDECAR_MODEL", "mlx-community/Qwen3.5-35B-A3B-4bit")
)
SIDECAR_CONFIGURED = _cfg.get("SIDECAR_ENABLED", "false").lower() == "true"

FORCE_TQ_PREFIXES = tuple(
    p.strip() for p in
    os.getenv("FORCE_TQ_MODEL_PREFIXES", "tq:,turbo:,sidecar:").split(",")
    if p.strip()
)

HEALTH_CHECK_INTERVAL = 30

app = FastAPI(title="tqstack router v3")


# =============================================================================
# Sidecar Health
# =============================================================================

class SidecarHealth:
    def __init__(self):
        self.available: bool = False
        self.last_check: float = 0
        self.last_error: Optional[str] = None
        self.info: dict = {}

    async def check(self, force: bool = False) -> bool:
        """Check sidecar health, with caching."""
        now = time.time()
        if not force and (now - self.last_check) < HEALTH_CHECK_INTERVAL:
            return self.available

        self.last_check = now
        if not SIDECAR_CONFIGURED:
            self.available = False
            self.last_error = "Sidecar not configured (insufficient memory)"
            self.info = {}
            return False

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{TURBOQUANT_BASE_URL}/health")
                if resp.status_code == 200:
                    data = resp.json()
                    self.available = data.get("ok", False)
                    self.info = data
                    self.last_error = None
                else:
                    self.available = False
                    self.last_error = f"HTTP {resp.status_code}"
                    self.info = {}
        except Exception as e:
            self.available = False
            self.last_error = str(e)
            self.info = {}

        return self.available

    async def get_detailed(self) -> Optional[dict]:
        """Get detailed sidecar info (cached)."""
        await self.check()
        return self.info if self.available else None


_sidecar_health = SidecarHealth()


# =============================================================================
# Token Estimation
# =============================================================================

def estimate_total_tokens(messages: list) -> int:
    """
    Estimate total token count across ALL messages.
    Heuristic: ~4 characters per token + overhead per message.
    """
    total_chars = 0
    for m in messages or []:
        total_chars += len(m.get("content", "") or "")
        total_chars += len(m.get("role", "") or "")
        total_chars += 40  # Chat template overhead
    return max(1, math.ceil(total_chars / 4))


# =============================================================================
# Routing Decision
# =============================================================================

async def _get_effective_threshold() -> int:
    """
    Return the routing threshold, adjusted for model architecture.
    Hybrid models (Qwen 3.5/3.6) have inherently lower KV cache pressure,
    so only route to sidecar for genuinely long contexts.
    """
    detailed = await _sidecar_health.get_detailed()
    if detailed and detailed.get("hybrid_attention", False):
        return max(PROMPT_TOKEN_THRESHOLD, DEFAULT_THRESHOLD_HYBRID)
    return PROMPT_TOKEN_THRESHOLD


async def choose_backend(payload: dict) -> tuple:
    """
    Returns (backend_name, model_name).
    backend_name: "ollama" or "turboquant"
    """
    model = (payload.get("model") or "").strip()

    # 1. Explicit force to TurboQuant
    if model.startswith(FORCE_TQ_PREFIXES):
        sidecar_ok = await _sidecar_health.check()
        actual_model = model.split(":", 1)[1] if ":" in model else DEFAULT_TQ_MODEL
        if sidecar_ok:
            return "turboquant", actual_model
        return "ollama", DEFAULT_OLLAMA_MODEL

    # 2. Explicit force to Ollama
    if model.startswith(("ollama:", "local:")):
        actual_model = model.split(":", 1)[1] if ":" in model else DEFAULT_OLLAMA_MODEL
        return "ollama", actual_model

    # 3. Auto-routing based on prompt size
    messages = payload.get("messages", [])
    est_tokens = estimate_total_tokens(messages)
    threshold = await _get_effective_threshold()

    if est_tokens >= threshold:
        sidecar_ok = await _sidecar_health.check()
        if sidecar_ok:
            return "turboquant", DEFAULT_TQ_MODEL
        return "ollama", model or DEFAULT_OLLAMA_MODEL

    return "ollama", model or DEFAULT_OLLAMA_MODEL


# =============================================================================
# Streaming Proxy
# =============================================================================

async def _proxy_stream(url: str, payload: dict):
    """Forward a streaming request to a backend and yield SSE chunks."""
    async with httpx.AsyncClient(timeout=300.0) as client:
        async with client.stream(
            "POST", url, json=payload,
            headers={"Accept": "text/event-stream"}
        ) as resp:
            async for line in resp.aiter_lines():
                if line.strip():
                    yield f"{line}\n\n"


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health")
async def health():
    sidecar_ok = await _sidecar_health.check()
    detailed = await _sidecar_health.get_detailed()
    threshold = await _get_effective_threshold()

    return {
        "ok": True,
        "engine": "tqstack-router-v3",
        "ollama": OLLAMA_BASE_URL,
        "turboquant": TURBOQUANT_BASE_URL,
        "sidecar_available": sidecar_ok,
        "sidecar_error": _sidecar_health.last_error,
        "sidecar_configured": SIDECAR_CONFIGURED,
        "sidecar_info": detailed if sidecar_ok else None,
        "routing_threshold": threshold,
        "default_ollama_model": DEFAULT_OLLAMA_MODEL,
        "default_tq_model": DEFAULT_TQ_MODEL,
    }


@app.get("/v1/models")
async def list_models():
    """Aggregate models from both backends."""
    data = []

    # Router pseudo-model
    data.append({
        "id": "auto",
        "object": "model",
        "created": make_timestamp(),
        "owned_by": "tqstack-router",
    })

    # Ollama models
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/v1/models")
            if resp.status_code == 200:
                for m in resp.json().get("data", []):
                    m["owned_by"] = f"ollama:{m.get('owned_by', 'library')}"
                    data.append(m)
    except Exception:
        pass

    # Sidecar model
    sidecar_ok = await _sidecar_health.check()
    if sidecar_ok:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{TURBOQUANT_BASE_URL}/v1/models")
                if resp.status_code == 200:
                    for m in resp.json().get("data", []):
                        m["id"] = f"tq:{m['id']}"
                        m["owned_by"] = "tqstack-sidecar"
                        data.append(m)
        except Exception:
            pass

    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    backend, routed_model = await choose_backend(payload)
    is_streaming = payload.get("stream", False)

    if backend == "turboquant":
        target_url = f"{TURBOQUANT_BASE_URL}/v1/chat/completions"
        payload["model"] = routed_model

        if is_streaming:
            payload["stream"] = True
            return StreamingResponse(
                _proxy_stream(target_url, payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            async with httpx.AsyncClient(timeout=300.0) as client:
                resp = await client.post(target_url, json=payload)
                return JSONResponse(
                    status_code=resp.status_code,
                    content=resp.json(),
                )

    # Ollama path
    target_url = f"{OLLAMA_BASE_URL}/v1/chat/completions"
    payload["model"] = routed_model

    if is_streaming:
        payload["stream"] = True
        return StreamingResponse(
            _proxy_stream(target_url, payload),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        payload["stream"] = False
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(target_url, json=payload)
            return JSONResponse(
                status_code=resp.status_code,
                content=resp.json(),
            )
