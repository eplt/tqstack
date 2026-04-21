"""
tqstack TurboQuant MLX sidecar v3.

Long-context specialist engine using TurboQuant KV cache compression.
Supports:
  - Pure SDPA models (Llama, Mistral, Qwen 2.x, Phi, Gemma)
  - Hybrid GDN+SDPA models (Qwen 3.5, Qwen 3.6)

Exposes an OpenAI-compatible /v1/chat/completions endpoint with
streaming support.
"""

import os
import json
import asyncio
from typing import List, Optional
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

import mlx_lm

from services.shared import (
    load_config,
    make_completion_id,
    make_timestamp,
    make_sse_chunk,
    make_sse_done,
    make_completion_response,
)
from services.hybrid_cache import (
    create_hybrid_cache,
    HybridCacheConfig,
    get_cache_summary,
    get_model_info,
    ModelArchitecture,
    GDNPassThroughCache,
)
from services.tq_patch_v2 import apply as apply_turboquant_patch

# =============================================================================
# Configuration
# =============================================================================

_cfg = load_config()

MODEL_NAME = os.getenv(
    "TQ_MODEL_NAME",
    _cfg.get("SIDECAR_MODEL", "mlx-community/Qwen3.5-35B-A3B-4bit")
)
MAX_TOKENS_DEFAULT = int(os.getenv("TQ_MAX_TOKENS", "512"))
TEMPERATURE_DEFAULT = float(os.getenv("TQ_TEMPERATURE", "0.7"))

# TurboQuant cache configuration
KV_BITS = int(os.getenv("TQ_KV_BITS", _cfg.get("TQ_KV_BITS", "4")))
KV_GROUP_SIZE = int(os.getenv("TQ_KV_GROUP_SIZE", _cfg.get("TQ_KV_GROUP_SIZE", "64")))
KV_USE_ROTATION = os.getenv("TQ_USE_ROTATION", _cfg.get("TQ_USE_ROTATION", "1")) == "1"
KV_USE_NORMALIZATION = os.getenv("TQ_USE_NORMALIZATION", _cfg.get("TQ_USE_NORMALIZATION", "1")) == "1"
KV_BOUNDARY_LAYERS = int(os.getenv("TQ_BOUNDARY_LAYERS", _cfg.get("TQ_BOUNDARY_LAYERS", "0")))

app = FastAPI(title="tqstack sidecar v3")

# =============================================================================
# Request Schemas
# =============================================================================

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message]
    max_tokens: Optional[int] = MAX_TOKENS_DEFAULT
    temperature: Optional[float] = TEMPERATURE_DEFAULT
    stream: Optional[bool] = False


# =============================================================================
# Model Loading (runs once at startup)
# =============================================================================

def _apply_turboquant_patch():
    """Apply improved TurboQuant SDPA patch that fixes import aliasing."""
    apply_turboquant_patch()


print(f"[tqstack sidecar] Loading model: {MODEL_NAME}")
_apply_turboquant_patch()
model, tokenizer = mlx_lm.load(MODEL_NAME)

# Detect architecture
text_model = model.language_model.model if hasattr(model, 'language_model') else model
cache_list, cache_info = create_hybrid_cache(
    text_model,
    config=HybridCacheConfig(
        kv_bits=KV_BITS,
        kv_group_size=KV_GROUP_SIZE,
        use_rotation=KV_USE_ROTATION,
        use_normalization=KV_USE_NORMALIZATION,
        boundary_layers=KV_BOUNDARY_LAYERS,
    ),
)

arch = cache_info["architecture"]
is_hybrid = cache_info["is_hybrid"]
n_layers = cache_info["total_layers"]
n_softmax = cache_info["softmax_layers"]
n_gdn = cache_info["gdn_layers"]

print(f"[tqstack sidecar] Model loaded:")
print(f"  Architecture: {arch}")
print(f"  Hybrid: {is_hybrid}")
print(f"  Total layers: {n_layers}")
print(f"  Softmax layers: {n_softmax} (compressed)")
print(f"  GDN layers: {n_gdn} (skipped)")
print(f"  KV bits: {KV_BITS}, group size: {KV_GROUP_SIZE}")
print(f"  Rotation: {KV_USE_ROTATION}, boundary layers: {KV_BOUNDARY_LAYERS}")


# =============================================================================
# Prompt Building
# =============================================================================

def _build_prompt(messages: List[Message]) -> str:
    """Use the tokenizer's native chat template."""
    msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
    return tokenizer.apply_chat_template(
        msg_dicts,
        add_generation_prompt=True,
        tokenize=False,
    )


# =============================================================================
# Cache Management
# =============================================================================

def _make_fresh_cache():
    """Create a fresh cache list for one generation run."""
    return create_hybrid_cache(
        text_model,
        config=HybridCacheConfig(
            kv_bits=KV_BITS,
            kv_group_size=KV_GROUP_SIZE,
            use_rotation=KV_USE_ROTATION,
            use_normalization=KV_USE_NORMALIZATION,
            boundary_layers=KV_BOUNDARY_LAYERS,
        ),
    )[0]


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health")
def health():
    cache_summary = get_cache_summary(cache_list)
    return {
        "ok": True,
        "engine": "tqstack-sidecar-v3",
        "model": MODEL_NAME,
        "architecture": arch,
        "hybrid_attention": is_hybrid,
        "total_layers": n_layers,
        "softmax_layers_compressed": n_softmax,
        "gdn_layers_skipped": n_gdn,
        "softmax_layer_indices": cache_info.get("softmax_layer_indices", []),
        "softmax_head_dim": cache_info.get("softmax_head_dim", 256),
        "kv_bits": KV_BITS,
        "kv_group_size": KV_GROUP_SIZE,
        "kv_rotation": KV_USE_ROTATION,
        "kv_normalization": KV_USE_NORMALIZATION,
        "boundary_layers": KV_BOUNDARY_LAYERS,
        "cache_memory_mb": cache_summary["total_mb"],
        "cache_compression_ratio": cache_summary["compression_ratio"],
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": make_timestamp(),
                "owned_by": "tqstack-sidecar",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    prompt = _build_prompt(req.messages)
    max_tokens = req.max_tokens or MAX_TOKENS_DEFAULT
    temperature = req.temperature if req.temperature is not None else TEMPERATURE_DEFAULT

    if req.stream:
        return StreamingResponse(
            _stream_generate(prompt, max_tokens, temperature),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        # Non-streaming
        cache = _make_fresh_cache()
        text = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temperature,
            cache=cache,
            verbose=False,
        )
        return make_completion_response(
            completion_id=make_completion_id(),
            model=MODEL_NAME,
            content=text,
        )


async def _stream_generate(prompt: str, max_tokens: int, temperature: float):
    """
    Async generator that yields SSE chunks.

    mlx_lm.stream_generate is synchronous, so we run it in a thread
    to avoid blocking the event loop.
    """
    completion_id = make_completion_id()
    created = make_timestamp()

    # First chunk with role
    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(first_chunk)}\n\n"

    cache = _make_fresh_cache()
    loop = asyncio.get_event_loop()

    gen = mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
        temp=temperature,
        cache=cache,
    )

    def _next_token(generator):
        try:
            return next(generator)
        except StopIteration:
            return None

    while True:
        response = await loop.run_in_executor(None, _next_token, gen)
        if response is None:
            break
        yield make_sse_chunk(
            completion_id=completion_id,
            model=MODEL_NAME,
            delta_content=response.text,
            created=created,
        )

    # Final chunk
    yield make_sse_chunk(
        completion_id=completion_id,
        model=MODEL_NAME,
        finish_reason="stop",
        created=created,
    )
    yield make_sse_done()
