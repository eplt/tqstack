"""
tqstack Hybrid KV-Cache Factory.

Supports:
- Pure SDPA models (Llama, Mistral, Qwen 2.x, Phi, Gemma): all layers compressed
- Hybrid GDN + SDPA models (Qwen 3.5, Qwen 3.6): only softmax layers compressed

Based on proof-of-concept benchmark results from 2026-04-21.
"""

import os
import sys
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


# =============================================================================
# GDN Pass-Through Cache
# =============================================================================

class GDNPassThroughCache:
    """
    Stub cache for Gated DeltaNet (linear attention) layers.

    GDN layers manage their own conv state and recurrent state internally.
    This stub satisfies the cache interface expected by mlx-lm's generation
    loop while allocating zero memory.

    Required interface (verified against mlx-lm 0.31.2 with Qwen 3.5):
    - __getitem__/__setitem__: GDN layer accesses cache[0] (conv state)
      and cache[1] (recurrent state)
    - advance(n): Called by GDN layer after processing n tokens
    - state property: Required by mx.eval([c.state for c in prompt_cache])
    - offset: Required by create_attention_mask for softmax layers
    - lengths: Accessed by GDN layer for variable-length handling
    - nbytes, empty(), is_trimmable(), trim(): Standard _BaseCache interface
    """
    offset = 0
    lengths = None

    def __init__(self):
        self._state = [None, None]  # [conv_state, recurrent_state]

    def __getitem__(self, idx):
        return self._state[idx]

    def __setitem__(self, idx, val):
        self._state[idx] = val

    def advance(self, n):
        self.offset += n

    @property
    def state(self):
        return []  # GDN manages its own state; nothing to serialize

    @state.setter
    def state(self, v):
        pass

    @property
    def nbytes(self):
        return 0

    def empty(self):
        return True

    def is_trimmable(self):
        return False

    def trim(self, n):
        return 0

    @property
    def nbytes_equivalent_fp16(self):
        return 0

    def make_mask(self, *args, **kwargs):
        return None  # GDN layers don't use attention masks


# =============================================================================
# Model Detection
# =============================================================================

class ModelArchitecture(Enum):
    PURE_SDPA = "pure_sdpa"       # All layers use SDPA (Llama, Mistral, etc.)
    HYBRID_GDN_SDPA = "hybrid"     # Mix of GDN and softmax (Qwen 3.5/3.6)
    UNKNOWN = "unknown"


def detect_architecture(model) -> Tuple[ModelArchitecture, List[int], List[int]]:
    """
    Detect the model's attention architecture.

    Args:
        model: A loaded mlx-lm text model (e.g., model.language_model.model).

    Returns:
        Tuple of (architecture_type, softmax_indices, gdn_indices).
        - architecture_type: PURE_SDPA, HYBRID_GDN_SDPA, or UNKNOWN
        - softmax_indices: layer indices that use softmax attention
        - gdn_indices: layer indices that use GDN/linear attention (empty for pure SDPA)
    """
    layers = model.layers if hasattr(model, 'layers') else model.layers
    n_layers = len(layers)

    softmax_indices = []
    gdn_indices = []

    for i, layer in enumerate(layers):
        # Qwen 3.5/3.6: use the is_linear attribute
        if hasattr(layer, 'is_linear'):
            if layer.is_linear:
                gdn_indices.append(i)
            else:
                softmax_indices.append(i)
        else:
            # Assume pure SDPA if no is_linear attribute
            softmax_indices.append(i)

    if gdn_indices:
        return ModelArchitecture.HYBRID_GDN_SDPA, softmax_indices, gdn_indices
    else:
        return ModelArchitecture.PURE_SDPA, softmax_indices, []


def get_model_info(model) -> dict:
    """Get a summary dict of the model's architecture."""
    arch, softmax_idx, gdn_idx = detect_architecture(model)

    return {
        "architecture": arch.value,
        "total_layers": len(softmax_idx) + len(gdn_idx),
        "softmax_layers": len(softmax_idx),
        "gdn_layers": len(gdn_idx),
        "softmax_indices": softmax_idx,
        "is_hybrid": arch == ModelArchitecture.HYBRID_GDN_SDPA,
    }


# =============================================================================
# Cache Configuration
# =============================================================================

@dataclass
class HybridCacheConfig:
    """
    Configuration for the hybrid cache factory.

    For pure SDPA models, all layers get TurboQuant caches.
    For hybrid models, only softmax layers get TurboQuant caches.
    """
    kv_bits: int = 4
    kv_group_size: int = 64
    use_rotation: bool = True
    use_normalization: bool = True
    softmax_head_dim: int = 256  # Default for Qwen 3.5/3.6; auto-detected for SDPA models
    boundary_layers: int = 0     # First/last N softmax layers for higher precision


# =============================================================================
# Hybrid Cache Factory
# =============================================================================

def create_hybrid_cache(
    model,
    config: Optional[HybridCacheConfig] = None,
) -> Tuple[list, dict]:
    """
    Create a cache list appropriate for the model's architecture.

    For pure SDPA models:
        All layers get TurboQuantKVCacheV2 objects.

    For hybrid GDN+SDPA models (Qwen 3.5/3.6):
        - Softmax layers get TurboQuantKVCacheV2 objects
        - GDN layers get GDNPassThroughCache stubs

    Args:
        model: The text model from mlx-lm (e.g., model.language_model.model).
        config: Cache configuration. Uses defaults if None.

    Returns:
        Tuple of (cache_list, info_dict).
        cache_list has one entry per model layer.
        info_dict contains detection results for logging/health endpoint.
    """
    if config is None:
        config = HybridCacheConfig()

    # Defer TurboQuant import to avoid import errors when TQ is not installed
    from turboquant.cache_v2 import TurboQuantKVCacheV2

    arch, softmax_indices, gdn_indices = detect_architecture(model)
    layers = model.layers if hasattr(model, 'layers') else model.layers
    n_layers = len(layers)

    # Auto-detect softmax head_dim if not specified
    head_dim = config.softmax_head_dim
    if arch == ModelArchitecture.PURE_SDPA and softmax_indices:
        layer = layers[0]
        attn = getattr(layer, 'self_attn', None) or getattr(layer, 'attention', None)
        if attn and hasattr(attn, 'head_dim'):
            head_dim = attn.head_dim

    # Determine boundary layers (by softmax ordinal, NOT raw index)
    n_softmax = len(softmax_indices)
    boundary_ordinals = set()
    if config.boundary_layers > 0 and n_softmax > 0:
        for i in range(min(config.boundary_layers, n_softmax)):
            boundary_ordinals.add(i)
            boundary_ordinals.add(n_softmax - 1 - i)

    # Build cache list
    cache_list = []
    for i in range(n_layers):
        if i in softmax_indices:
            kv_ordinal = softmax_indices.index(i)
            is_boundary = kv_ordinal in boundary_ordinals

            if is_boundary and config.boundary_layers > 0:
                cache = TurboQuantKVCacheV2(
                    head_dim=head_dim,
                    bits=8,
                    group_size=config.kv_group_size,
                    use_rotation=False,
                    use_normalization=False,
                )
            else:
                cache = TurboQuantKVCacheV2(
                    head_dim=head_dim,
                    bits=config.kv_bits,
                    group_size=config.kv_group_size,
                    use_rotation=config.use_rotation,
                    use_normalization=config.use_normalization,
                )
        elif i in gdn_indices:
            cache = GDNPassThroughCache()
        else:
            # Fallback: treat as SDPA
            cache = TurboQuantKVCacheV2(
                head_dim=head_dim,
                bits=config.kv_bits,
                group_size=config.kv_group_size,
                use_rotation=config.use_rotation,
                use_normalization=config.use_normalization,
            )

        cache_list.append(cache)

    info = {
        "architecture": arch.value,
        "is_hybrid": arch == ModelArchitecture.HYBRID_GDN_SDPA,
        "total_layers": n_layers,
        "softmax_layers": len(softmax_indices),
        "gdn_layers": len(gdn_indices),
        "softmax_layer_indices": softmax_indices,
        "softmax_head_dim": head_dim,
        "cache_config": {
            "kv_bits": config.kv_bits,
            "kv_group_size": config.kv_group_size,
            "use_rotation": config.use_rotation,
            "use_normalization": config.use_normalization,
            "boundary_layers": config.boundary_layers,
        },
    }

    return cache_list, info


# =============================================================================
# Cache Memory Utilities
# =============================================================================

def get_cache_memory(cache_list: list) -> int:
    """Total KV cache memory in bytes."""
    return sum(c.nbytes for c in cache_list if c is not None)


def get_cache_fp16_equiv(cache_list: list) -> int:
    """Equivalent fp16 cache memory in bytes."""
    total = 0
    for c in cache_list:
        if c is not None and hasattr(c, 'nbytes_equivalent_fp16'):
            total += c.nbytes_equivalent_fp16
        elif c is not None:
            total += c.nbytes  # Fallback: use actual size
    return total


def get_cache_summary(cache_list: list) -> dict:
    """Summary of cache memory usage."""
    tq_caches = [c for c in cache_list if c is not None and hasattr(c, 'nbytes_equivalent_fp16')]
    total_bytes = get_cache_memory(cache_list)
    fp16_bytes = get_cache_fp16_equiv(cache_list)

    return {
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 1),
        "fp16_equivalent_bytes": fp16_bytes,
        "fp16_equivalent_mb": round(fp16_bytes / 1048576, 1),
        "compression_ratio": round(fp16_bytes / total_bytes, 1) if total_bytes > 0 else 1.0,
        "compressed_layers": len(tq_caches),
        "total_layers": len(cache_list),
    }
