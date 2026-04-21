"""
tqstack improved TurboQuant SDPA patch for mlx-lm 0.31+.

Fixes the import aliasing bug in turboquant.patch:
  - mlx-lm model modules import `scaled_dot_product_attention` from
    `.base` at module load time, creating local references
  - Replacing `base.scaled_dot_product_attention` after import doesn't
    affect these local references
  - This patch also replaces the SDPA reference in all loaded model modules
"""

import mlx_lm.models.base as _base

from turboquant.cache import TurboQuantKVCache
from turboquant.cache_v2 import TurboQuantKVCacheV2
from turboquant.cache_v3 import TurboQuantKVCacheV3

try:
    from turboquant.attention_fused import turboquant_fused_sdpa
except ImportError:
    turboquant_fused_sdpa = None

try:
    from turboquant.attention_v2 import turboquant_v2_sdpa
except ImportError:
    turboquant_v2_sdpa = None

try:
    from turboquant.attention_v3 import turboquant_v3_sdpa
except ImportError:
    turboquant_v3_sdpa = None

_original_sdpa = _base.scaled_dot_product_attention
_patched = False


def _patched_sdpa(queries, keys, values, cache, scale, mask, **kwargs):
    if isinstance(cache, TurboQuantKVCacheV3) and turboquant_v3_sdpa is not None:
        return turboquant_v3_sdpa(queries, cache, scale, mask)
    if isinstance(cache, TurboQuantKVCacheV2) and turboquant_v2_sdpa is not None:
        return turboquant_v2_sdpa(queries, keys, values, cache, scale, mask)
    if isinstance(cache, TurboQuantKVCache) and turboquant_fused_sdpa is not None:
        return turboquant_fused_sdpa(queries, cache, scale, mask)
    return _original_sdpa(queries, keys, values, cache, scale, mask, **kwargs)


def _patch_model_modules():
    """
    Patch scaled_dot_product_attention in all loaded mlx-lm model modules.

    This fixes the import aliasing bug where `from .base import X` creates
    a local reference that isn't affected by replacing X in the base module.
    """
    import mlx_lm.models

    # Patch any module that has a scaled_dot_product_attention attribute
    for name in dir(mlx_lm.models):
        if name.startswith('_'):
            continue
        mod = getattr(mlx_lm.models, name, None)
        if mod is None:
            continue
        if hasattr(mod, 'scaled_dot_product_attention'):
            if mod.scaled_dot_product_attention is not _patched_sdpa:
                mod.scaled_dot_product_attention = _patched_sdpa


def apply():
    """Apply TurboQuant SDPA patch to base module and all model modules. Idempotent."""
    global _patched
    if _patched:
        return
    _base.scaled_dot_product_attention = _patched_sdpa
    _patch_model_modules()
    _patched = True


def revert():
    """Removes the patch from base module and all model modules."""
    global _patched
    _base.scaled_dot_product_attention = _original_sdpa

    import mlx_lm.models
    for name in dir(mlx_lm.models):
        if name.startswith('_'):
            continue
        mod = getattr(mlx_lm.models, name, None)
        if mod is None:
            continue
        if hasattr(mod, 'scaled_dot_product_attention'):
            if mod.scaled_dot_product_attention is _patched_sdpa:
                mod.scaled_dot_product_attention = _original_sdpa

    _patched = False
