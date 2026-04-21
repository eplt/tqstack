"""Tests for improved TurboQuant patch (tq_patch_v2)."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

TQ_REPO = Path("/Users/eplt/Desktop/turboquant/poorsman-v2-reference/repos/turboquant-mlx")
sys.path.insert(0, str(TQ_REPO))


class TestTurboQuantPatchV2:
    """Test the improved patch that fixes import aliasing."""

    def test_patch_patches_model_modules(self):
        """Verify that patching also patches loaded model modules."""
        import mlx_lm
        import mlx_lm.models.base as base
        from services.tq_patch_v2 import apply, revert

        # Load a model module to ensure it has a local SDPA reference
        import mlx_lm.models.llama as llama_mod

        original_sdpa = base.scaled_dot_product_attention

        # Apply improved patch
        apply()

        # Base module should be patched
        assert base.scaled_dot_product_attention.__name__ == '_patched_sdpa'

        # Llama module should ALSO be patched (the fix)
        assert llama_mod.scaled_dot_product_attention.__name__ == '_patched_sdpa'

        # Revert
        revert()

        # Both should be back to original
        assert base.scaled_dot_product_attention is original_sdpa
        assert llama_mod.scaled_dot_product_attention is original_sdpa

    def test_patch_is_idempotent(self):
        """Applying the patch twice should not cause errors."""
        from services.tq_patch_v2 import apply, revert
        apply()
        apply()  # Should not raise
        revert()

    def test_patch_routes_to_correct_handler(self):
        """Verify that TurboQuantKVCacheV2 routes to turboquant_v2_sdpa."""
        from services.tq_patch_v2 import _patched_sdpa, _original_sdpa
        from turboquant.cache_v2 import TurboQuantKVCacheV2
        from turboquant.cache_v3 import TurboQuantKVCacheV3
        from turboquant.cache import TurboQuantKVCache

        tq_v2_cache = MagicMock(spec=TurboQuantKVCacheV2)
        tq_v3_cache = MagicMock(spec=TurboQuantKVCacheV3)
        tq_v1_cache = MagicMock(spec=TurboQuantKVCache)
        std_cache = MagicMock()

        # V2 cache should NOT call original sdpa (should call turboquant_v2_sdpa)
        # We can verify by checking it doesn't reach the original
        q = MagicMock()
        with patch('services.tq_patch_v2.turboquant_v2_sdpa') as mock_v2:
            _patched_sdpa(q, q, q, tq_v2_cache, 1.0, None)
            mock_v2.assert_called_once()

        # V3 cache should call turboquant_v3_sdpa
        with patch('services.tq_patch_v2.turboquant_v3_sdpa') as mock_v3:
            _patched_sdpa(q, q, q, tq_v3_cache, 1.0, None)
            mock_v3.assert_called_once()

        # V1 cache should call turboquant_fused_sdpa
        with patch('services.tq_patch_v2.turboquant_fused_sdpa') as mock_fused:
            _patched_sdpa(q, q, q, tq_v1_cache, 1.0, None)
            mock_fused.assert_called_once()

        # Standard cache should call original sdpa
        with patch('services.tq_patch_v2._original_sdpa') as mock_orig:
            _patched_sdpa(q, q, q, std_cache, 1.0, None)
            mock_orig.assert_called_once()

    def test_revert_restores_all_modules(self):
        """Verify revert restores all model module references."""
        import mlx_lm.models.base as base
        from services.tq_patch_v2 import apply, revert

        import mlx_lm.models.llama as llama_mod
        original = base.scaled_dot_product_attention

        apply()
        assert base.scaled_dot_product_attention is not original
        assert llama_mod.scaled_dot_product_attention is not original

        revert()
        assert base.scaled_dot_product_attention is original
        assert llama_mod.scaled_dot_product_attention is original
