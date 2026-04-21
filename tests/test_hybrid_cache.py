"""Tests for hybrid cache factory."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add TurboQuant to path for imports
TQ_REPO = Path("/Users/eplt/Desktop/turboquant/poorsman-v2-reference/repos/turboquant-mlx")
sys.path.insert(0, str(TQ_REPO))

from services.hybrid_cache import (
    GDNPassThroughCache,
    ModelArchitecture,
    detect_architecture,
    get_model_info,
    HybridCacheConfig,
    create_hybrid_cache,
    get_cache_memory,
    get_cache_fp16_equiv,
    get_cache_summary,
)


# =============================================================================
# GDN Pass-Through Cache Tests
# =============================================================================

class TestGDNPassThroughCache:
    def test_getitem_setitem(self):
        cache = GDNPassThroughCache()
        cache[0] = "conv_state"
        cache[1] = "recurrent_state"
        assert cache[0] == "conv_state"
        assert cache[1] == "recurrent_state"

    def test_advance(self):
        cache = GDNPassThroughCache()
        assert cache.offset == 0
        cache.advance(10)
        assert cache.offset == 10
        cache.advance(5)
        assert cache.offset == 15

    def test_state(self):
        cache = GDNPassThroughCache()
        assert cache.state == []
        cache.state = "something"  # Should not raise
        assert cache.state == []

    def test_nbytes(self):
        cache = GDNPassThroughCache()
        assert cache.nbytes == 0

    def test_empty(self):
        cache = GDNPassThroughCache()
        assert cache.empty() is True

    def test_is_trimmable(self):
        cache = GDNPassThroughCache()
        assert cache.is_trimmable() is False

    def test_trim(self):
        cache = GDNPassThroughCache()
        assert cache.trim(10) == 0

    def test_nbytes_equivalent_fp16(self):
        cache = GDNPassThroughCache()
        assert cache.nbytes_equivalent_fp16 == 0

    def test_make_mask(self):
        cache = GDNPassThroughCache()
        assert cache.make_mask() is None
        assert cache.make_mask(100) is None

    def test_lengths_attribute(self):
        cache = GDNPassThroughCache()
        assert cache.lengths is None


# =============================================================================
# Architecture Detection Tests
# =============================================================================

class TestDetectArchitecture:
    def _make_layer(self, is_linear=False, has_self_attn=True):
        layer = MagicMock()
        layer.is_linear = is_linear
        if has_self_attn:
            attn = MagicMock()
            attn.head_dim = 128
            layer.self_attn = attn
        return layer

    def _make_model(self, layer_configs):
        """Create a mock model with given layer configs."""
        model = MagicMock()
        model.layers = [self._make_layer(is_linear=il) for il in layer_configs]
        return model

    def test_pure_sdpa_model(self):
        # All layers have is_linear=False
        model = self._make_model([False, False, False, False])
        arch, softmax, gdn = detect_architecture(model)
        assert arch == ModelArchitecture.PURE_SDPA
        assert softmax == [0, 1, 2, 3]
        assert gdn == []

    def test_hybrid_model(self):
        # 3:1 pattern: GDN, GDN, GDN, Softmax
        model = self._make_model([True, True, True, False])
        arch, softmax, gdn = detect_architecture(model)
        assert arch == ModelArchitecture.HYBRID_GDN_SDPA
        assert softmax == [3]
        assert gdn == [0, 1, 2]

    def test_qwen35_pattern(self):
        # 10 blocks of 3 GDN + 1 softmax
        pattern = []
        for i in range(10):
            pattern.extend([True, True, True, False])
        model = self._make_model(pattern)
        arch, softmax, gdn = detect_architecture(model)
        assert arch == ModelArchitecture.HYBRID_GDN_SDPA
        assert len(softmax) == 10
        assert len(gdn) == 30
        assert softmax == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


class TestGetModelInfo:
    def test_returns_dict(self):
        model = MagicMock()
        model.layers = [MagicMock(is_linear=False) for _ in range(4)]
        info = get_model_info(model)
        assert isinstance(info, dict)
        assert "architecture" in info
        assert "total_layers" in info
        assert "is_hybrid" in info


# =============================================================================
# Hybrid Cache Factory Tests
# =============================================================================

class TestHybridCacheConfig:
    def test_defaults(self):
        config = HybridCacheConfig()
        assert config.kv_bits == 4
        assert config.kv_group_size == 64
        assert config.use_rotation is True
        assert config.use_normalization is True
        assert config.softmax_head_dim == 256
        assert config.boundary_layers == 0


class TestCreateHybridCache:
    def _make_layer(self, is_linear=False, head_dim=128):
        layer = MagicMock()
        layer.is_linear = is_linear
        if not is_linear:
            attn = MagicMock()
            attn.head_dim = head_dim
            layer.self_attn = attn
        return layer

    def _make_model(self, pattern, head_dim=128):
        model = MagicMock()
        model.layers = [self._make_layer(il, head_dim) for il in pattern]
        return model

    @patch('turboquant.cache_v2.TurboQuantKVCacheV2')
    def test_pure_sdpa_all_layers_compressed(self, mock_tq):
        """Pure SDPA model: all layers get TurboQuant caches."""
        model = self._make_model([False, False, False])
        cache_list, info = create_hybrid_cache(model)

        assert len(cache_list) == 3
        assert info["is_hybrid"] is False
        assert info["softmax_layers"] == 3
        assert info["gdn_layers"] == 0
        assert mock_tq.call_count == 3

    @patch('turboquant.cache_v2.TurboQuantKVCacheV2')
    def test_hybrid_only_softmax_compressed(self, mock_tq):
        """Hybrid model: only softmax layers get TurboQuant."""
        model = self._make_model([True, True, True, False])
        cache_list, info = create_hybrid_cache(model)

        assert len(cache_list) == 4
        assert info["is_hybrid"] is True
        assert info["softmax_layers"] == 1
        assert info["gdn_layers"] == 3
        assert mock_tq.call_count == 1  # Only softmax layer

    @patch('turboquant.cache_v2.TurboQuantKVCacheV2')
    def test_gdn_layers_get_passthrough(self, mock_tq):
        """GDN layers should get GDNPassThroughCache."""
        from services.hybrid_cache import GDNPassThroughCache
        model = self._make_model([True, False, True])
        cache_list, info = create_hybrid_cache(model)

        assert isinstance(cache_list[0], GDNPassThroughCache)
        assert not isinstance(cache_list[1], GDNPassThroughCache)
        assert isinstance(cache_list[2], GDNPassThroughCache)

    @patch('turboquant.cache_v2.TurboQuantKVCacheV2')
    def test_boundary_layers_use_higher_precision(self, mock_tq):
        """Boundary layers should use 8-bit."""
        # 4 softmax layers, boundary_layers=1
        pattern = [True, True, True, False, True, True, True, False]
        model = self._make_model(pattern)
        config = HybridCacheConfig(boundary_layers=1)
        cache_list, info = create_hybrid_cache(model, config)

        # Check that boundary layers were created with bits=8
        # TurboQuantKVCacheV2 is called with kwargs
        boundary_calls = [
            call for call in mock_tq.call_args_list
            if call.kwargs.get('bits') == 8
        ]
        # With 2 softmax layers and boundary_layers=1, both are boundary
        assert len(boundary_calls) == 2


# =============================================================================
# Cache Memory Utilities Tests
# =============================================================================

class TestCacheMemoryUtilities:
    def test_get_cache_memory_empty_list(self):
        assert get_cache_memory([]) == 0

    def test_get_cache_memory_with_none(self):
        cache_list = [None, None]
        assert get_cache_memory(cache_list) == 0

    def test_get_cache_summary(self):
        mock_cache = MagicMock()
        mock_cache.nbytes = 1000
        mock_cache.nbytes_equivalent_fp16 = 3500

        cache_list = [mock_cache, None, mock_cache]
        summary = get_cache_summary(cache_list)

        assert summary["total_bytes"] == 2000
        assert summary["fp16_equivalent_bytes"] == 7000
        assert summary["compression_ratio"] == 3.5
        assert summary["compressed_layers"] == 2
        assert summary["total_layers"] == 3
