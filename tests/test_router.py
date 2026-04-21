"""Tests for router logic (mocked backends)."""

import json
import math
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from services.router import (
    estimate_total_tokens,
    choose_backend,
    SidecarHealth,
    SIDECAR_CONFIGURED,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TQ_MODEL,
    PROMPT_TOKEN_THRESHOLD,
    FORCE_TQ_PREFIXES,
)


class TestEstimateTotalTokens:
    def test_single_message(self):
        messages = [{"role": "user", "content": "Hello"}]
        tokens = estimate_total_tokens(messages)
        # "Hello" (5) + "user" (4) + 40 overhead = 49 chars / 4 = ~13 tokens
        assert tokens > 0
        assert tokens == math.ceil(49 / 4)

    def test_multiple_messages(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "What is 2+2?"},
        ]
        tokens = estimate_total_tokens(messages)
        # Should count ALL messages, not just the last one
        assert tokens > estimate_total_tokens([{"role": "user", "content": "What is 2+2?"}])

    def test_empty_messages(self):
        tokens = estimate_total_tokens([])
        assert tokens >= 1  # max(1, ...)

    def test_none_messages(self):
        tokens = estimate_total_tokens(None)
        assert tokens >= 1

    def test_long_conversation(self):
        messages = [
            {"role": "user", "content": "x" * 10000}
            for _ in range(10)
        ]
        tokens = estimate_total_tokens(messages)
        assert tokens > PROMPT_TOKEN_THRESHOLD


class TestChooseBackend:
    @pytest.mark.asyncio
    async def test_default_routes_to_ollama(self):
        payload = {
            "model": "qwen3.5:35b-a3b-coding-nvfp4",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        # Mock sidecar as unavailable
        with patch.object(SidecarHealth, "check", return_value=False):
            backend, model = await choose_backend(payload)
        assert backend == "ollama"

    @pytest.mark.asyncio
    async def test_long_context_routes_to_sidecar(self):
        long_content = "x" * 30000  # Will exceed threshold
        payload = {
            "model": "qwen3.5:35b-a3b-coding-nvfp4",
            "messages": [{"role": "user", "content": long_content}],
        }
        with patch.object(SidecarHealth, "check", return_value=True):
            backend, model = await choose_backend(payload)
        assert backend == "turboquant"

    @pytest.mark.asyncio
    async def test_long_context_falls_back_when_sidecar_down(self):
        long_content = "x" * 30000
        payload = {
            "model": "qwen3.5:35b-a3b-coding-nvfp4",
            "messages": [{"role": "user", "content": long_content}],
        }
        with patch.object(SidecarHealth, "check", return_value=False):
            backend, model = await choose_backend(payload)
        assert backend == "ollama"

    @pytest.mark.asyncio
    async def test_tq_prefix_forces_sidecar(self):
        payload = {
            "model": "tq:some-model",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        with patch.object(SidecarHealth, "check", return_value=True):
            backend, model = await choose_backend(payload)
        assert backend == "turboquant"

    @pytest.mark.asyncio
    async def test_ollama_prefix_forces_ollama(self):
        payload = {
            "model": "ollama:some-model",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        backend, model = await choose_backend(payload)
        assert backend == "ollama"
        assert model == "some-model"

    @pytest.mark.asyncio
    async def test_tq_prefix_fallback_when_sidecar_down(self):
        payload = {
            "model": "tq:some-model",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        with patch.object(SidecarHealth, "check", return_value=False):
            backend, model = await choose_backend(payload)
        assert backend == "ollama"

    @pytest.mark.asyncio
    async def test_local_prefix_forces_ollama(self):
        payload = {
            "model": "local:some-model",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        backend, model = await choose_backend(payload)
        assert backend == "ollama"
        assert model == "some-model"

    @pytest.mark.asyncio
    async def test_empty_model_uses_default(self):
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
        }
        with patch.object(SidecarHealth, "check", return_value=False):
            backend, model = await choose_backend(payload)
        assert backend == "ollama"
        assert model == DEFAULT_OLLAMA_MODEL


class TestSidecarHealth:
    @pytest.mark.asyncio
    async def test_not_configured(self):
        with patch("services.router.SIDECAR_CONFIGURED", False):
            health = SidecarHealth()
            result = await health.check(force=True)
            assert result is False
            assert "not configured" in health.last_error.lower()

    @pytest.mark.asyncio
    async def test_caching(self):
        """Health check should be cached."""
        with patch("services.router.SIDECAR_CONFIGURED", True):
            health = SidecarHealth()

            call_count = 0

            async def mock_get(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                resp = MagicMock()
                resp.status_code = 200
                resp.json.return_value = {"ok": True}
                return resp

            with patch("httpx.AsyncClient", autospec=True) as mock_client:
                mock_client.return_value.__aenter__.return_value.get = mock_get

                # First call
                await health.check(force=True)
                assert call_count == 1

                # Second call (should be cached)
                await health.check(force=False)
                assert call_count == 1  # No additional call
