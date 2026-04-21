"""Tests for shared utilities."""

import json
import os
import tempfile
import pytest

from services.shared import (
    load_config,
    make_completion_id,
    make_timestamp,
    make_sse_chunk,
    make_sse_done,
    make_completion_response,
)


class TestMakeSSEChunk:
    def test_basic_chunk(self):
        chunk = make_sse_chunk(
            completion_id="chatcmpl-abc123",
            model="test-model",
            delta_content="Hello",
            created=1234567890,
        )
        assert chunk.startswith("data: ")
        assert chunk.endswith("\n\n")

        data = json.loads(chunk[6:-2])  # Strip "data: " and "\n\n"
        assert data["id"] == "chatcmpl-abc123"
        assert data["object"] == "chat.completion.chunk"
        assert data["model"] == "test-model"
        assert data["created"] == 1234567890
        assert data["choices"][0]["delta"]["content"] == "Hello"
        assert data["choices"][0]["delta"]["role"] == "assistant"
        assert data["choices"][0]["finish_reason"] is None

    def test_final_chunk(self):
        chunk = make_sse_chunk(
            completion_id="chatcmpl-abc123",
            model="test-model",
            finish_reason="stop",
            created=1234567890,
        )
        data = json.loads(chunk[6:-2])
        assert data["choices"][0]["delta"] == {}
        assert data["choices"][0]["finish_reason"] == "stop"

    def test_sse_format(self):
        """Verify exact SSE format: 'data: {json}\\n\\n'"""
        chunk = make_sse_chunk(
            completion_id="chatcmpl-x",
            model="m",
            delta_content="test",
        )
        assert chunk[:6] == "data: "
        # Verify it's valid JSON after stripping prefix/suffix
        json.loads(chunk[6:-2])


class TestMakeSSEDone:
    def test_done_sentinel(self):
        done = make_sse_done()
        assert done == "data: [DONE]\n\n"


class TestMakeCompletionResponse:
    def test_basic_response(self):
        resp = make_completion_response(
            completion_id="chatcmpl-xyz",
            model="test-model",
            content="Hello, world!",
            created=1234567890,
        )
        assert resp["id"] == "chatcmpl-xyz"
        assert resp["object"] == "chat.completion"
        assert resp["model"] == "test-model"
        assert resp["created"] == 1234567890
        assert resp["choices"][0]["message"]["content"] == "Hello, world!"
        assert resp["choices"][0]["message"]["role"] == "assistant"
        assert resp["choices"][0]["finish_reason"] == "stop"

    def test_default_values(self):
        resp = make_completion_response(
            completion_id="chatcmpl-1",
            model="m",
            content="test",
        )
        assert resp["choices"][0]["finish_reason"] == "stop"
        assert isinstance(resp["created"], int)


class TestMakeCompletionID:
    def test_format(self):
        cid = make_completion_id()
        assert cid.startswith("chatcmpl-")
        assert len(cid) == len("chatcmpl-") + 24

    def test_uniqueness(self):
        ids = {make_completion_id() for _ in range(100)}
        assert len(ids) == 100


class TestMakeTimestamp:
    def test_returns_int(self):
        ts = make_timestamp()
        assert isinstance(ts, int)

    def test_reasonable_value(self):
        ts = make_timestamp()
        assert ts > 1700000000  # After 2023


class TestLoadConfig:
    def test_load_from_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
            f.write("# Comment line\n")
            f.write("SIDECAR_ENABLED=true\n")
            f.write("MLX_ENABLED=false\n")
            f.write("TOTAL_MEM_GB=32\n")
            f.write("\n")
            f.write("OLLAMA_MODEL=qwen3.5:35b\n")
            f.flush()
            temp_path = f.name

        # Temporarily override the config path
        original_path = __import__("services.shared", fromlist=["CONFIG_PATH"]).CONFIG_PATH
        try:
            __import__("services.shared", fromlist=["CONFIG_PATH"]).CONFIG_PATH = temp_path
            config = load_config()
            assert config["SIDECAR_ENABLED"] == "true"
            assert config["MLX_ENABLED"] == "false"
            assert config["TOTAL_MEM_GB"] == "32"
            assert config["OLLAMA_MODEL"] == "qwen3.5:35b"
        finally:
            __import__("services.shared", fromlist=["CONFIG_PATH"]).CONFIG_PATH = original_path
            os.unlink(temp_path)

    def test_load_missing_file(self):
        config = load_config()
        # Should return empty dict if file doesn't exist at default path
        # (or load the real config if it exists)
        assert isinstance(config, dict)
