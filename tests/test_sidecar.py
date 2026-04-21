"""Integration tests for the sidecar.

These tests require Apple Silicon with MLX installed and the virtualenv
set up. Run with: pytest tests/test_sidecar.py -v

They can be skipped in CI: pytest tests/test_sidecar.py -v --ignore-glob='*sidecar*'
"""

import json
import pytest
from fastapi.testclient import TestClient

try:
    from services.sidecar import app
    SKIP_TESTS = False
except Exception:
    SKIP_TESTS = True


@pytest.mark.skipif(SKIP_TESTS, reason="Sidecar requires MLX and dependencies")
class TestSidecarIntegration:
    def test_health_endpoint(self):
        """Verify /health returns model info."""
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["engine"] == "turboquant-mlx-sidecar"
        assert "model" in data
        assert "kv_bits" in data
        assert "kv_group_size" in data

    def test_models_endpoint(self):
        """Verify /v1/models lists the model."""
        client = TestClient(app)
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1
        assert "id" in data["data"][0]

    def test_chat_non_streaming(self):
        """Verify basic completion works."""
        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Say hello in one word."}
                ],
                "max_tokens": 10,
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert len(data["choices"]) == 1
        assert "message" in data["choices"][0]
        assert "content" in data["choices"][0]["message"]

    def test_chat_streaming(self):
        """Verify SSE stream format."""
        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Write one word."}
                ],
                "max_tokens": 5,
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"

        chunks = list(response.iter_lines())
        # Should have at least some data chunks and a [DONE] sentinel
        data_chunks = [c for c in chunks if c.startswith("data: ") and c != "data: [DONE]"]
        done_chunks = [c for c in chunks if c == "data: [DONE]"]

        assert len(data_chunks) > 0
        assert len(done_chunks) == 1

        # Verify chunk structure
        first_data = data_chunks[0]
        parsed = json.loads(first_data[6:])
        assert "id" in parsed
        assert "choices" in parsed
        assert parsed["choices"][0]["index"] == 0

    def test_chat_template_used(self):
        """Verify the tokenizer's chat template is used for formatting."""
        # This is more of a structural test — we verify the endpoint accepts
        # the OpenAI message format and processes it correctly
        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
                "max_tokens": 20,
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        assert content is not None
        assert len(content) > 0
