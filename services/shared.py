"""Shared utilities for tqstack."""

import os
import time
import uuid
import json
from typing import Optional


CONFIG_PATH = os.path.expanduser("~/ai/turboquant/config.env")


def load_config() -> dict:
    """Load config.env into a dictionary."""
    config = {}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, _, value = line.partition("=")
                    config[key.strip()] = value.strip()
    return config


def make_completion_id() -> str:
    """Generate a unique chat completion ID."""
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def make_timestamp() -> int:
    """Current Unix timestamp."""
    return int(time.time())


def make_sse_chunk(
    completion_id: str,
    model: str,
    delta_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    created: Optional[int] = None,
) -> str:
    """
    Format a single SSE chunk in OpenAI streaming format.

    Returns a string like:
        data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...}\n\n

    When finish_reason is "stop" and delta_content is None,
    this is the final chunk.
    """
    created = created or make_timestamp()
    delta = {}
    if delta_content is not None:
        delta["content"] = delta_content
        delta["role"] = "assistant"
    if finish_reason is not None:
        delta = {}  # Final chunk has empty delta per OpenAI spec

    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta if delta_content is not None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def make_sse_done() -> str:
    """The final SSE sentinel."""
    return "data: [DONE]\n\n"


def make_completion_response(
    completion_id: str,
    model: str,
    content: str,
    finish_reason: str = "stop",
    created: Optional[int] = None,
) -> dict:
    """Build a complete (non-streaming) chat completion response."""
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created or make_timestamp(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
