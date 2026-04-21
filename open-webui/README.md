# Open WebUI Integration with tqstack

[Open WebUI](https://github.com/open-webui/open-webui) works seamlessly with tqstack's OpenAI-compatible API.

## Setup

1. **Start Open WebUI** (via Docker or local install)

2. **Add the tqstack endpoint as a connection:**
   - Go to **Settings > Connections**
   - Add a new connection with:
     - **API URL:** `http://127.0.0.1:8000/v1`
     - **API Key:** `dummy` (any value works)

3. **Available Models:**
   - `auto` — Let the router decide (default)
   - `qwen3.5:35b-a3b-coding-nvfp4` — Forces Ollama
   - `tq:mlx-community/Qwen3.5-35B-A3B-4bit` — Forces TurboQuant sidecar

## Notes

- **Streaming is fully supported** — Open WebUI's streaming will work with both backends
- **Tool calling and JSON mode** — Supported via Ollama's `/v1/chat/completions` endpoint
- **Model switching** — The router handles backend switching transparently; you don't need to reconfigure Open WebUI when backends change
- **Health monitoring** — If the sidecar goes down, Open WebUI requests automatically fall back to Ollama
