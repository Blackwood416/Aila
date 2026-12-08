# Local chat server on Linux

With the Linux port and Intel oneAPI environment set up, build the shared library
and start the server. It keeps one model loaded and processes requests one at a
time. Stop other models using the GPU first.

```bash
cmake --build build-dg2 --target AilaShared

AILA_DEVICE=level_zero:1 \
AILA_MODEL=/path/to/Qwen4-35B-A3B-BNB-NF4 \
tools/server/run-linux-server.sh
```

`AILA_DEVICE` is only needed on a host with more than one GPU; use the Arc index
shown by `sycl-ls`. The launcher also reads `AILA_LIBRARY`, `AILA_PORT` (default
8081) and `AILA_MAX_SEQ` (default 131072).

`GET /v1/models` lists the model. `POST /v1/chat/completions` accepts chat
messages and function tools; set `stream: true` for server-sent events. Tool
calls are delivered after validation; the client executes them. Token usage
counts are unavailable from this interface. The server listens only on
`127.0.0.1:8081` and does not require a key.

To run the server as a user service, copy `tools/server/aila.service` to
`~/.config/systemd/user/aila.service`, edit the model, build and device paths,
then enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now aila.service
journalctl --user -u aila.service -f
```

To select `aila/aila-qwen4` in OpenCode, merge this provider into your
project's `opencode.jsonc`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "aila/aila-qwen4",
  "providers": {
    "aila": {
      "name": "Aila (local A770)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {"baseURL": "http://127.0.0.1:8081/v1"},
      "models": {
        "aila-qwen4": {
          "capabilities": {"tools": true},
          "limit": {"context": 131072, "output": 8192}
        }
      }
    }
  }
}
```
