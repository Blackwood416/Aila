# Native HTTP/SSE server on Linux

`AilaServer` is the native C++ OpenAI-compatible HTTP/SSE server with the
embedded WebUI and Monitor. It runs the model in an isolated `AilaWorker`
process over three inherited POSIX pipes, so `AilaServer` itself links no SYCL
or Level Zero libraries.

## Build

1. Build the pinned Drogon 1.9.11 and Trantor 1.5.24 dependencies once (requires
   system JsonCpp, zlib, and libuuid):

```bash
tools/server/dependencies-linux.sh
```

2. With the Intel oneAPI environment sourced and an existing Aila build
   directory (for example `build-dg2`), build `AilaWorker` and `AilaServer`
   with matching build identities:

```bash
tools/server/build-linux.sh build-dg2
```

## Run

Replace `level_zero:1` with the Arc device index shown by `sycl-ls` if the host
has more than one GPU:

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-server/AilaServer \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --worker build-dg2/AilaWorker \
    --model-id aila-qwen4 --port 8081 --context 131072 --mtp
```

`GET /v1/models` returns `503` while loading and `200` once ready.
`POST /v1/chat/completions` supports streaming SSE, function tool calling
(including cross-turn short `tool_call_id` reuse), reasoning output, and token
usage reporting; `--dflash2-model` adds block-parallel speculative decoding for
both greedy and lossless speculative sampling. The Unified Console WebUI and
Monitor are served on the same port (`http://127.0.0.1:8081/`), or pass `--tui`
(or `AilaServer top http://127.0.0.1:8081`) for the interactive terminal monitor.

To run as a systemd user service (set `AILA_SERVER_EXIT_ON_WORKER_FAULT=1` if you
want `AilaServer` to exit with code `3` on Worker faults so systemd restarts it
automatically), copy `tools/server/aila.service` to
`~/.config/systemd/user/aila.service`, edit the paths, and enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now aila.service
journalctl --user -u aila.service -f
```
