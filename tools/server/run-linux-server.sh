#!/usr/bin/env bash
# Start the local OpenAI-compatible chat server with one Aila model loaded.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
library=${AILA_LIBRARY:-"$repo/build-dg2/libAilaShared.so"}
model=${AILA_MODEL:?set AILA_MODEL to the model directory}
port=${AILA_PORT:-8081}
max_seq=${AILA_MAX_SEQ:-131072}

if [[ -n ${AILA_DEVICE:-} ]]; then
    export ONEAPI_DEVICE_SELECTOR="$AILA_DEVICE"
fi
if [[ ! -f $library ]]; then
    echo "Shared library not found: $library" >&2
    echo "Build it with: cmake --build build-dg2 --target AilaShared" >&2
    exit 1
fi
if [[ ! -d $model ]]; then
    echo "Model directory not found: $model" >&2
    exit 1
fi

exec python3 "$repo/tools/server/linux_chat.py" \
    --library "$library" --model "$model" \
    --port "$port" --max-seq "$max_seq" "$@"
