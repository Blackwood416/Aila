#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PROBE_BIN=""
if [[ -x "$SCRIPT_DIR/AilaMultiGpuProbe" ]]; then
    PROBE_BIN="$SCRIPT_DIR/AilaMultiGpuProbe"
elif [[ -x "$SCRIPT_DIR/../../build-dg2/AilaMultiGpuProbe" ]]; then
    PROBE_BIN="$SCRIPT_DIR/../../build-dg2/AilaMultiGpuProbe"
elif [[ -x "$SCRIPT_DIR/../../build/AilaMultiGpuProbe" ]]; then
    PROBE_BIN="$SCRIPT_DIR/../../build/AilaMultiGpuProbe"
fi

if [[ -z "$PROBE_BIN" ]]; then
    echo "[ERROR] AilaMultiGpuProbe binary not found." >&2
    echo "Build from source with: g++ -O2 -std=c++17 MultiGpuProbe.cpp -lze_loader -pthread -o AilaMultiGpuProbe" >&2
    exit 1
fi

echo "Running AilaMultiGpuProbe (read-only Level Zero hardware probe)..."
"$PROBE_BIN" --report multigpu_probe_report.txt --json multigpu_probe_report.json "$@"

if command -v lspci >/dev/null 2>&1; then
    {
        echo ""
        echo "[Linux lspci GPU summary]"
        lspci -nn | grep -iE 'vga|display|3d' || true
    } >> multigpu_probe_report.txt
fi

echo ""
echo "[DONE] Reports saved in $SCRIPT_DIR:"
echo "  - multigpu_probe_report.txt"
echo "  - multigpu_probe_report.json"
echo "Please attach or paste them into the Aila GitHub Multi-GPU Call-for-Testing issue!"
