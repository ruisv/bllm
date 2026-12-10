#!/usr/bin/env bash
# bllm-serve entrypoint: optional BPU performance mode, then launch uvicorn.
set -euo pipefail

# Optional BPU performance mode. Needs --privileged + a writable /dev/mem. Prefer
# doing this once on the HOST; this is a convenience for self-contained deploys.
# The two register writes are what D-Robotics' set_performance_mode.sh does, and
# that script writes them on an RDK S100P only (it reads the board ID and exits on
# any other board), so this does the same: on an S100 or S600 it writes nothing.
# On an S600 the BPU clocks follow /sys/class/devfreq/*.bpu/governor — set that on
# the host (docs/MODELS). BLLM_PERF_REGS="addr0 addr1" overrides the addresses and
# skips the board check.
if [ "${BLLM_PERF_MODE:-0}" = "1" ]; then
    regs="${BLLM_PERF_REGS:-0x2b047000 0x2b047004}"
    board=$( (cat /proc/device-tree/model 2>/dev/null || true) | tr -d '\000')
    if [ ! -w /dev/mem ]; then
        echo "[entrypoint] WARN: perf mode requested but /dev/mem not writable (need --privileged)"
    elif [ -z "${BLLM_PERF_REGS:-}" ] && [[ "$board" != *S100P* ]]; then
        echo "[entrypoint] WARN: perf mode skipped: its register writes are for an RDK S100P," \
             "this board is '${board:-unknown}' (set performance mode on the host, see docs/MODELS)"
    else
        for r in $regs; do busybox devmem "$r" 32 0x99 || true; done
        echo "[entrypoint] BPU performance mode set ($regs)"
    fi
fi

if [ -z "${BLLM_MODEL:-}" ] && [ -z "${BLLM_ASR_MODEL:-}" ]; then
    echo "[entrypoint] ERROR: neither BLLM_MODEL (a chat model) nor BLLM_ASR_MODEL (a Qwen3-ASR" \
         "package) is set — mount a model and point one of them at it" >&2
    exit 1
fi

exec uvicorn server:app \
    --host "${BLLM_HOST:-0.0.0.0}" \
    --port "${BLLM_PORT:-8866}" \
    --workers 1
