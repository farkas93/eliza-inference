#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-${LLAMA_CPP_BUILD_DIR:-${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}/build}/bin/llama-server}"
if [[ "${LLAMA_RUNTIME:-}" == "dory" ]]; then
  LLAMA_SERVER_BIN="${LLAMA_DORY_SERVER_BIN:-${LLAMA_DORY_DIR:-$HOME/src/llama.cpp-dory}/build/bin/llama-server}"
  echo "Warning: Dory2.0 is an experimental preview on the temporary pinned llama.cpp fork; mainline support is pending ggml-org/llama.cpp#32765 and #32766" >&2
fi
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR:?MODEL_DIR is required}/${MODEL_FILE:?MODEL_FILE is required}}"
MMPROJ_PATH="${MMPROJ_PATH:-}"

if [[ -z "$MMPROJ_PATH" && -n "${MMPROJ_FILE:-}" ]]; then
  MMPROJ_PATH="${MODEL_DIR:?MODEL_DIR is required}/$MMPROJ_FILE"
fi

cmd=(
  "$LLAMA_SERVER_BIN"
  -m "$MODEL_PATH"
  --host "${HOST:-0.0.0.0}"
  --port "${PORT:-8002}"
  --ctx-size "${CTX_SIZE:-8192}"
  --batch-size "${BATCH_SIZE:-512}"
  --ubatch-size "${UBATCH_SIZE:-512}"
)

N_GPU_LAYERS="${N_GPU_LAYERS:-999}"
if [[ "$N_GPU_LAYERS" != "auto" ]]; then
  cmd+=(--n-gpu-layers "$N_GPU_LAYERS")
fi

if [[ -n "$MMPROJ_PATH" && -f "$MMPROJ_PATH" ]]; then
  cmd+=(--mmproj "$MMPROJ_PATH")
elif [[ -n "$MMPROJ_PATH" ]]; then
  echo "Warning: mmproj file not found, starting text-only: $MMPROJ_PATH" >&2
fi

if [[ "${JINJA:-true}" == "true" ]]; then
  cmd+=(--jinja)
fi

if [[ "${LLAMA_RUNTIME:-}" == "dory" ]]; then
  cmd+=(--override-kv "dory2.num_loops=int:${DORY_LOOPS:-2},dory2.recurrent_kv_cache_mode=str:${DORY_KV_MODE:-last_loop}")
fi

if [[ -n "${REASONING:-}" ]]; then
  cmd+=(--reasoning "$REASONING")
fi

if [[ -n "${REASONING_BUDGET:-}" ]]; then
  cmd+=(--reasoning-budget "$REASONING_BUDGET")
fi

if [[ "${FLASH_ATTN:-auto}" == "off" ]]; then
  cmd+=(--flash-attn off)
elif [[ "${FLASH_ATTN:-auto}" == "on" ]]; then
  cmd+=(--flash-attn on)
fi

if [[ -n "${CACHE_TYPE_K:-}" ]]; then
  cmd+=(--cache-type-k "$CACHE_TYPE_K")
fi

if [[ -n "${CACHE_TYPE_V:-}" ]]; then
  cmd+=(--cache-type-v "$CACHE_TYPE_V")
fi

if [[ -n "${PARALLEL:-}" ]]; then
  cmd+=(--parallel "$PARALLEL")
fi

if [[ "${FIT:-}" == "off" ]]; then
  cmd+=(--fit off)
elif [[ "${FIT:-}" == "on" ]]; then
  cmd+=(--fit on)
fi

if [[ "${KV_UNIFIED:-}" == "on" ]]; then
  cmd+=(--kv-unified)
elif [[ "${KV_UNIFIED:-}" == "off" ]]; then
  cmd+=(--no-kv-unified)
fi

if [[ -n "${KV_UNIFIED_PER_SLOT:-}" ]]; then
  cmd+=(--kv-unified-per-slot "$KV_UNIFIED_PER_SLOT")
fi

if [[ -n "${FIT_TARGET:-}" ]]; then
  cmd+=(--fit-target "$FIT_TARGET")
fi

if [[ -n "${FIT_CTX:-}" ]]; then
  cmd+=(--fit-ctx "$FIT_CTX")
fi

if [[ -n "${THREADS:-}" ]]; then
  cmd+=(--threads "$THREADS")
fi

if [[ "${METRICS:-}" == "on" ]]; then
  cmd+=(--metrics)
fi

if [[ -n "${LLAMA_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<< "$LLAMA_EXTRA_ARGS"
  cmd+=("${extra_args[@]}")
fi

echo "Starting eliza-small llama.cpp: ${cmd[*]}"
exec "${cmd[@]}"
