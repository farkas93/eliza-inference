#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

load_host_defaults() {
  local file="$1"
  local key
  local -a host_keys=()
  while IFS= read -r key; do
    [[ -n "$key" ]] && host_keys+=("$key")
  done < <(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file")

  # Host files carry defaults only: values already set by .env or the caller win.
  declare -A host_previous=()
  if ((${#host_keys[@]} > 0)); then
    for key in "${host_keys[@]}"; do
      if [[ -n "${!key+set}" ]]; then
        host_previous["$key"]="${!key}"
      fi
    done
  fi

  # shellcheck disable=SC1090
  source "$file"

  if ((${#host_previous[@]} > 0)); then
    for key in "${!host_previous[@]}"; do
      printf -v "$key" '%s' "${host_previous[$key]}"
    done
  fi
}

load_env() {
  if [[ -f "$ROOT_DIR/.env" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.env"
  fi
  if [[ -f "$ROOT_DIR/.runtime/control-install.env" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.runtime/control-install.env"
  fi

  ELIZA_HOSTS_DIR="${ELIZA_HOSTS_DIR:-$ROOT_DIR/configs/hosts}"
  if [[ -z "${ELIZA_HOST:-}" ]]; then
    ELIZA_HOST="$(detect_eliza_host)"
  fi
  if [[ -n "${ELIZA_HOST:-}" ]]; then
    host_profile_file="$ELIZA_HOSTS_DIR/${ELIZA_HOST}.env"
    if [[ -f "$host_profile_file" ]]; then
      load_host_defaults "$host_profile_file"
    fi
  fi
  ELIZA_STACK_CONFIG="${ELIZA_STACK_CONFIG:-}"

  MODEL_HOME="${MODEL_HOME:-$HOME/models}"
  HF_HOME="${HF_HOME:-$MODEL_HOME/huggingface}"
  LLAMA_CACHE="${LLAMA_CACHE:-$MODEL_HOME/llama}"
  LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
  RUNTIME_STATE_FILE="${RUNTIME_STATE_FILE:-$ROOT_DIR/.runtime/service_profiles.json}"
  SERVICE_RECIPE_STATE="${SERVICE_RECIPE_STATE:-$(dirname "$RUNTIME_STATE_FILE")/service_recipes.json}"
  SERVICE_SUPERVISOR_DIR="${SERVICE_SUPERVISOR_DIR:-$ROOT_DIR/.runtime}"
  ELIZA_ENVIRONMENT_STATE="${ELIZA_ENVIRONMENT_STATE:-$ROOT_DIR/.runtime/environment.json}"
  ELIZA_VENV_DIR="${ELIZA_VENV_DIR:-$ROOT_DIR/.venvs}"
  BASE_VENV="${BASE_VENV:-$ELIZA_VENV_DIR/base}"
  STT_VENV="${STT_VENV:-$ELIZA_VENV_DIR/stt}"
  TTS_VENV="${TTS_VENV:-$ELIZA_VENV_DIR/tts}"
  VLLM_VENV="${VLLM_VENV:-$ELIZA_VENV_DIR/vllm}"
  SGLANG_VENV="${SGLANG_VENV:-$ELIZA_VENV_DIR/sglang}"
  VOCODE_VENV="${VOCODE_VENV:-$ELIZA_VENV_DIR/vocode}"
  DEFAULT_HOST="${DEFAULT_HOST:-0.0.0.0}"
  ELIZA_MEDIUM_PORT="${ELIZA_MEDIUM_PORT:-8001}"
  ELIZA_SMALL_PORT="${ELIZA_SMALL_PORT:-8002}"
  STT_PORT="${STT_PORT:-8011}"
  TTS_PORT="${TTS_PORT:-8012}"
  VOCODE_BRIDGE_PORT="${VOCODE_BRIDGE_PORT:-8021}"
  VLLM_BIN="${VLLM_BIN:-$VLLM_VENV/bin/vllm}"
  LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}"
  LLAMA_CPP_BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-$LLAMA_CPP_DIR/build}"
  LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$LLAMA_CPP_BUILD_DIR/bin/llama-server}"
  LLAMA_MTP_DIR="${LLAMA_MTP_DIR:-$HOME/src/llama.cpp-qwen-mtp}"
  LLAMA_MTP_SERVER_BIN="${LLAMA_MTP_SERVER_BIN:-$LLAMA_MTP_DIR/build/bin/llama-server}"
  LLAMA_QWEN4_MTP_DIR="${LLAMA_QWEN4_MTP_DIR:-$HOME/src/llama.cpp-qwen4-mtp}"
  LLAMA_QWEN4_MTP_SERVER_BIN="${LLAMA_QWEN4_MTP_SERVER_BIN:-$LLAMA_QWEN4_MTP_DIR/build/bin/llama-server}"
  # Experimental preview, temporary: Dory2.0 fork runtime (llamacpp-runtimes.sh).
  LLAMA_DORY_DIR="${LLAMA_DORY_DIR:-$HOME/src/llama.cpp-dory}"
  LLAMA_DORY_SERVER_BIN="${LLAMA_DORY_SERVER_BIN:-$LLAMA_DORY_DIR/build/bin/llama-server}"
  PIPER_BIN="${PIPER_BIN:-$TTS_VENV/bin/piper}"
  if [[ "$PIPER_BIN" == "piper" && -x "$TTS_VENV/bin/piper" ]]; then
    PIPER_BIN="$TTS_VENV/bin/piper"
  fi

  export MODEL_HOME HF_HOME LLAMA_CACHE LOG_DIR RUNTIME_STATE_FILE ELIZA_VENV_DIR BASE_VENV STT_VENV TTS_VENV VLLM_VENV SGLANG_VENV VOCODE_VENV DEFAULT_HOST ELIZA_MEDIUM_PORT ELIZA_SMALL_PORT STT_PORT TTS_PORT VOCODE_BRIDGE_PORT VLLM_BIN LLAMA_CPP_DIR LLAMA_CPP_BUILD_DIR LLAMA_SERVER_BIN LLAMA_MTP_DIR LLAMA_MTP_SERVER_BIN LLAMA_QWEN4_MTP_DIR LLAMA_QWEN4_MTP_SERVER_BIN LLAMA_DORY_DIR LLAMA_DORY_SERVER_BIN PIPER_BIN
  export SERVICE_SUPERVISOR_DIR
  export ELIZA_HOST ELIZA_HOSTS_DIR ELIZA_HOST_ID ELIZA_HOST_LABEL ELIZA_HOST_CLASS ELIZA_HOST_MIN_VRAM_MIB ELIZA_STACK_CONFIG
  export ELIZA_ENVIRONMENT_STATE ELIZA_TRAINING_ENABLED ELIZA_SLURM_ADMIN_PREFIX ELIZA_SLURM_PARTITION ELIZA_SLURM_NODE
  export ELIZA_SLURM_REST_URL ELIZA_SLURM_READY_TIMEOUT_SECONDS
  export ELIZA_SLURM_USER ELIZA_SLURM_TOKEN_LIFESPAN
}

detect_eliza_host() {
  local venv_dir="${ELIZA_VENV_DIR:-$ROOT_DIR/.venvs}"
  local python_bin=""
  if [[ -x "$venv_dir/base/bin/python" ]]; then
    python_bin="$venv_dir/base/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
  else
    return 0
  fi
  "$python_bin" "$ROOT_DIR/scripts/lib/host_detect.py" "$ROOT_DIR/configs/hosts" 2>/dev/null || true
}

stack_config_path() {
  local value="${1:-configs/eliza-stack.toml}"
  if [[ "$value" = /* ]]; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "$ROOT_DIR/$value"
  fi
}

service_control_python() {
  if [[ -x "$BASE_VENV/bin/python" ]]; then
    printf '%s\n' "$BASE_VENV/bin/python"
  else
    command -v python3
  fi
}

venv_python() {
  local service="$1"
  case "$service" in
    base) echo "$BASE_VENV/bin/python" ;;
    stt) echo "$STT_VENV/bin/python" ;;
    tts) echo "$TTS_VENV/bin/python" ;;
    vllm|eliza-medium|eliza-small-vllm) echo "$VLLM_VENV/bin/python" ;;
    sglang|eliza-medium-sglang) echo "$SGLANG_VENV/bin/python" ;;
    vocode|vocode-bridge) echo "$VOCODE_VENV/bin/python" ;;
    *) echo "$BASE_VENV/bin/python" ;;
  esac
}

ensure_venv() {
  local path="$1"
  if [[ ! -x "$path/bin/python" ]]; then
    uv venv "$path"
  fi
}

run_base_python() {
  "$BASE_VENV/bin/python" "$@"
}

runtime_state() {
  if [[ -x "$BASE_VENV/bin/python" ]]; then
    "$BASE_VENV/bin/python" "$ROOT_DIR/scripts/lib/runtime_state.py" "$@"
  elif command -v python3 >/dev/null 2>&1; then
    python3 "$ROOT_DIR/scripts/lib/runtime_state.py" "$@"
  elif command -v python >/dev/null 2>&1; then
    python "$ROOT_DIR/scripts/lib/runtime_state.py" "$@"
  else
    uv run --project "$ROOT_DIR" python "$ROOT_DIR/scripts/lib/runtime_state.py" "$@"
  fi
}

usage_service_profile() {
  local command_name="$1"
  cat <<USAGE
Usage: ./scripts/$command_name <service> [--profile <profile-name>]

Examples:
  ./scripts/$command_name eliza-medium --profile medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k
  ./scripts/$command_name eliza-small --profile small/gemma4-e2b-q4-llamacpp-8k
USAGE
}

resolve_profile_path() {
  local profile="$1"
  local candidate

  candidate="$ROOT_DIR/configs/profiles/$profile.env"
  if [[ -f "$candidate" ]]; then
    echo "$candidate"
    return 0
  fi

  case "$profile" in
    eliza-medium-*) profile="medium/${profile#eliza-medium-}" ;;
    eliza-small-*) profile="small/${profile#eliza-small-}" ;;
    stt-*) profile="stt/${profile#stt-}" ;;
    tts-*) profile="tts/${profile#tts-}" ;;
    vocode-bridge-*) profile="vocode/${profile#vocode-}" ;;
    voice-assistant-*) profile="voice/${profile#voice-}" ;;
  esac

  # Load alias mappings from external file for maintainability
  alias_file="$ROOT_DIR/configs/profiles/aliases.sh"
  if [[ -f "$alias_file" ]]; then
    # shellcheck disable=SC1090
    source "$alias_file"
  fi

  candidate="$ROOT_DIR/configs/profiles/$profile.env"
  if [[ -f "$candidate" ]]; then
    echo "$candidate"
    return 0
  fi

  return 1
}

parse_service_profile() {
  SERVICE="${1:-}"
  PROFILE=""
  shift || true

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --profile)
        PROFILE="${2:-}"
        shift 2
        ;;
      -h|--help)
        usage_service_profile "${COMMAND_NAME:-start}"
        exit 0
        ;;
      *)
        echo "Unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  if [[ -z "$SERVICE" ]]; then
    usage_service_profile "${COMMAND_NAME:-start}"
    exit 2
  fi

  if [[ -z "$PROFILE" ]]; then
    live_profile="$(runtime_state get --state "$RUNTIME_STATE_FILE" --service "$SERVICE" 2>/dev/null || true)"
    if [[ -n "$live_profile" ]]; then
      PROFILE="$live_profile"
    else
      default_profile_var="DEFAULT_PROFILE_${SERVICE//-/_}"
      host_default_profile="${!default_profile_var:-}"
      if [[ -n "$host_default_profile" ]]; then
        PROFILE="$host_default_profile"
      else
        case "$SERVICE" in
          eliza-medium) PROFILE="medium/qwen4-35b-a3b-ud-iq4-xs-128gb-256k" ;;
          eliza-small) PROFILE="small/gemma4-e4b-q4-llamacpp-128k" ;;
          stt) PROFILE="stt/faster-whisper-small-cpu" ;;
          tts) PROFILE="tts/piper-lessac" ;;
          voice-assistant) PROFILE="voice/assistant-local" ;;
          vocode-bridge) PROFILE="vocode/bridge-small" ;;
          *)
            echo "No default profile for service: $SERVICE" >&2
            exit 2
            ;;
        esac
      fi
    fi
  fi

  PROFILE_PATH="$(resolve_profile_path "$PROFILE" || true)"
  if [[ -z "$PROFILE_PATH" ]]; then
    echo "Profile not found under configs/profiles: $PROFILE" >&2
    exit 1
  fi

  SERVICE_DIR="$ROOT_DIR/services/$SERVICE"
  if [[ ! -d "$SERVICE_DIR" ]]; then
    echo "Service not found: $SERVICE_DIR" >&2
    exit 1
  fi

  if [[ "$SERVICE" == eliza-* ]]; then
    SESSION_NAME="$SERVICE"
  else
    SESSION_NAME="eliza-$SERVICE"
  fi
  LOG_FILE="$LOG_DIR/$SERVICE.log"
  export SERVICE PROFILE PROFILE_PATH SERVICE_DIR SESSION_NAME LOG_FILE
}

source_profile() {
  load_env
  set -a
  # shellcheck disable=SC1090
  source "$PROFILE_PATH"
  set +a
}

require_command() {
  local name="$1"
  if ! command -v "$name" >/dev/null 2>&1; then
    echo "Missing required command: $name" >&2
    return 1
  fi
}

tmux_has_session() {
  tmux has-session -t "$SESSION_NAME" >/dev/null 2>&1
}

service_base_url() {
  source_profile
  echo "http://127.0.0.1:${PORT}/v1"
}

service_model_name() {
  source_profile
  echo "${MODEL_NAME:-${MODEL_ID:-${MODEL_FILE:-local-model}}}"
}
