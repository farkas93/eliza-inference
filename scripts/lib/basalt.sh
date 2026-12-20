#!/usr/bin/env bash
set -euo pipefail

# Shared Basalt backend launcher, sourced by services/*/start-basalt.sh.
# Basalt serves the OpenAI (and Anthropic) API from a single .basalt pack;
# the launcher renders a version-2 config file from the profile env and
# stays attached to `basalt serve` so tmux, ./scripts/logs and the log file
# follow the engine lifecycle.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

basalt_python() {
  local venv="${BASE_VENV:-$ROOT_DIR/.venvs/base}"
  if [[ -x "$venv/bin/python" ]]; then
    printf '%s\n' "$venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    echo "python3 is required to render the Basalt config." >&2
    return 1
  fi
}

basalt_resolve_bin() {
  local bin="${BASALT_BIN:-}"
  if [[ -z "$bin" ]]; then
    bin="${BASALT_DIR:-$HOME/src/basalt}/bin/basalt"
  fi
  if [[ "$bin" != */* ]]; then
    if command -v "$bin" >/dev/null 2>&1; then
      bin="$(command -v "$bin")"
    fi
  fi
  if [[ ! -x "$bin" ]]; then
    echo "basalt engine not found: $bin" >&2
    echo "Install it with ./scripts/setup basalt, or set BASALT_BIN/BASALT_DIR." >&2
    return 1
  fi
  printf '%s\n' "$bin"
}

basalt_resolve_pack() {
  local path="${MODEL_PATH:-}"
  if [[ -z "$path" ]]; then
    path="${MODEL_DIR:?MODEL_DIR is required}/${MODEL_FILE:?MODEL_FILE is required}"
  fi
  if [[ ! -f "$path" ]]; then
    echo "basalt model pack not found: $path" >&2
    echo "Download it with ./scripts/download-models ${SERVICE:-<service>} --profile ${PROFILE:-<profile>}" >&2
    return 1
  fi
  printf '%s\n' "$path"
}

run_basalt_service() {
  local service="${SERVICE:?SERVICE is required}"
  local bin pack cfg
  bin="$(basalt_resolve_bin)"
  pack="$(basalt_resolve_pack)"

  local config_dir="${BASALT_CONFIG_DIR:-$ROOT_DIR/.runtime/basalt}"
  mkdir -p "$config_dir"
  cfg="$config_dir/$service.json"

  BASALT_PACK="$pack" \
  BASALT_ALIAS="${MODEL_NAME:-}" \
  BASALT_CONFIG_OUT="$cfg" \
    "$(basalt_python)" "$ROOT_DIR/scripts/lib/render_basalt_config.py"

  local -a cmd=("$bin" serve --config "$cfg")
  if [[ -n "${BASALT_PYTHON:-}" ]]; then
    cmd+=(--python "$BASALT_PYTHON")
  fi
  if [[ -n "${BASALT_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    local extra_args=(${BASALT_EXTRA_ARGS})
    cmd+=("${extra_args[@]}")
  fi

  echo "Starting $service basalt: pack=$pack config=$cfg serving on ${HOST:-0.0.0.0}:${PORT:-8001}"
  echo "The engine checks driver, GPU and cuBLAS at start; watch ./scripts/logs $service until it reports loaded."

  exec "${cmd[@]}"
}