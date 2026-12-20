#!/usr/bin/env bash
set -euo pipefail

case "${BACKEND:-llamacpp}" in
  llamacpp)
    exec "$(dirname "$0")/start-llamacpp.sh"
    ;;
  vllm)
    exec "$(dirname "$0")/start-vllm.sh"
    ;;
  basalt)
    exec "$(dirname "$0")/start-basalt.sh"
    ;;
  *)
    echo "Unsupported eliza-small backend: ${BACKEND:-}" >&2
    exit 2
    ;;
esac
