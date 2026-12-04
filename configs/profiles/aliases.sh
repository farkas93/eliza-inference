# Profile alias mappings.
# Each line: alias|alias|alias -> canonical_profile
# Source is case statement patterns used by resolve_profile_path in common.sh.

# Prefix stripping aliases (service name prefix -> category folder)
# These are handled inline in resolve_profile_path, not here.

# Canonical alias mappings (shorthand -> full profile path)
case "$profile" in
  medium/qwen36-35b-a3b-llamacpp-256k|medium/eliza-medium-qwen36-35b-a3b-llamacpp-256k|medium/qwen36-35b-a3b-llamacpp-200k-experimental|medium/eliza-medium-qwen36-35b-a3b-llamacpp-200k-experimental) profile="medium/qwen3.6-35b-a3b-q4-llamacpp-256k" ;;
  medium/gemma4-26b-a4b-llamacpp-256k-experimental|medium/eliza-medium-gemma4-26b-a4b-llamacpp-256k-experimental) profile="medium/gemma4-26b-a4b-q4-llamacpp-256k" ;;
  medium/vllm-smoke-tinyllama|medium/eliza-medium-vllm-smoke-tinyllama) profile="medium/tinyllama-1_1b-vllm-2k" ;;
  medium/deepseek-v4-flash-ds4-256k|medium/eliza-medium-deepseek-v4-flash-ds4-256k) profile="medium/deepseek-v4-flash-ds4-256k" ;;
  medium/glm-5.3-flash-ds4|medium/eliza-medium-glm-5.3-flash-ds4|medium/glm53-flash-ds4|medium/eliza-medium-glm53-flash-ds4) profile="medium/glm-5.3-flash-ds4-256k" ;;
  medium/glm-5.3-flash-ds4-shared|medium/eliza-medium-glm-5.3-flash-ds4-shared) profile="medium/glm-5.3-flash-ds4-32k" ;;
  medium/qwen3.8-flash-next-flash|medium/eliza-medium-qwen3.8-flash-next-flash|medium/qwen3.8-flash-next-docker|medium/eliza-medium-qwen3.8-flash-next-docker) profile="medium/qwen3.8-flash-next-flash-docker-500k" ;;
  medium/qwen3.8-flash-next-flash-native|medium/qwen3.8-flash-next-docker-native) profile="medium/qwen3.8-flash-next-flash-docker-262k" ;;
  medium/qwen3.8-flash-next-flash-1m|medium/qwen3.8-flash-next-docker-1m) profile="medium/qwen3.8-flash-next-flash-docker-1m" ;;
  medium/qwen3.8-flash-next-ds4dfm|medium/eliza-medium-qwen3.8-flash-next-ds4dfm) profile="medium/qwen3.8-flash-next-ds4dfm-262k" ;;
  medium/qwen3.8-flash-next-ds4dfm-524k|medium/eliza-medium-qwen3.8-flash-next-ds4dfm-524k) profile="medium/qwen3.8-flash-next-ds4dfm-524k" ;;
  medium/qwen3-coder-next-llamacpp|medium/eliza-medium-qwen3-coder-next-llamacpp) profile="medium/qwen3-coder-next-ud-q4-k-m-llamacpp-256k" ;;
  medium/qwen3-coder-next-sglang|medium/eliza-medium-qwen3-coder-next-sglang) profile="medium/qwen3-coder-next-sglang-256k" ;;
  medium/qwen3.6-27b-nvfp4-vllm|medium/eliza-medium-qwen3.6-27b-nvfp4-vllm) profile="medium/qwen3.6-27b-nvfp4-vllm-256k" ;;
  medium/qwen3.6-27b-nvfp4-sglang|medium/eliza-medium-qwen3.6-27b-nvfp4-sglang) profile="medium/qwen3.6-27b-nvfp4-sglang-256k" ;;
  medium/qwen3.8-flash-next|medium/eliza-medium-qwen3.8-flash-next|medium/qwen3.8-flash-next-llamacpp|medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp) profile="medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k" ;;
  medium/qwen3.8-flash-next-ud-q4-k-xl-llamacpp) profile="medium/qwen3.8-flash-next-ud-q4-k-xl-llamacpp-256k" ;;
  medium/qwen3.8-flash-next-ud-iq3-xxs-llamacpp-mtp) profile="medium/qwen3.8-flash-next-ud-iq3-xxs-llamacpp-mtp-256k" ;;
  medium/qwen3.8-27b-fp8-sglang|medium/eliza-medium-qwen3.8-27b-fp8-sglang) profile="medium/qwen3.8-27b-fp8-sglang-256k" ;;
  medium/qwen3.8-27b-ud-q4-k-xl-llamacpp|medium/eliza-medium-qwen3.8-27b-ud-q4-k-xl-llamacpp) profile="medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k" ;;
  medium/qwen38-desktop|medium/qwen38-desktop-192k|medium/eliza-medium-qwen38-desktop) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-192k" ;;
  medium/qwen38-desktop-160k) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-160k" ;;
  medium/qwen38-desktop-256k|medium/qwen38-desktop-256k-vq4) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-256k-vq4" ;;
  medium/qwen38-desktop-2x96k) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-2x96k" ;;
  medium/qwen38-desktop-4x32k) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-4x32k" ;;
  medium/qwen38-desktop-16k|medium/qwen38-desktop-turbo) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-16k-turbo" ;;
  medium/qwen4-35b-a3b-llamacpp-256k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-256k|medium/qwen4-desktop|medium/eliza-medium-qwen4-desktop) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-256k" ;;
  medium/qwen4-35b-a3b-llamacpp-96k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-96k|medium/qwen4-desktop-96k|medium/eliza-medium-qwen4-desktop-96k) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-96k" ;;
  medium/qwen4-35b-a3b-llamacpp-128k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-128k|medium/qwen4-desktop-128k|medium/eliza-medium-qwen4-desktop-128k) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-128k" ;;
  medium/qwen4-35b-a3b-llamacpp-192k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-192k|medium/qwen4-desktop-192k|medium/eliza-medium-qwen4-desktop-192k) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-192k" ;;
  medium/qwen3.5-122b-a10b-nvfp4-vllm|medium/eliza-medium-qwen3.5-122b-a10b-nvfp4-vllm) profile="medium/qwen3.5-122b-a10b-nvfp4-vllm-256k" ;;
  medium/qwen3.5-122b-a10b-nvfp4-sglang|medium/eliza-medium-qwen3.5-122b-a10b-nvfp4-sglang) profile="medium/qwen3.5-122b-a10b-nvfp4-sglang-256k" ;;
  medium/qwen3.5-122b-a10b-mxfp4-sglang|medium/eliza-medium-qwen3.5-122b-a10b-mxfp4-sglang) profile="medium/qwen3.5-122b-a10b-mxfp4-moe-sglang-256k" ;;
  medium/qwen3.5-122b-a10b-nvfp4-txn545-sglang|medium/eliza-medium-qwen3.5-122b-a10b-nvfp4-txn545-sglang) profile="medium/qwen3.5-122b-a10b-nvfp4-txn545-sglang-256k" ;;
  medium/qwen3.5-122b-a10b-mxfp4-moe-llamacpp|medium/eliza-medium-qwen3.5-122b-a10b-mxfp4-moe-llamacpp) profile="medium/qwen3.5-122b-a10b-mxfp4-moe-llamacpp-256k" ;;
  small/gemma4-e2b-fast|small/eliza-small-gemma4-e2b-fast) profile="small/gemma4-e2b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-quality|small/eliza-small-gemma4-e4b-quality) profile="small/gemma4-e4b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-long|small/eliza-small-gemma4-e4b-long) profile="small/gemma4-e4b-q4-llamacpp-128k" ;;
  small/gemma4-12b-quality|small/eliza-small-gemma4-12b-quality) profile="small/gemma4-12b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-vllm-experimental|small/eliza-small-gemma4-e4b-vllm-experimental) profile="small/gemma4-e4b-vllm-8k" ;;
  small/gemma3-4b-stable|small/eliza-small-gemma3-4b-stable) profile="small/gemma3-4b-q4-llamacpp-8k" ;;
  small/qwen3.5-2b|small/eliza-small-qwen3.5-2b) profile="small/qwen3.5-2b-ud-q4-k-xl-llamacpp-128k" ;;
  small/qwen3.5-4b|small/eliza-small-qwen3.5-4b) profile="small/qwen3.5-4b-ud-q4-k-xl-llamacpp-128k" ;;
esac
