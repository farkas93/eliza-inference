# Profile alias mappings.
# Each line: alias|alias|alias -> canonical_profile
# Source is case statement patterns used by resolve_profile_path in common.sh.

# Prefix stripping aliases (service name prefix -> category folder)
# These are handled inline in resolve_profile_path, not here.

# Canonical alias mappings (shorthand -> full profile path)
case "$profile" in
  medium/qwen3.6-27b-nvfp4-sglang|medium/eliza-medium-qwen3.6-27b-nvfp4-sglang) profile="medium/qwen3.6-27b-nvfp4-sglang-256k" ;;
  medium/qwen3.8-flash-next|medium/eliza-medium-qwen3.8-flash-next|medium/qwen3.8-flash-next-llamacpp|medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp) profile="medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k" ;;
  medium/qwen3.8-flash-next-ud-iq3-xxs-llamacpp-mtp) profile="medium/qwen3.8-flash-next-ud-iq3-xxs-llamacpp-mtp-256k" ;;
  medium/qwen3.8-27b-fp8-sglang|medium/eliza-medium-qwen3.8-27b-fp8-sglang) profile="medium/qwen3.8-27b-fp8-sglang-256k" ;;
  medium/qwen3.8-27b-ud-q4-k-xl-llamacpp|medium/eliza-medium-qwen3.8-27b-ud-q4-k-xl-llamacpp) profile="medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k" ;;
  medium/qwen38-desktop|medium/qwen38-desktop-192k|medium/eliza-medium-qwen38-desktop) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-192k" ;;
  medium/qwen38-desktop-256k|medium/qwen38-desktop-256k-vq4) profile="medium/qwen3.8-27b-ud-iq4-xs-24gb-256k-vq4" ;;
  medium/qwen4-35b-a3b-llamacpp-256k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-256k|medium/qwen4-desktop|medium/eliza-medium-qwen4-desktop) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-256k" ;;
  medium/qwen4-35b-a3b-llamacpp-128k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-128k|medium/qwen4-desktop-128k|medium/eliza-medium-qwen4-desktop-128k) profile="medium/qwen4-35b-a3b-ud-iq4-xs-24gb-128k" ;;
  medium/qwen4-35b-a3b-llamacpp-spark-256k|medium/eliza-medium-qwen4-35b-a3b-llamacpp-spark-256k|medium/qwen4-spark|medium/eliza-medium-qwen4-spark) profile="medium/qwen4-35b-a3b-ud-iq4-xs-128gb-256k" ;;
  medium/qwen4-basalt|medium/eliza-medium-qwen4-basalt) profile="medium/qwen4-35b-a3b-basalt-nvfp4-256k" ;;
  medium/muse-glimmer-basalt|medium/muse-glimmer-1.5-basalt|medium/eliza-medium-muse-glimmer-basalt) profile="medium/muse-glimmer-1.5-basalt-nvfp4-256k" ;;
  medium/muse-glimmer-1.5-ud-q4-k-xl|medium/muse-desktop|medium/eliza-medium-muse-desktop) profile="medium/muse-glimmer-1.5-30b-ud-q4-k-xl-llamacpp-256k" ;;
  # Experimental preview, temporary: Dory2.0 fork runtime (docs/desktop-node.md).
  medium/dory-2.0-4b|medium/dory-desktop|medium/eliza-medium-dory-desktop) profile="medium/dory-2.0-4b-bf16-llamacpp-256k" ;;
  medium/mistral-5-nano-basalt|medium/mistral5-basalt|medium/eliza-medium-mistral-5-nano-basalt) profile="medium/mistral-5-nano-basalt-mxfp4-256k" ;;
  small/gemma-4-26b-basalt|small/gemma4-26b-basalt|small/eliza-small-gemma-4-26b-basalt) profile="small/gemma-4-26b-a4b-basalt-fp8-128k" ;;
  small/gemma4-e2b-fast|small/eliza-small-gemma4-e2b-fast) profile="small/gemma4-e2b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-quality|small/eliza-small-gemma4-e4b-quality) profile="small/gemma4-e4b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-long|small/eliza-small-gemma4-e4b-long) profile="small/gemma4-e4b-q4-llamacpp-128k" ;;
  small/gemma4-12b-quality|small/eliza-small-gemma4-12b-quality) profile="small/gemma4-12b-q4-llamacpp-8k" ;;
  small/gemma4-e4b-vllm-experimental|small/eliza-small-gemma4-e4b-vllm-experimental) profile="small/gemma4-e4b-vllm-8k" ;;
  small/gemma3-4b-stable|small/eliza-small-gemma3-4b-stable) profile="small/gemma3-4b-q4-llamacpp-8k" ;;
  small/qwen3.5-2b|small/eliza-small-qwen3.5-2b) profile="small/qwen3.5-2b-ud-q4-k-xl-llamacpp-128k" ;;
  small/qwen3.5-4b|small/eliza-small-qwen3.5-4b) profile="small/qwen3.5-4b-ud-q4-k-xl-llamacpp-128k" ;;
  # Experimental preview, temporary: Dory2.0 fork runtime (docs/desktop-node.md).
  small/dory-2.0-4b|small/dory-voice|small/eliza-small-dory-2.0-4b) profile="small/dory-2.0-4b-bf16-llamacpp-128k" ;;
  vocode/bridge-local) profile="vocode/bridge-small" ;;
esac
