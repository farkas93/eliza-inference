# Troubleshooting

## Service Does Not Start

Check the tmux session and logs:

```bash
./scripts/status eliza-small
./scripts/logs eliza-small
```

## Port Already In Use

Run:

```bash
./scripts/doctor
```

Change `.env` or the profile port if needed.

## llama.cpp Missing

Run:

```bash
./scripts/setup llamacpp
```

The installer clones or updates llama.cpp under `~/src/llama.cpp`, installs common apt build prerequisites when possible, and builds CUDA-enabled `llama-server`, `llama-cli`, `llama-mtmd-cli`, and `llama-quantize`.

If CMake configuration fails, confirm CUDA/toolkit visibility:

```bash
nvidia-smi
which nvcc || true
```

If the source checkout has local changes, either commit/stash them, use another directory, or skip updates:

```bash
./scripts/setup llamacpp --no-update
```

If the build cache is stale, rebuild from a clean build directory:

```bash
./scripts/setup llamacpp --clean
```

Serving, the TUI, and export jobs always resolve `llama-server` from that checkout (`$LLAMA_CPP_DIR/build/bin/llama-server`, default `~/src/llama.cpp/build/bin`). A `llama-server` elsewhere on `PATH` is never used; `LLAMA_SERVER_BIN` in `.env` is only an override for an unusual binary location and should normally be absent. Re-running `./scripts/setup llamacpp` pulls the latest mainline and rebuilds whenever the checkout moved; only an unchanged checkout with a complete build directory is skipped.

## GGUF Export Job Cannot Read The llama.cpp Checkout

Conversion and quantization run as the Slurm job account, not as the control daemon user. A `PermissionError` naming a checkout path such as `/home/<you>/src/llama.cpp` means `eliza-slurm` cannot traverse it. `./scripts/doctor` reports the blocked path and mode:

```bash
./scripts/doctor
```

Move the export runtime into a group-accessible checkout and rebuild there:

```bash
./scripts/setup llamacpp --shared
```

That records the new `LLAMA_CPP_DIR` and `LLAMA_SERVER_BIN` in `.env`. Restart the control daemon so serving and the `/slurm` advertisement pick it up, then start a new export; the failed run produced no model.

## vLLM Missing Or Broken

Run:

```bash
./scripts/setup vllm
```

The vLLM installer creates `.venvs/vllm`, and service launchers default to `.venvs/vllm/bin/vllm`. Set `VLLM_BIN` in `.env` only if you want to override that path.

If logs show `exec: vllm: not found`, rerun with the updated launchers or set an explicit binary path in `.env`:

```bash
VLLM_BIN="/path/to/vllm"
```

If vLLM exits with a `tokenizers`/`transformers` version error, rerun `./scripts/setup vllm` after pulling the latest installer changes. This only affects `.venvs/vllm`.

If vLLM exits while inspecting a model architecture with `fatal error: Python.h: No such file or directory`, Triton is compiling a runtime CUDA helper and Python development headers are missing. Install native build prerequisites, then rerun verification:

```bash
sudo apt-get update
sudo apt-get install -y build-essential python3.12-dev
./scripts/setup vllm --no-install
```

Use the `pythonX.Y-dev` package matching the Python version printed by `./scripts/setup vllm`.

If vLLM exits with `FileNotFoundError: No such file or directory: 'ninja'`, FlashInfer is JIT-compiling a sampler/kernel and cannot find Ninja. Pull the latest repo and rerun:

```bash
./scripts/setup vllm
```

The installer now installs `ninja` into `.venvs/vllm`, and service launchers prepend `.venvs/vllm/bin` to `PATH` so FlashInfer subprocesses can find it.

On DGX Spark, vLLM wheels and torch builds can be architecture-sensitive. Prefer a known-good wheel/container for your current OS image if the direct install fails.

If install succeeds but verification fails with `torch CUDA is not available`, the installed Torch stack is not GPU-ready for this machine. Check:

```bash
nvidia-smi
.venvs/vllm/bin/python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

To rerun verification without reinstalling packages:

```bash
./scripts/setup vllm --no-install
```

If a pre-release vLLM is needed for GB10 support:

```bash
./scripts/setup vllm --pre
```

## Gemma 4 Audio Issues

Use a recent llama.cpp build. Prefer `mmproj-BF16.gguf` for Gemma 4 audio. Start with text-only smoke tests before direct audio tests.

## Piper TTS Missing Or Broken

Install and verify Piper with:

```bash
./scripts/setup tts --backend piper --profile tts/piper-lessac
```

If the installer succeeds but the TTS service fails, make sure `.venvs/tts/bin/piper` exists or set `PIPER_BIN` in `.env`, then restart the service:

```bash
./scripts/restart tts --profile tts/piper-lessac
./scripts/smoke-test tts --profile tts/piper-lessac
```

If synthesis fails, verify the voice files exist:

```bash
ls -lh ~/models/tts/piper-voices/en/en_US/lessac/medium/
```

The expected files are:

```text
en_US-lessac-medium.onnx
en_US-lessac-medium.onnx.json
```

## faster-whisper CUDA Not Available

If STT returns this error:

```text
This CTranslate2 package was not compiled with CUDA support
```

the installed CTranslate2 wheel is CPU-only. Use the CPU STT profile:

```bash
./scripts/stop stt --profile stt/faster-whisper-small
./scripts/start stt --profile stt/faster-whisper-small-cpu
./scripts/smoke-test stt --profile stt/faster-whisper-small-cpu
```

For the full voice pipeline, `voice/assistant-local` now expects `whisper-small` by default. GPU STT should be treated as a later optimization via CUDA-enabled CTranslate2 or a whisper.cpp backend.

## Qwen OOM

Try profiles in this order:

```text
medium/qwen4-35b-a3b-ud-iq4-xs-128gb-256k
medium/qwen4-35b-a3b-ud-iq4-xs-24gb-128k
medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
medium/qwen3.8-27b-fp8-sglang-256k
medium/qwen3.6-27b-nvfp4-sglang-256k
```

Stop `eliza-small` before testing larger `eliza-medium` profiles.

If Qwen hangs during vLLM model load with no API port listening, switch to the SGLang default or llama.cpp fallback. The vLLM profiles remain experimental on GB10.

If vLLM remains unreliable, clean it up and use the llama.cpp Qwen profile:

```bash
./scripts/cleanup-vllm
./scripts/download-models eliza-medium --profile medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
./scripts/start eliza-medium --profile medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
```
