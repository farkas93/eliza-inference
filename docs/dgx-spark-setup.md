# DGX Spark Setup

This repository targets DGX Spark first. It assumes a 128 GB unified-memory GB10 system with NVIDIA drivers, CUDA-capable runtimes, `uv`, and `tmux`.

## Model Storage

Default model storage is `~/models`.

Override with `.env`:

```bash
MODEL_HOME="/models"
HF_HOME="$MODEL_HOME/huggingface"
LLAMA_CACHE="$MODEL_HOME/llama"
```

Use `/models` only if you want a system-wide model directory and are prepared to manage permissions for your service user.

## First Checks

```bash
./scripts/doctor
```

The doctor checks common tools, NVIDIA visibility, default ports, model directory disk space, and Python availability.

## Stack Startup

The default stack is defined in:

```text
configs/eliza-stack.toml
```

See `docs/eliza-stack.md` for the config format and lifecycle commands.

Start everything enabled in that file:

```bash
./scripts/start-stack
```

Check status:

```bash
./scripts/status-stack
```

Smoke test the stack:

```bash
./scripts/smoke-test-stack
```

Stop everything in reverse order:

```bash
./scripts/stop-stack
```

## Installation

```bash
./install-cli
./scripts/setup prerequisites
./scripts/setup llamacpp
./scripts/setup sglang
./scripts/setup stt --profile stt/faster-whisper-small-cpu
./scripts/setup tts --backend piper --profile tts/piper-lessac
./scripts/setup vocode
```

`install-cli` installs a PATH-based `eliza-cli` launcher under `~/.local/bin` and adds `~/.local/bin` to `.bashrc`/`.zshrc` if needed.

`scripts/setup prerequisites` bootstraps `uv`, installs `git-lfs` through `apt` when `sudo` is available, and creates the lightweight base environment under `.venvs/base` for CLI helpers and smoke-test clients.

Runtime-heavy services use isolated environments so installers cannot prune or break each other:

```text
.venvs/base    # CLI helpers, model downloads, smoke-test clients
.venvs/stt     # FastAPI + faster-whisper
.venvs/tts     # FastAPI + piper-tts
.venvs/vllm    # vLLM + Torch
.venvs/sglang  # SGLang + Torch
.venvs/vocode  # FastAPI + websocket bridge transport dependencies
```

If `uv` is installed but not visible in the current shell, open a new shell or add `~/.local/bin` to `PATH` and rerun the command.

`install-llamacpp` builds a recent CUDA-enabled llama.cpp checkout under `~/src/llama.cpp`. It installs apt build prerequisites when `sudo` is available, configures CMake with `GGML_CUDA=ON` and `LLAMA_CURL=ON`, and builds `llama-server`, `llama-cli`, `llama-mtmd-cli`, and `llama-quantize`. A `llama-server` elsewhere on the host never skips the build: if the selected build directory is incomplete, the installer warns about the other binary and builds the missing targets anyway.

Useful options:

```bash
./scripts/setup llamacpp --clean
./scripts/setup llamacpp --no-update
./scripts/setup llamacpp --dir ~/src/llama.cpp
./scripts/setup llamacpp --shared
```

`--shared` uses the group-accessible checkout at `$ELIZA_SHARED_DIR/llama.cpp` (default `/opt/eliza`), gives it to the Slurm job group, records `LLAMA_CPP_DIR` in `.env`, and verifies that the job account can convert and quantize. Use it on hosts that run GGUF model-export jobs: a checkout inside a private home directory is unreadable by the `eliza-slurm` worker.

If the build succeeds and `llama-server` is not on `PATH`, add the printed `LLAMA_SERVER_BIN` line to `.env`.

`install-vllm` installs vLLM into `.venvs/vllm`, verifies package versions, imports Torch and vLLM, checks `torch.cuda.is_available()`, prints the detected CUDA device, and fails clearly if Torch cannot see the GPU. vLLM is currently experimental on GB10 in this repo; llama.cpp is the default runtime path.

`install-sglang` installs SGLang into `.venvs/sglang`, verifies package imports, checks CUDA visibility from Torch, and confirms SGLang CLI/module invocation.

To clean up vLLM attempts and return to the llama.cpp-first setup:

```bash
./scripts/cleanup-vllm
```

Useful options:

```bash
./scripts/setup vllm --no-install
./scripts/setup vllm --pre
./scripts/setup vllm --package vllm
./scripts/setup vllm --torch-backend auto
```

Useful SGLang options:

```bash
./scripts/setup sglang
./scripts/setup sglang --no-install
./scripts/setup sglang --package sglang
./scripts/setup sglang --torch-backend auto
```

`install-stt` installs FastAPI and faster-whisper into `.venvs/stt`, downloads the selected profile model, and verifies imports.

`install-tts` installs and verifies the selected TTS backend in `.venvs/tts`. The default supported backend is Piper through the `piper-tts` Python package. It downloads the selected voice profile, verifies the voice files, synthesizes `tmp/piper-install-test.wav`, and prints the `PIPER_BIN` setting to add to `.env` if needed.

For bridge dependency refreshes during active development, reinstall the vocode venv in one command:

```bash
./scripts/setup vocode --reinstall
```

Useful options:

```bash
./scripts/setup tts --backend piper --profile tts/piper-lessac
./scripts/setup tts --backend piper --profile tts/piper-amy
./scripts/setup tts --backend piper --profile tts/piper-lessac --no-download
./scripts/setup tts --backend piper --profile tts/piper-lessac --no-install
```
