# Eliza Inference

DGX Spark-first local inference stack exposing `eliza-small` for low-latency voice turns and `eliza-medium` for larger reasoning/coding tasks.

Handoff context for the Vocode effort is tracked in `next-task.md`.

## Defaults

| Service | Default Runtime | Default Model | Port |
| --- | --- | --- | ---: |
| `eliza-medium` | SGLang | `Qwen/Qwen3.8-27B-FP8` | `8001` |
| `eliza-small` | llama.cpp | `gemma-4-E4B-it` (128k context) | `8002` |
| `stt` | faster-whisper | `Systran/faster-whisper-small` CPU int8 | `8011` |
| `tts` | Piper | `en_US-lessac-medium` | `8012` |
| `vocode-bridge` | FastAPI WS bridge | Vocode turn-based orchestration over local STT -> eliza-small -> TTS | `8021` |

Services bind to `0.0.0.0` by default for LAN access. Do not expose them directly to the public internet.

## Storage Paths

By default, model and cache storage is configured as:

- `MODEL_HOME="$HOME/models"`
- `HF_HOME="$MODEL_HOME/huggingface"`
- `LLAMA_CACHE="$MODEL_HOME/llamacpp_cache"`

You can override these in `.env` for custom disk layouts (for example, pointing to a larger SSD or shared workspace).
When overriding, keep in mind that profile readiness checks, downloads, and cache reuse all follow these values.

## Quick Start

```bash
./install-cli
./scripts/doctor
./scripts/setup prerequisites
./scripts/setup llamacpp
./scripts/setup sglang
./scripts/setup stt --profile stt/faster-whisper-small-cpu
./scripts/setup tts --backend piper --profile tts/piper-lessac
./scripts/setup vocode
./scripts/download-models eliza-small
./scripts/download-models eliza-medium --profile medium/qwen3.8-27b-fp8-sglang-256k
./scripts/start-stack
./scripts/smoke-test-stack
```

The default stack is defined in `configs/eliza-stack.toml`.

A second node class is supported: a desktop with an RTX 3090 that serves
`eliza-medium` only. Set `ELIZA_HOST` (or let hostname/GPU detection pick it)
and the node loads `configs/hosts/desktop.env`, its own stack layout and a
24 GiB profile ladder. See [the desktop node runbook](docs/desktop-node.md).

On-demand GPU training uses the same thin control daemon to switch between
mutually exclusive inference and Slurm environments. Slurm runs only in training
mode; training dependencies remain separate. See
[the training environment runbook](docs/training-environment.md).

Install that control service **and native Slurm** on the DGX:

```bash
./scripts/setup control --plan
./scripts/setup control
```

See [installation, configuration and GPU acceptance commands](docs/control-installation.md).
The installer advertises Slurm and leaves it stopped until an explicit GPU
handover. Submitted jobs own their training runtimes and dependencies.

Start speech services independently:

```bash
./scripts/setup stt --profile stt/faster-whisper-small-cpu
./scripts/start stt --profile stt/faster-whisper-small-cpu
./scripts/smoke-test stt

./scripts/setup tts --backend piper --profile tts/piper-lessac
./scripts/start tts --profile tts/piper-lessac
./scripts/smoke-test tts
```

Start `eliza-medium` separately:

```bash
./scripts/download-models eliza-medium
./scripts/start eliza-medium
./scripts/smoke-test eliza-medium
```

Compare `eliza-medium` runtimes (llama.cpp vs SGLang):

```bash
./scripts/start eliza-medium --profile medium/qwen3.8-27b-fp8-sglang-256k
./scripts/smoke-test eliza-medium --profile medium/qwen3.8-27b-fp8-sglang-256k

./scripts/start eliza-medium --profile medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
./scripts/smoke-test eliza-medium --profile medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
```

## Profiles

Profiles live under `configs/profiles/` and are grouped by capability/runtime class:

- `configs/profiles/small/`
- `configs/profiles/medium/`
- `configs/profiles/stt/`
- `configs/profiles/tts/`
- `configs/profiles/vocode/`
- `configs/profiles/voice/`

Use path-style profile IDs in commands, for example `small/gemma4-e4b-q4-llamacpp-128k` or `medium/qwen3.8-27b-fp8-sglang-256k`.

Voice profiles include llama.cpp and vLLM variants so Gemma backends can be compared without changing client code.

Basalt engine profiles (`medium/*-basalt-*`, `small/*-basalt-*`) run single-file
`.basalt` packs natively on Blackwell (DGX Spark); see
[docs/eliza-medium.md](docs/eliza-medium.md#basalt-blackwell-native-backend).

## Common Commands

```bash
# Defaults (no --profile needed)
./scripts/start eliza-medium
./scripts/start eliza-small

# Explicit profile selection
./scripts/start eliza-medium --profile medium/qwen3.8-27b-ud-q4-k-xl-llamacpp-256k
./scripts/start eliza-small --profile small/gemma4-e4b-q4-llamacpp-128k

# Status, logs, stop
./scripts/status eliza-medium
./scripts/logs eliza-small
./scripts/stop eliza-small

# Benchmarks
./scripts/run-benchmark voice-latency eliza-small
./scripts/run-benchmark memory-footprint eliza-medium --context-tokens 32768
```

vLLM profiles are experimental on GB10 in this repo. To remove the local vLLM environment and return to the llama.cpp-first path:

```bash
./scripts/cleanup-vllm
```

Test the local vocode bridge voice turn:

```bash
./scripts/start vocode-bridge --profile vocode/bridge-small
./scripts/smoke-test vocode-bridge --profile vocode/bridge-small

# optional: validate bridge-side endpointing (no audio_input_end)
.venvs/vocode/bin/python clients/audio/vocode_bridge_test.py --url ws://127.0.0.1:8021/ws --auto-endpoint
```

Reinstall vocode bridge dependencies after local development changes:

```bash
./scripts/setup vocode --reinstall
```

Local backend smoke test (run with `ELIZA_BACKEND=local-vocode` first):

```bash
.venvs/vocode/bin/python clients/audio/genietor_local_backend_test.py --url ws://127.0.0.1:8080/ws
```

## Vocode Pipeline

The bridge orchestrates each local service over HTTP:

```text
STT:       http://dgx-spark:8011/v1/audio/transcriptions
Eliza Small: http://dgx-spark:8002/v1/chat/completions
TTS:       http://dgx-spark:8012/v1/audio/speech
```

This keeps STT, LLM, and TTS independently reusable by other LAN applications.

## TUI (Terminal UI)

The CLI includes a Textual-based TUI for interactive service monitoring:

```bash
eliza-cli tui
```

The TUI shows:
- Service status (running/stopped) and port mappings
- Model inventory with download readiness
- Active service logs (auto-scrolled)
- Stack configuration overview

Run it alongside your services — it refreshes automatically.

## Benchmarks

Run and inspect benchmarks from the CLI (`benchmark` can be shortened to
`bench`, and type names to `tok`/`mem`/`voice`):

```bash
# Run a single benchmark type (service is inferred from --profile)
eliza-cli bench run tok --profile medium/qwen3.8-27b-fp8-sglang-256k
eliza-cli bench run mem eliza-medium --context-tokens-list 8192,32768
eliza-cli bench run voice --profile small/gemma4-e4b-q4-llamacpp-128k

# Run the standard suite (stream + memory for eliza-medium, voice for eliza-small)
eliza-cli bench all

# Regenerate the local working copy of the comparison (benchmarks/RESULTS.md)
eliza-cli bench compare

# Publish the curated results as BENCHMARKS.md at the repo root (commit + push)
eliza-cli bench publish --dry-run
eliza-cli bench publish

# List recent runs from the ledger
eliza-cli bench list --limit 10
```

Types are `token-generation` (`tok`), `memory-footprint` (`mem`), and
`voice-latency` (`voice`). The `<service>` argument is optional whenever
`--profile` identifies the target (`medium/...` runs on eliza-medium,
`small/...` on eliza-small). Any extra options are passed through to the
underlying suite script. Results are stored under `benchmarks/results/`
(per-run JSON plus a `runs.jsonl` ledger) and are gitignored, together
with the generated working copy `benchmarks/RESULTS.md`. The comparison
groups every profile into one table per benchmark type (the service is
just a column), and legacy `eliza-medium-*` profile names are collapsed
into their canonical `category/name` ids.

`eliza-cli bench publish` copies the freshly generated `RESULTS.md` to
`BENCHMARKS.md` at the repository root, commits it, and pushes it so the
tables render on your git host. Publishing only runs on `main` unless
`--force` is given; `--dry-run` shows what would happen.

## opencode

```bash
# Emit an opencode providers snippet with context limits for the enabled models
eliza-cli opencode            # probes running backends for the live context size
eliza-cli opencode --no-probe # profile values only
```

Merge the output into your `opencode.json` under `providers` so opencode
knows each eliza model's context window, enabling auto-compaction and
context usage reporting. See `docs/opencode.md`.

## Shell completion

```bash
# Print a completion script
eliza-cli completion bash
eliza-cli completion zsh
```

`./install-cli` installs these automatically (bash completion under
`~/.local/share/bash-completion/completions/eliza-cli`, zsh completion
under `~/.zsh/completions/_eliza-cli`) and registers the required
snippets in `~/.bashrc` / `~/.zshrc`. Completions cover commands,
benchmark types, services, and canonical profile ids.

See `docs/` for setup, stack, networking, model, and troubleshooting notes.
