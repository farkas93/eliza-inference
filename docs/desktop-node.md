# Desktop Node (RTX 3090)

The same repository can serve a desktop-class machine as a second inference node:
AMD Ryzen 5800X, 32 GiB DDR4, RTX 3090 (24 GiB) that also drives the desktop
display. Only `eliza-medium` runs there; the DGX Spark keeps the voice services.

## Host Identity

`scripts/lib/common.sh` sources `configs/hosts/<id>.env`, selected in this order:

1. `ELIZA_HOST` set explicitly (pins the host, skips detection).
2. hostname (short or FQDN) matching an `ELIZA_HOST_MATCH` glob.
3. GPU name matching an `ELIZA_HOST_GPU_MATCH` glob via `nvidia-smi`.

Ambiguous detection intentionally resolves to *no* host file, which keeps the
built-in defaults. `./scripts/doctor` prints the resolved host id, label and
stack config. A host file carries the machine class (`ELIZA_HOST_CLASS`), the
stack layout (`ELIZA_STACK_CONFIG`) and per-service `DEFAULT_PROFILE_<service>`
values, so `./scripts/start eliza-medium` picks the right profile for the box
without arguments.

## Memory Math

Qwen3.8-27B is a `qwen3_5` hybrid: of its 64 layers only 16 use full attention
(4 KV heads, head dim 256); the other 48 are linear-attention layers with a
constant per-slot state (~150 MiB/slot) that does not grow with context.

Full-attention KV per token: 16 layers × 4 heads × 256 dims × 2 (K+V).

| cache type | per token | 196 608 tokens | 262 144 tokens |
| --- | --- | --- | --- |
| f16 | 64 KiB | 12.0 GiB | 16.0 GiB |
| q8_0 | ~34 KiB | 6.5 GiB | 8.5 GiB |
| q8_0 K + q4_0 V | ~26 KiB | 5.0 GiB | 6.5 GiB |

Budget the rest of the card first: ~1 GiB for the desktop compositor, ~0.7 GiB
for the CUDA context, and ~1 GiB of compute buffers at `-ubatch 128`. The
UD IQ4_XS checkpoint is 13.4 GiB, so 192k with q8_0 caches is the practical
default; the full 262 144 window needs the q4_0 V-cache variant and less
margin. Verify on the actual machine before trusting these numbers.

## First Boot

```bash
./scripts/doctor
./scripts/setup prerequisites
./scripts/setup llamacpp
```

Use the plain llama.cpp build (CUDA architecture autodetect). Do not use
`--qwen4-mtp` here: that runtime pins the GB10 CUDA architecture.

Pin the host in `.env`:

```bash
ELIZA_HOST="desktop"
```

Download the quant, then measure the real ceiling once before relying on a
profile:

```bash
./scripts/download-models eliza-medium --profile medium/qwen3.8-27b-ud-iq4-xs-24gb-192k

llama-server -m "$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf" \
  -c 196608 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 128 --fit-target 512 --port 8001

curl -s localhost:8001/props | jq '{n_ctx: .default_generation_settings.n_ctx, slots: .total_slots}'
curl -s localhost:8001/slots  | jq '[.[].n_ctx]'
```

`/props` reports what the server actually allocated. If the load fails or the
context shrank below the target, drop to the 160k profile (or a shorter slot
shape) instead of letting layers spill to the CPU: a dense hybrid model is much
slower with partially offloaded layers than with a shorter context.

Then run the node:

```bash
./scripts/start-stack        # resolves configs/eliza-stack.desktop.toml
./scripts/smoke-test-stack
```

## Profile Ladder

All 24 GiB profiles use the same UD IQ4_XS checkpoint, `--flash-attn on`,
`N_GPU_LAYERS=auto` (let the runtime decide the offload), and batch 512/128.

| profile | slots | context per slot | KV caches | use |
| --- | --- | --- | --- | --- |
| `…24gb-192k` | 1 | 196 608 | q8_0/q8_0 | node default, one deep session |
| `…24gb-160k` | 1 | 163 840 | q8_0/q8_0 | fallback with wider VRAM margin |
| `…24gb-256k-vq4` | 1 | 262 144 | q8_0/q4_0 | full window, quality unverified |
| `…24gb-2x96k` | 2 | 98 304 | q8_0/q8_0 | two concurrent coding agents |
| `…24gb-4x32k` | 4 | 32 768 | q8_0/q8_0 | subagent fan-out |
| `…24gb-16k-turbo` | 4 | 16 384 | q8_0/q8_0 | lowest latency, four slots |

Short aliases: `medium/qwen38-desktop`, `-160k`, `-256k`, `-2x96k`, `-4x32k`,
`-16k`. Switch shape without editing the stack file:

```bash
./scripts/restart eliza-medium --profile medium/qwen38-desktop-2x96k
```

An explicit `--parallel` divides `--ctx-size` across slots unless `--kv-unified`
is set, so every slot in the ladder has a hard, predictable ceiling. Profiles
that need a shared pool can set `KV_UNIFIED="on"`.

## Qwen4-35B-A3B (MoE, vision, MTP)

Qwen4-35B-A3B is a mixture-of-experts model: 35B parameters total with ~3B
active per token (256 experts, 8 routed + 1 shared). Its 40 layers are 30
Gated DeltaNet linear-attention layers (constant ~30 MiB/slot state) plus 10
Qwen Sparse Attention layers (16 Q heads, 2 KV heads, head dim 256), so only
the 10 QSA layers contribute context-scaling KV.

Full-attention KV per token: 10 layers × 2 heads × 256 dims × 2 (K+V).

| cache type | per token | 98 304 tokens | 262 144 tokens |
| --- | --- | --- | --- |
| f16 | 20 KiB | 1.9 GiB | 5.0 GiB |
| q8_0 | ~10.6 KiB | 1.0 GiB | 2.7 GiB |
| q8_0 K + q4_0 V | ~8.1 KiB | 0.76 GiB | 2.0 GiB |

The UD-IQ4_XS split is three files in `unsloth/Qwen4-35B-A3B-GGUF` (~30.7 GiB
download): the main shard (~19.6 GiB, includes the 2B MTP head), the n-gram
engram shard (~11.0 GiB), and the vision projector `mmproj-BF16.gguf` (~0.86
GiB). The engram never enters VRAM: the profiles pin
`per_layer_token_embd=CPU` and run with `--load-mode mmap --lazy-mode on`, so
it streams from the NVMe through the page cache. On a 32 GiB box that keeps
the engram mostly cached; keep swap available.

VRAM budget per profile (compositor ~1 GiB, CUDA context ~0.7 GiB, compute
buffers ~1 GiB at `-ub 128`):

| profile | weights + projector | KV cache | headroom |
| --- | --- | --- | --- |
| `qwen4-35b-a3b-ud-iq4-xs-24gb-96k` | ~20.4 GiB | 1.0 GiB (q8_0/q8_0) | ~0.4 GiB |
| `qwen4-35b-a3b-ud-iq4-xs-24gb-256k` | ~20.4 GiB | 2.0 GiB (q8_0/q4_0) | ~0.6 GiB over → `N_GPU_LAYERS=auto` offloads a few MoE layers |

`scripts/lib/preflight_profile.py` checks the VRAM-resident figure
(`PREFLIGHT_WEIGHTS_MIB`, main shard + projector) rather than the measured
shard total, which would include the SSD-resident engram.

Both profiles enable the embedded MTP head (`--spec-type draft-mtp
--spec-draft-n-max 2`, no separate draft file) and the vision projector
(images are sent as base64 `image_url` content parts in chat completions; the
launcher starts text-only with a warning if `mmproj-BF16.gguf` is missing).
They need a recent mainline llama.cpp build with Qwen4 support — the plain
`./scripts/setup llamacpp` build, not the pinned `--qwen4-mtp` runtime.

First boot, once, to measure the real ceiling before relying on a profile:

```bash
./scripts/download-models eliza-medium --profile medium/qwen4-35b-a3b-ud-iq4-xs-24gb-256k
./scripts/restart eliza-medium --profile medium/qwen4-desktop
curl -s localhost:8001/props | jq '{n_ctx: .default_generation_settings.n_ctx, slots: .total_slots}'
```

`/props` reports what the server actually allocated. If the 256k load fails or
the context shrank, drop to the 96k profile (`medium/qwen4-desktop-96k`)
instead of forcing all layers onto the card. Verify on the actual machine
before trusting these numbers.

## Clients

Services bind to `0.0.0.0`; reach the node at `http://<desktop-address>:8001/v1`
with the model alias of the active profile (`qwen3.8-27b-ud-iq4-xs`,
`qwen3.8-27b-ud-iq4-xs-2x96k`, …). The served alias changes with the profile,
so `GET /v1/models` always tells you which shape is live. Do not expose these
ports beyond the LAN.

## Guardrails

`scripts/lib/preflight_profile.py` runs before every `eliza-*` llama.cpp start
and exits 78 (configuration error, no supervisor restart loop) when the model
weights plus `PREFLIGHT_MARGIN_MIB` (default 1024) exceed free VRAM, or when a
profile's `HARDWARE` tag does not match the host's `ELIZA_HOST_CLASS`. It warns
on stderr when host RAM is tight or swap is disabled: the checkpoint is
memory-mapped, so keep swap available and do not add `--mlock` on a 32 GiB box.
