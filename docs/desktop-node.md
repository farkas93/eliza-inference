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

The Qwen3.8-27B 24 GiB profiles use the same UD IQ4_XS checkpoint, `--flash-attn on`,
`N_GPU_LAYERS=auto` (let the runtime decide the offload), and batch 512/128.

| profile | slots | context per slot | KV caches | use |
| --- | --- | --- | --- | --- |
| `…24gb-192k` | 1 | 196 608 | q8_0/q8_0 | dense fallback, one deep session |
| `…24gb-256k-vq4` | 1 | 262 144 | q8_0/q4_0 | full window, quality unverified |

Short aliases: `medium/qwen38-desktop`, `-256k`. Switch shape without
editing the stack file:

```bash
./scripts/restart eliza-medium --profile medium/qwen38-desktop-256k
```

An explicit `--parallel` divides `--ctx-size` across slots unless `--kv-unified`
is set, so every slot in the ladder has a hard, predictable ceiling. Profiles
that need a shared pool can set `KV_UNIFIED="on"`.

## Qwen4-35B-A3B (MoE, vision, MTP)

Qwen4-35B-A3B is a mixture-of-experts model: 35B parameters total with ~3B
active per token (256 experts, 8 routed + 1 shared). Its 40 layers are 30
Gated DeltaNet linear-attention layers (constant ~30 MiB/slot state) plus 10
Qwen Sparse Attention layers (16 Q heads, 2 KV heads, head dim 256). The QSA
layers use context-scaling KV and an additional indexer cache.

Full-attention KV per token: 10 layers × 2 heads × 256 dims × 2 (K+V).

| cache type | per token | 98 304 tokens | 262 144 tokens |
| --- | --- | --- | --- |
| f16 | 20 KiB | 1.9 GiB | 5.0 GiB |
| q8_0 | ~10.6 KiB | 1.0 GiB | 2.7 GiB |
| q8_0 K + q4_0 V | ~8.1 KiB | 0.76 GiB | 2.0 GiB |

These figures cover attention KV only; the indexer cache, MTP state, projector,
runtime buffers and display all add to the total memory footprint.

The UD-IQ4_XS split is three files in `unsloth/Qwen4-35B-A3B-GGUF` (~30.7 GiB
download): the main shard (~19.1 GiB, includes the MTP head), the n-gram
engram shard (~10.7 GiB), and the vision projector `mmproj-BF16.gguf` (~0.84
GiB). The engram never enters VRAM: the profiles pin
`per_layer_token_embd=CPU` and run with `--load-mode mmap --lazy-mode on`, so
it reads on demand through the page cache. How much stays cached depends on
available RAM; keep swap available.

The profiles share the same model files, projector, and embedded MTP settings:

| profile suffix | context | K/V cache | `N_CPU_MOE` | alias |
| --- | ---: | --- | --- | --- |
| `24gb-128k` | 131 072 | q8_0/q8_0 | 2 | `medium/qwen4-desktop-128k` (service default) |
| `24gb-256k` | 262 144 | q8_0/q4_0 | 6 | `medium/qwen4-desktop` |

The q4_0 V cache reduces memory use at a potential quality cost.

VRAM headroom is set with `N_CPU_MOE` (experts of the first N layers stay on
CPU; attention and KV remain on GPU). `--fit-target` cannot be used here:
llama.cpp aborts its memory fitter whenever `--override-tensor` is set, so a
bad guess at placement turns straight into a CUDA OOM crash instead of an
automatic offload. A failed load keeps retrying every 60s under the
supervisor — stop it with `./scripts/stop eliza-medium`, raise `N_CPU_MOE`
in the profile by 2, and try again. These values still need on-device
calibration.

`scripts/lib/preflight_profile.py` checks the VRAM-resident figure
(`PREFLIGHT_WEIGHTS_MIB`, main shard + projector) rather than the measured
shard total, which would include the CPU-resident engram. This check does not
account for all runtime allocations and does not guarantee the profile will fit.

All four profiles enable the embedded MTP head (`--spec-type draft-mtp
--spec-draft-n-max 2`, no separate draft file) and the vision projector
(images are sent as base64 `image_url` content parts in chat completions; the
launcher starts text-only with a warning if `mmproj-BF16.gguf` is missing).
They need a recent mainline llama.cpp build with Qwen4 support — the plain
`./scripts/setup llamacpp` build, not the pinned `--qwen4-mtp` runtime.

First boot, once, to measure the real ceiling before relying on a profile:

```bash
./scripts/download-models eliza-medium --profile medium/qwen4-desktop-128k
./scripts/restart eliza-medium --profile medium/qwen4-desktop-128k
curl -s localhost:8001/props | jq '{n_ctx: .default_generation_settings.n_ctx, slots: .total_slots}'
```

`/props` reports what the server actually allocated. Watch `nvidia-smi` during
loading and image requests. `medium/qwen4-desktop-128k` is the service
default. If a load fails with a CUDA OOM, stop the service, raise
`N_CPU_MOE` by 2, then retry.

## Muse Glimmer 1.5 and Dory2.0 (llama.cpp)

Two non-Qwen options for the 24 GiB card, both plain llama.cpp GGUFs.

`medium/muse-desktop` runs Muse Glimmer 1.5 30B as UD-Q4_K_XL (14.6 GiB) with
the Q4_K_M projector (1.6 GiB; the BF16 projector costs 3.6 GiB instead). The
model is a dense hybrid: 39 window layers keep fixed 2048-token rings (~78 MiB
total), so only the 13 global layers scale with context:

| cache type | per token | 131 072 tokens | 262 144 tokens |
| --- | --- | --- | --- |
| f16 | 13 KiB | 1.6 GiB | 3.2 GiB |
| q8_0 | ~6.9 KiB | 0.85 GiB | 1.7 GiB |

The profile pins q8_0/q8_0 at 262144. With weights, projector, rings, runtime
buffers and display accounted for (~20.5 GiB), roughly 3 GiB of headroom
remains; ~512k context at q8_0 is the practical ceiling and 1M does not fit
next to the weights on 24 GiB. Native context is 131072 — if the runtime
rejects the extended window, drop `CTX_SIZE` to `131072`. Vision needs a
recent mainline build with the Muse Glimmer 1.5 projector (llama.cpp PR
#35153 or newer); older builds fail with `unknown projector type`.

`medium/dory-desktop` runs NVIDIA Dory2.0 4B BF16 (7.7 GiB), a looped hybrid
GDP model: the recurrent block keeps constant-size state and loops K times per
request (`DORY_LOOPS`, 1–4; `last_loop` KV caching holds the footprint at the
one-loop size). 262144 context at q8_0/q8_0 leaves the card mostly free.
Dory is English-only and text-only, and decode throughput drops with loop
count.

**Experimental preview — temporary.** Dory2.0 is not in mainline llama.cpp
(ggml-org/llama.cpp#32765 and #32766 are open) and NVIDIA's official guidance
is to build from the pinned fork. Build the fork runtime once per host:

```bash
./scripts/setup llamacpp --dory
./scripts/download-models eliza-medium --profile medium/dory-desktop
./scripts/restart eliza-medium --profile medium/dory-desktop
```

The dory profiles select the runtime with `LLAMA_RUNTIME="dory"` and resolve
`LLAMA_DORY_DIR` (default `~/src/llama.cpp-dory`). `small/dory-voice` serves
the same checkpoint on the small tier with 1 loop and reasoning off.

### Removal plan (once a llama.cpp release ships Dory2.0)

1. Drop `LLAMA_RUNTIME="dory"` from
   `medium/dory-2.0-4b-bf16-llamacpp-256k` and
   `small/dory-2.0-4b-bf16-llamacpp-128k` so both serve from the mainline
   build.
2. Remove the fork plumbing: the `--dory` option and `pin_dory_source` in
   `install-llamacpp`, `LLAMA_DORY_*` in `scripts/lib/common.sh` and
   `scripts/lib/llamacpp-runtimes.sh`, the dory branches and preview warning
   in both `start-llamacpp.sh` launchers, and the `LLAMA_DORY_DIR` hint in
   `.env.example`.
3. Update this section, the profile tables in `docs/eliza-medium.md` and
   `docs/eliza-small.md`, and the alias comments in `configs/profiles/aliases.sh`.
4. Delete `~/src/llama.cpp-dory` on each host.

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
