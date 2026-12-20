# eliza-medium

Larger local reasoning/coding endpoint. Stable runtime paths are llama.cpp and SGLang; vLLM profiles remain experimental on GB10.

Default profile: `medium/qwen4-35b-a3b-ud-iq4-xs-128gb-256k` on the Spark
(`medium/qwen4-35b-a3b-ud-iq4-xs-24gb-128k` on the desktop node): Qwen4-35B-A3B
UD-IQ4_XS with vision and embedded MTP.
`medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k` remains the previous
default as a rollback option.

The medium process is supervised in tmux and automatically reloads the same
profile after a crash with capped exponential backoff. Use
`./scripts/status eliza-medium` and `./scripts/logs eliza-medium` to inspect
recovery. Intentional stops and profile switches cancel recovery and wait for
workers to shut down. See `docs/eliza-medium.md` for controls.

```bash
./scripts/setup llamacpp --qwen4-mtp
./scripts/download-models eliza-medium --profile medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k
./scripts/start eliza-medium --profile medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k
./scripts/smoke-test eliza-medium

./scripts/setup llamacpp
./scripts/start eliza-medium --profile medium/qwen3.8-flash-next-ud-q4-k-xl-llamacpp-mtp-256k
./scripts/smoke-test eliza-medium --profile medium/qwen3.8-flash-next-ud-q4-k-xl-llamacpp-mtp-256k
```

The ds4 (DwarfStar) backend builds with `./scripts/setup ds4`; its bundled
profiles are deprecated (`configs/deprecated/medium/`) — re-add a current
profile under `configs/profiles/medium/` before use.

See `docs/eliza-medium.md` for context sizing and the ds4 memory guard.

The `flash` backend serves Qwen3.8-Flash-Next from a patched vLLM image in Docker:

`./scripts/setup flash` still builds the image, but the bundled
flash-docker profiles are deprecated (`configs/deprecated/medium/`).
Re-add a current flash profile under `configs/profiles/medium/` before use.

The `ds4dfm` backend serves the same model natively (no Docker) from the Rust-host
DwarfStar build:

`./scripts/setup ds4dfm` still builds the runtime, but the bundled ds4dfm
profiles are deprecated (`configs/deprecated/medium/`). Re-add a current
ds4dfm profile under `configs/profiles/medium/` before use.

See `docs/eliza-medium.md` for the qualified serving scope, knobs and the weight-owner
runbook.

The `basalt` backend runs [Basalt](https://github.com/jesdga95/basalt) `.basalt`
packs natively on Blackwell (no Docker): `./scripts/setup basalt`, then a
`medium/*-basalt-*` profile (Qwen4-35B-A3B, Muse Glimmer 1.5, Mistral 5 Nano).
See `docs/eliza-medium.md` for the profiles and knobs.
