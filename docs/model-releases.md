# Acquire a cataloged GGUF release

The model package artifacts live in the immutable `MODELS_BUCKET`. Polaris is the
canonical catalog; after its row commits, the Dagster registration job writes a
small `cataloged/<release-id>.json` projection for serving hosts.
The projection is not authoritative and must never be written by the exporter.

```bash
eliza-cli model releases
eliza-cli model install <release-id>
eliza-cli model install <release-id> --activate
```

The installer accepts only a Polaris-published marker. Version-3 markers point
to a checksummed manifest; the installer verifies the manifest, downloads every
artifact to a temporary package directory, verifies size and SHA-256, and
atomically installs under `$MODEL_HOME/releases/<release-id>/`. Older v1/v2
markers remain supported. Unsupported formats can be listed and acquired, but
activation remains GGUF-only. For a supported GGUF the installer creates a
local-only `eliza-small` profile; `--activate` starts it. External dependencies
are recorded in the manifest and are not automatically resolved by acquisition.
The exact verified manifest and an acquisition receipt are stored under
`.eliza-release/` in the package. Replays verify local files and metadata without
downloading again. Packages installed by the previous v3 reader receive local
metadata after their existing files have been verified. Activation requires a
full-weights package, one supported GGUF, no unresolved dependencies, and no
additional required components unsupported by the generated profile.

The inference `.env` must provide `MODELS_BUCKET` (defaults to `eliza-models`),
`STORAGE_URL`, and credentials
through `STORAGE_ACCOUNT`/`STORAGE_KEY` or their `_FILE` counterparts. Credentials
are never written into profiles or catalog records.
Release discovery scans the bucket, including older markers stored under a
previous prefix; no prefix setting is needed.

Conversion and quantization happen inside the Slurm allocation using the advertised
llama.cpp checkout, so that checkout must be group-accessible and contain
`build/bin/llama-quantize`. `./scripts/setup llamacpp --shared` builds it under
`$ELIZA_SHARED_DIR/llama.cpp` and records the path; `./scripts/doctor` and the
`/slurm` advertisement report whether the job account can use it.

The current generated profile contract supports text-only llama.cpp `Q4_K_M`,
`Q5_K_M`, `Q8_0`, and `F16` releases for Qwen3.5-0.8B, Qwen3.5-9B, and Gemma 4
E4B. Other architectures or quantizations are rejected rather than silently
activating a mismatched profile.
