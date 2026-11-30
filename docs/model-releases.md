# Acquire a cataloged GGUF release

The final GGUF object lives in the immutable `MODELS_BUCKET`. Polaris is the
canonical catalog; after its row commits, the Dagster registration job writes a
small `MODELS_PREFIX/cataloged/<release-id>.json` projection for serving hosts.
The projection is not authoritative and must never be written by the exporter.

```bash
eliza-cli model releases
eliza-cli model install <release-id>
eliza-cli model install <release-id> --activate
```

The installer accepts only a Polaris-published marker, verifies the immutable
object URI, size, and SHA-256, then downloads to a temporary file and atomically
installs under `$MODEL_HOME/releases/<release-id>/`. It creates a local-only
`eliza-small` profile pointing at that versioned path. `--activate` starts the
service with the generated profile. No manual copy/rename or Hub download is
needed.

The inference `.env` must provide `MODELS_BUCKET` (defaults to `eliza-models`),
`MODELS_PREFIX` (defaults to `home-assistant`), `STORAGE_URL`, and credentials
through `STORAGE_ACCOUNT`/`STORAGE_KEY` or their `_FILE` counterparts. Credentials
are never written into profiles or catalog records.

The current generated profile contract supports text-only llama.cpp `Q4_K_M`,
`Q5_K_M`, `Q8_0`, and `F16` releases for Qwen3.5-0.8B, Qwen3.5-9B, and Gemma 4
E4B. Other architectures or quantizations are rejected rather than silently
activating a mismatched profile.
