# opencode Integration

`eliza-cli opencode` emits an [opencode](https://opencode.ai) `providers`
configuration snippet for the enabled eliza models, with explicit context
limits.

## Why

opencode only auto-compacts a session and reports how full the context is
when a model declares a context limit (`limit.context`). Custom
OpenAI-compatible providers do not advertise their context window over the
API (llama.cpp's `/v1/models` has no such field), so eliza models declared
in opencode without a limit run until the backend rejects the request and
show no context usage.

## Usage

```bash
# Live: probes running backends for the context they actually loaded
eliza-cli opencode

# Offline: profile values only (CTX_SIZE / MAX_MODEL_LEN)
eliza-cli opencode --no-probe
```

The output is a JSON fragment that merges into an `opencode.json` (or
`opencode.jsonc`) under the `providers` key:

```json
{
  "providers": {
    "eliza-medium": {
      "name": "Eliza Medium",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8001/v1"
      },
      "models": {
        "qwen3.8-flash-next": {
          "name": "eliza-medium",
          "limit": {
            "context": 262144
          }
        }
      }
    }
  }
}
```

Select the model afterwards as `eliza-medium/qwen3.8-flash-next`
(provider prefix / model id).

## How the limits are resolved

Per enabled service with a `base_url` in `configs/eliza-stack.toml`:

- **Model id**: live `/v1/models` id when the service is running, otherwise
  the profile's served name (`MODEL_NAME` alias for llama.cpp,
  `SERVED_MODEL_NAME` for sglang, `MODEL_ID` for vLLM).
- **`limit.context`** (first match wins):
  1. llama.cpp: smallest `n_ctx` from `/slots` (per-session slot limit),
     falling back to `/props` `default_generation_settings.n_ctx`
  2. vLLM: `max_model_len` from `/get_server_info`
  3. sglang: `context_length` from `/get_server_info`
  4. profile `MAX_MODEL_LEN` (vLLM/sglang profiles)
  5. profile `CTX_SIZE` (llama.cpp/ds4/ds4dfm/flash profiles)
- **`limit.output`**: profile `MAX_TOKENS` when set, otherwise omitted.
  opencode then assumes a 32k per-response budget, which is what we want:
  the backends do not cap output length, and the eliza models should be
  free to use the whole window.

Regenerate the snippet whenever you switch profiles, since the context
window changes with the profile.
