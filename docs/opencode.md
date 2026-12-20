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

# When opencode runs on another machine, point the baseURLs at the
# inference machine's LAN IP (ports are kept from the stack config)
eliza-cli opencode --host 10.42.47.8
```

The output is a JSON fragment that merges into an `opencode.json` (or
`opencode.jsonc`) under the `provider` key:

```json
{
  "provider": {
    "eliza-medium": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Eliza Medium",
      "options": {
        "baseURL": "http://10.42.47.8:8001/v1"
      },
      "models": {
        "eliza-medium": {
          "name": "Eliza Medium",
          "limit": {
            "context": 262144
          }
        }
      }
    }
  }
}
```

Select the model afterwards as `eliza-medium/eliza-medium` (provider
prefix / model id). The key is the service's `public_name` from
`configs/eliza-stack*.toml`, so each node keeps a stable identity: the
DGX stack exports `eliza-medium` and `eliza-small`, the desktop stack
exports `eliza-desktop`.

Two integration notes:

- If your config uses an `enabled_providers` list, add the exported
  provider names to it.
- The exported model id is what opencode sends in the request `model`
  field. llama.cpp ignores that field (any value works) and the sglang
  profiles are served under the same public name, so the defaults are
  safe. If a backend validates the model id (vLLM does), set the
  profile's `SERVED_MODEL_NAME`/`MODEL_NAME` to the public name.

## How the limits are resolved

Per enabled service with a `base_url` in `configs/eliza-stack.toml`:

- **Model id / provider key**: the service's `public_name` from the stack
  config; only when a service has no `public_name` does it fall back to
  the live `/v1/models` id or the profile's served name (`MODEL_NAME`
  alias for llama.cpp, `SERVED_MODEL_NAME` for sglang, `MODEL_ID` for
  vLLM).
- **`limit.context`** (first match wins):
  1. llama.cpp: smallest `n_ctx` from `/slots` (per-session slot limit),
     falling back to `/props` `default_generation_settings.n_ctx`
  2. vLLM: `max_model_len` from `/get_server_info`
  3. sglang: `context_length` from `/get_server_info`
  4. profile `MAX_MODEL_LEN` (vLLM/sglang profiles)
  5. profile `CTX_SIZE` (llama.cpp/ds4/ds4dfm/flash/basalt profiles)
- **`limit.output`**: profile `MAX_TOKENS` when set, otherwise omitted.
  opencode then assumes a 32k per-response budget, which is what we want:
  the backends do not cap output length, and the eliza models should be
  free to use the whole window.

Regenerate the snippet whenever you switch profiles, since the context
window changes with the profile.
