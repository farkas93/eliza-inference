# Vocode Bridge

`vocode-bridge` is a WebSocket bridge that orchestrates local voice conversations using hosted services:

```text
Browser or test client
  -> WebSocket PCM16 chunks
  -> vocode-bridge
  -> STT endpoint (:8011)
  -> eliza-small chat endpoint (:8002)
  -> TTS endpoint (:8012)
  -> transcript + assistant text + assistant audio events
```

The bridge now uses a streaming-first WebSocket contract.

- Clients continuously send `audio_input` chunks.
- The bridge can run endpointing from buffered silence and does not require a client-side explicit turn-end message.
- `audio_input_end` is still accepted as a compatibility fallback and forces immediate end-of-turn processing.

## Environment

Profiles: `configs/profiles/vocode/bridge-small.env` routes voice turns to `eliza-small` (`:8002`); `configs/profiles/vocode/bridge-medium.env` routes them to `eliza-medium` (`:8001`). Both profiles keep the `ELIZA_SMALL_*` env names for the LLM route. `vocode/bridge-local` remains as an alias for `vocode/bridge-small`.

```bash
STT_BASE_URL=http://127.0.0.1:8011/v1
STT_MODEL=whisper-small
ELIZA_SMALL_BASE_URL=http://127.0.0.1:8002/v1
ELIZA_SMALL_MODEL=gemma-4-e2b-it-q4-k-m
TTS_BASE_URL=http://127.0.0.1:8012/v1
TTS_MODEL=piper-lessac-medium
TTS_VOICE=lessac
VOICE_SYSTEM_PROMPT="You are a concise local voice assistant. Answer in one short sentence."
BRIDGE_VAD_ENABLED=true
BRIDGE_VAD_RMS_THRESHOLD=450
BRIDGE_VAD_SILENCE_MS=700
BRIDGE_VAD_MIN_SPEECH_MS=300
BRIDGE_TOOLS_MODE=auto
BRIDGE_TOOL_CALL_FALLBACK_TEXT="I need to run a tool before I can answer."
BRIDGE_LOG_LEVEL=DEBUG
BRIDGE_SESSION_PERSISTENCE=false
```

Session persistence is opt-in (see `docs/vocode-session-persistence.md`).
With `BRIDGE_SESSION_PERSISTENCE=true`, voice turns are written to Redis in the
shared nlp session protocol (user transcripts + assistant text only) from
`SESSION_DB_*` settings, and appear in the chat app when
`BRIDGE_SESSION_OWNER` matches the chat-app user id.

## Start

Make sure STT, `eliza-small`, and TTS are running first:

```bash
./scripts/start stt --profile stt/faster-whisper-small-cpu
./scripts/start eliza-small --profile small/gemma4-e2b-q4-llamacpp-8k
./scripts/start tts --profile tts/piper-lessac
```

If bridge dependencies changed locally, rebuild the bridge environment first:

```bash
./scripts/setup vocode --reinstall
```

Then start the bridge (use `--profile vocode/bridge-medium` to route voice turns to `eliza-medium`):

```bash
./scripts/start vocode-bridge --profile vocode/bridge-small
```

## Smoke Test

```bash
./scripts/smoke-test vocode-bridge --profile vocode/bridge-small
```

The bridge smoke test:

```text
1. Connects to ws://127.0.0.1:8021/ws
2. Requests bridge-side TTS for a prompt sentence
3. Streams the synthesized WAV back as PCM chunks
4. Ends audio input
5. Waits for transcript, assistant text, assistant audio, and turn completion
```

To validate bridge-side endpointing (no explicit `audio_input_end`), run:

```bash
.venvs/vocode/bin/python clients/audio/vocode_bridge_test.py \
  --url ws://127.0.0.1:8021/ws \
  --auto-endpoint
```

It writes the prompt WAV to:

```text
tmp/vocode-bridge-synth.wav
```

## Protocol

Client messages:

```json
{ "type": "start", "session_id": "optional-id" }
{ "type": "start", "session_id": "optional-id", "system_instruction": "...", "tools": [...], "tool_choice": "auto" }
{ "type": "audio_input", "audio": "base64-pcm16", "mime_type": "audio/pcm;rate=16000" }
{ "type": "audio_input_end" }
{ "type": "user_text", "text": "Hello" }
{ "type": "user_text", "text": "Hello", "tools": [...], "tool_choice": "auto" }
{ "type": "tool_context", "tools": [...], "tool_choice": "auto", "system_instruction": "..." }
{ "type": "tool_result", "results": [{ "id": "call-id", "name": "tool_name", "response": {...} }] }
{ "type": "synthesize", "text": "Hello." }
{ "type": "stop" }
```

Bridge messages:

```json
{ "type": "ready", "session_id": "..." }
{ "type": "started", "session_id": "..." }
{ "type": "audio_received", "bytes": 12345 }
{ "type": "transcript", "text": "...", "is_final": true }
{ "type": "assistant_text", "text": "..." }
{ "type": "assistant_tool_calls", "tool_calls": [...] }
{ "type": "assistant_waiting_tools" }
{ "type": "assistant_tool_status", "status": "context_overflow" }
{ "type": "assistant_audio", "audio": "base64-wav", "mime_type": "audio/wav" }
{ "type": "no_speech_detected" }
{ "type": "assistant_interrupted" }
{ "type": "turn_complete" }
{ "type": "closed" }
{ "type": "error", "message": "..." }
```

`synthesize` requests still return `{ "type": "audio", ... }` for prompt-generation utilities.

Contract notes:

- `audio_input` should be sent continuously while mic capture is active.
- `audio_input_end` is optional and treated as compatibility fallback.
- `tool_context` can be sent once per session to set persistent tool definitions.
- Clients should be ready for `assistant_interrupted` when user speech arrives mid-response.
- `turn_complete` is emitted when the bridge decides the turn is finished.

### Audio format

| Direction | Format | Details |
|---|---|---|
| Client → Bridge (`audio_input`) | PCM16 signed 16-bit mono | Base64, sample rate from `mime_type` (e.g. `audio/pcm;rate=16000`), default 16000 Hz |
| Bridge → Client (`assistant_audio`) | WAV | Full WAV file, base64, MIME `audio/wav` |

The `/health` endpoint reports the active audio contract in the `audio` field.

### Multi-turn context

The bridge now retains conversation history across turns. Each turn appends the user transcript/input and the assistant response to a rolling buffer. On each LLM call, prior context is included in the messages array.

Configuration via env vars:

| Variable | Default | Description |
|---|---|---|
| `BRIDGE_CONTEXT_MAX_TOKENS` | `4096` | Estimated token budget for context history |
| `BRIDGE_CONTEXT_MAX_TURNS` | `20` | Max user+assistant pairs to retain |

The `/health` endpoint reports active context settings in the `context` field.

### VAD endpointing

Bridge-side VAD is the canonical endpointing authority. Parameters:

| Variable | Default | Description |
|---|---|---|
| `BRIDGE_VAD_ENABLED` | `true` | Master toggle |
| `BRIDGE_VAD_RMS_THRESHOLD` | `450` | RMS energy threshold for speech detection |
| `BRIDGE_VAD_SILENCE_MS` | `700` | Milliseconds of trailing silence to finalize a turn |
| `BRIDGE_VAD_MIN_SPEECH_MS` | `300` | Minimum speech duration before silence triggers |

Server-side VAD (`LOCAL_VOCODE_VAD_*`) should be disabled when bridge VAD is active to avoid race conditions.

### Tool-call policy

Tool calling uses a **client-execute** model:

1. Client sends tool definitions via `start` or `tool_context`
2. Bridge sends tools to the LLM; LLM may respond with `tool_calls`
3. Bridge emits `assistant_tool_calls` + `assistant_waiting_tools` — no audio is synthesized
4. Client executes the tool externally and sends results via `tool_result`
5. Bridge merges original request + tool results into a new LLM call, synthesizes audio, and sends the final response

Configuration via env vars:

| Variable | Default | Description |
|---|---|---|
| `BRIDGE_TOOLS_MODE` | `auto` | `auto`/`on`/`off`. When `off`, tools are never sent to the LLM |
| `BRIDGE_TOOL_CALL_FALLBACK_TEXT` | `"I need to run a tool before I can answer."` | Placeholder text when LLM returns tool calls but no text |

No server-side tool execution is implemented. The bridge only orchestrates the client round-trip.

## Split-Host Checklist

For the backend on `10.42.47.7` and bridge on `10.42.47.8`, configure with:

```bash
ELIZA_BACKEND=local-vocode
LOCAL_VOCODE_WS_URL=ws://10.42.47.8:8021/ws
```

Expected session log lines:

- `Connecting to local vocode bridge` with `wsUrl: ws://10.42.47.8:8021/ws`
- `Connected to local vocode bridge`

## Debug Logging

For bridge logs, set:

```bash
BRIDGE_LOG_LEVEL=DEBUG
```

Then restart bridge and inspect:

```bash
./scripts/restart vocode-bridge --profile vocode/bridge-small
./scripts/logs vocode-bridge
```

For backend server logs, set in chart values:

```yaml
env:
  LOG_LEVEL: DEBUG
  LOG_CATEGORIES: SESSION,TOOL,AUDIO
```

## Failure Smoke Tests

Use `--expect-error` to validate upstream failures:

```bash
# STT failure (bridge started with bad STT_BASE_URL)
.venvs/vocode/bin/python clients/audio/vocode_bridge_test.py \
  --url ws://127.0.0.1:8021/ws \
  --expect-error "STT request failed"

# LLM failure (bridge started with bad ELIZA_SMALL_BASE_URL)
.venvs/vocode/bin/python clients/audio/vocode_bridge_test.py \
  --url ws://127.0.0.1:8021/ws \
  --text-only-turn \
  --expect-error "LLM request failed"

# TTS failure (bridge started with bad TTS_BASE_URL)
.venvs/vocode/bin/python clients/audio/vocode_bridge_test.py \
  --url ws://127.0.0.1:8021/ws \
  --text-only-turn \
  --expect-error "TTS request failed"
```

## Health Endpoint

`GET /health` reports dependency reachability for STT, `eliza-small`, and TTS via each service's `/v1/models` endpoint. The top-level status becomes `degraded` if any dependency probe fails.

The health payload includes:

- `mode` indicates whether turn-based fallback or streaming mode is active.
