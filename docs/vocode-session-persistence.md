# Voice session persistence design

Status: proposed design. Iteration 1 scope is text-only session persistence into
the shared Redis session protocol; user-audio upload is a documented follow-up.

## Goal

Persist vocode-bridge voice conversations as sessions in the shared nlp session
protocol (`nlp-data-ops` contracts in Redis), so voice turns flow through the
existing data pipeline:

```text
bridge → Redis sessions → raw_sessions_export → review/moderation
       → cleaned-sessions → SFT/DPO releases
```

The bridge already produces everything a session needs per turn: the user
transcript (STT), assistant text (LLM), timestamps, a session id
(`bridge_<uuid hex>`, `services/vocode_bridge/app.py`) and the active model
route. Today this state lives only in memory (`_debug_sessions`) and is lost on
restart.

## Non-goals (iteration 1)

- No user-audio upload; see the follow-up section.
- No GenieTor client changes; the bridge owns persistence.
- No `nlp-server` worker consumption: voice turns are complete when committed,
  the prompt→worker→answer loop does not apply.
- No `nlp-rest-api` ingestion endpoint; the bridge writes via `nlp-data-ops`
  directly.

## Ecosystem facts

| Component | Relevance |
| --- | --- |
| `nlp-data-ops` 0.6.x (source at 0.6.1) | `Session`/`SessionMeta`/`Artifact` models, `SessionWriter`/`SessionReader`, output contract v4, guarded writes with deletion fences, `ObjectStorageProvider` with a named `audio()` bucket |
| `eliza-data-pipelines` | Pins `nlp-data-ops==0.3.3`; `raw_sessions_export` reads Redis via `SessionReader.from_env()` and writes immutable bundles to `raw-sessions`; the v4 adoption plan lives in `docs/nlp-output-contract-v4-migration.md` |
| `nlp-rest-api` | HTTP control plane for chat sessions built around async worker consumption; not a natural append path for a voice orchestrator |
| `nlp-server` | Audio-artifact precedent: an `audio` artifact carries a blob reference while bytes live in the audio bucket |

## Write path

The bridge adds `nlp-data-ops` to the vocode venv (dependency list and import
check in `scripts/installation-suite/install-vocode`) and uses
`SessionWriter.from_env()`.

Rationale: the bridge already orchestrates the full turn; the REST API session
flow assumes worker consumption voice sessions do not have; and a separate
importer would need a durable event log the bridge does not keep.

Confirm an immutable 0.6.x wheel is published to the Gitea PyPI registry before
pinning; publication happens through the authorized release workflow, not from
agent sessions.

Profile configuration (`configs/profiles/vocode/bridge-small.env`,
`bridge-medium.env`):

```bash
BRIDGE_SESSION_PERSISTENCE=false   # opt-in; default off
SESSION_DB_HOST=...
SESSION_DB_PORT=6379
SESSION_DB_NAME=0
SESSION_DB_PASSWORD=...            # secret; never commit values
BRIDGE_SESSION_OWNER=...            # chat-app user id; required for visibility
```

`nlp-data-ops` settings read `SESSION_DB_*` with `REDIS_*` fallbacks.

## Session lifecycle

- **WS connect** (`@app.websocket("/ws")`): build a `Session` with
  `id` = bridge session id, `name` (for example `voice session <short-id>`),
  `model` = active LLM route model (`ELIZA_SMALL_MODEL`), `session_type` =
  `CHAT`, `session_state` = `ACTIVE`, `owner` = `BRIDGE_SESSION_OWNER` (the
  chat-app user id; see Chat app visibility), `created` = now as an integer
  epoch (the chat list drops sessions without a valid `created`),
  `thinking=False`. Then `ensure_session_meta` and add the session id to the
  `chatsession_list:<owner>` index set, which `nlp-data-ops` does not
  maintain. Creation is queued, never blocking on the handshake.
- **Turn finalize** (transcript and assistant text exist, around TTS): append
  two artifacts with `append_artifact_with_index(session_id, role, artifact)`:
  - user: `role="user"`, `artifact="text"`, `content=<transcript>`
  - assistant: `role="assistant"`, `artifact="text"`, `content=<assistant_text>`

  The writer allocates v4 locators `(msg_index, index)`, stamps
  `output_contract_version`/`generation_id`, updates `current_msg_states` and
  queues the `artifact.committed` event inside a WATCH/CAS transaction.
- **WS disconnect**: `set_session_state(session_id, INACTIVE)` and flush queued
  writes. Do not archive and do not remove the session from the owner's
  `chatsession_list` index — INACTIVE sessions stay listed. Review and
  deletion are pipeline concerns.
- Tool turns: iteration 1 persists the text artifacts only. `tool_call` and
  `tool_result` artifacts are iteration 2; the contract supports them natively.

## Session type

`SessionType` has no voice member (`CHAT=0` … `WORKER=6`). Iteration 1 writes
`CHAT` plus an extra marker field on the session hash (the models allow extra
fields, and readers treat unknown extras as forward-compatible). A proper
`VOICE` enum member is a small `nlp-data-ops` addition to track separately.

## Chat app visibility

The chat app lists sessions two ways, both owner-scoped:

- `GET /session/list` scans `session:*` and keeps sessions whose `owner`
  equals the authenticated user id, in states ACTIVE/INACTIVE/GENERATING/
  ARCHIVED/SEARCHING_WEB. There is no session-type exclusion on this path.
- `GET /chat/list` reads the per-user index set `chatsession_list:<user_id>`.
  The REST API populate it on session create; a direct `nlp-data-ops` writer
  does not, so the bridge must `SADD` the session id there itself.

Consequences for the design:

- `owner` must be the chat-app user id (`BRIDGE_SESSION_OWNER` in the
  homelab single-user setup; per-user ids from GenieTor once identity and
  auth exist). With a device-level owner the sessions still persist and reach
  the data pipeline, but stay invisible in the chat app.
- The bridge writes to the same Redis instance and database the chat app
  reads.
- Transcripts and assistant replies are plain `text` artifacts and render as
  normal chat history; future `audio` artifacts follow the nlp-server
  reference pattern.

## Concurrency and failure isolation

The turn loop is blocking per connection; persistence must never add latency to
or fail a voice turn:

- Bounded single-writer background queue per bridge process (thread +
  `queue.Queue`). Redis calls, including the writer's 20-attempt WATCH/CAS
  retries, run only on that thread.
- Best-effort semantics: log and count drops on Redis failure; the turn
  continues. Drop-oldest when the queue is full; transcripts and assistant
  texts are small.
- Guarded writes honor the deletion fences (`session_deleted_ids`,
  `DELETION_PENDING`) automatically; the bridge never bypasses them.

## Contract-version ordering

- The bridge pins `nlp-data-ops` 0.6.x, so new sessions declare output contract
  **4**.
- The pipeline still pins 0.3.3: `raw_sessions_export` decodes retained
  snapshots and classifies output versions >= 2 under a `contract=v2` export
  folder. Voice sessions are captured and exported, but v4 semantics (per-
  artifact declarations, generation ids, strict locators) are not fully
  interpreted until the pipeline migration lands.
- Decision: the bridge writes honest v4 declarations now. Completing the
  pipeline's 0.6.0 adoption (existing migration guide) is a prerequisite for
  **using** voice data in training releases, not for capture. Writing
  legacy-declared sessions from a new producer is not recommended: relabelling
  historical evidence is not a runtime write.

## Identity, privacy, retention

- Transcripts are personal data. The existing review states (`unreviewed` …
  `delete_candidate`) and audited deletion apply; the bridge only writes, never
  deletes.
- Owner: `BRIDGE_SESSION_OWNER` carries the chat-app user id so sessions are
  visible there (see Chat app visibility); per-session user ids from GenieTor
  supersede it once identity exists.
- Retention lives in the pipeline/review layer, not in the bridge.

## Follow-up: user audio (iteration 2, deferred)

- The transcriber already buffers per-turn PCM16 and can produce WAV
  (`_pcm16_to_wav`; sample rate parsed from mime type, default 16000).
- Sketch: on turn finalize, upload the user WAV to the audio bucket
  (`ObjectStorageProvider.audio()`; `STORAGE_*` env; consider
  `STORAGE_S3_LEGACY_COMPAT` for older MinIO gateways) and append an `audio`
  artifact in the same user message group whose content references the blob
  name, following the nlp-server precedent.
- Proposed key layout: `voice/<yyyy>/<mm>/<session_id>/turn_<msg_index>.wav`.
- Policy prerequisites before enabling: a recording signal in the GenieTor UI
  (consent), a retention decision, and input chunks only — never assistant TTS
  audio.

## Testing and acceptance

- Unit: persistence module against in-memory/fakeredis Redis — session fields,
  artifact roles and locators, queue drop policy, and no exception escaping
  into the WS loop.
- Integration: staging Redis; run a smoke turn
  (`clients/audio/vocode_bridge_test.py`); verify with
  `SessionReader.get_chat_history`; check the session appears in the owner's
  `chatsession_list` index (chat-app listing) and that export classification
  survives a `raw_sessions_export` dry run.
- Repo checks: `workspace-dev verify` and
  `./scripts/validate-profile-references` after profile env additions.

## Open questions

1. Session granularity: one session per WS connection (recommended) or per
   turn?
2. Owner identity: `BRIDGE_SESSION_OWNER` must carry the chat-app user id for
   visibility — confirm the value and who maintains it; per-user ids come
   later from GenieTor.
3. `SessionType`: ship `CHAT` plus marker now and propose `VOICE` to
   `nlp-data-ops` separately?
4. Tool artifacts deferred to iteration 2 — confirm text-only first.
5. Network reachability and auth from the spark host to Redis (and later
   MinIO).