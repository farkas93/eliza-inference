"""Best-effort Redis session persistence for vocode-bridge voice turns.

Writes voice conversations into the shared nlp session protocol
(nlp-data-ops) so they flow through raw_sessions_export -> review ->
cleaned -> releases. Iteration 1 persists text only: user transcripts and
assistant replies. See docs/vocode-session-persistence.md.

Persistence runs on a bounded background queue and must never block or fail
a voice turn. nlp-data-ops is imported lazily, only when persistence is
enabled, so the bridge starts without it.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

logger = logging.getLogger(__name__)

_STOP = object()  # queue sentinel for worker shutdown


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _nlp_models() -> SimpleNamespace:
    from nlp_data_ops.session import Artifact, Session, SessionState, SessionType

    return SimpleNamespace(
        Artifact=Artifact, Session=Session, SessionState=SessionState, SessionType=SessionType
    )


def _default_writer_factory() -> Any:
    from nlp_data_ops.session import SessionWriter

    return SessionWriter.from_env()


@dataclass(frozen=True)
class PersistenceConfig:
    enabled: bool
    owner: str
    model: str
    queue_size: int = 200

    @classmethod
    def from_env(cls) -> "PersistenceConfig":
        try:
            queue_size = int(os.getenv("BRIDGE_PERSISTENCE_QUEUE_SIZE", "200") or 200)
        except ValueError:
            queue_size = 200
        return cls(
            enabled=_bool_env("BRIDGE_SESSION_PERSISTENCE", False),
            owner=os.getenv("BRIDGE_SESSION_OWNER", "").strip() or "genietor-device",
            model=os.getenv("ELIZA_SMALL_MODEL", "").strip() or "default",
            queue_size=max(1, queue_size),
        )


class SessionPersistence:
    """Queued, best-effort writer for voice sessions.

    ``record_turn`` creates the session lazily on the first turn and then
    appends a user transcript and an assistant reply as one pair.
    ``deactivate`` marks a created session INACTIVE; sessions without turns
    are never created.
    """

    def __init__(
        self,
        config: PersistenceConfig | None = None,
        writer_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config or PersistenceConfig.from_env()
        self._writer_factory = writer_factory or _default_writer_factory
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.config.queue_size)
        self._thread: threading.Thread | None = None
        self._writer_instance: Any = None
        self._created: set[str] = set()
        self._stats_lock = threading.Lock()
        self.dropped = 0
        self.errors = 0
        if self.config.enabled:
            self._start()

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def _start(self) -> None:
        self._thread = threading.Thread(
            target=self._worker, name="vocode-session-persistence", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        while True:
            try:
                self._queue.put_nowait(_STOP)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    pass
        self._thread.join(timeout=timeout)
        self._thread = None

    def record_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        if not self.config.enabled or not session_id:
            return
        user_text = (user_text or "").strip()
        assistant_text = (assistant_text or "").strip()
        if not user_text or not assistant_text:
            return
        self._enqueue(("turn", session_id, user_text, assistant_text))

    def deactivate(self, session_id: str) -> None:
        if not self.config.enabled or not session_id:
            return
        self._enqueue(("deactivate", session_id))

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            dropped, errors = self.dropped, self.errors
        return {
            "enabled": self.config.enabled,
            "dropped": dropped,
            "errors": errors,
            "sessions_created": len(self._created),
        }

    def _enqueue(self, task: tuple[Any, ...]) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(task)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()  # drop the oldest task under backpressure
            self._queue.task_done()
            with self._stats_lock:
                self.dropped += 1
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            with self._stats_lock:
                self.dropped += 1

    def _worker(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task is _STOP:
                    return
                self._dispatch(task)
            except Exception:
                logger.exception("Session persistence task failed: %r", task)
                with self._stats_lock:
                    self.errors += 1
            finally:
                self._queue.task_done()

    def _dispatch(self, task: tuple[Any, ...]) -> None:
        kind = task[0]
        if kind == "turn":
            _, session_id, user_text, assistant_text = task
            self._ensure_session(session_id)
            self._append(session_id, "user", user_text)
            self._append(session_id, "assistant", assistant_text)
        elif kind == "deactivate":
            _, session_id = task
            if session_id in self._created:
                self._writer().set_session_state(session_id, _nlp_models().SessionState.INACTIVE)
                self._created.discard(session_id)

    def _writer(self) -> Any:
        if self._writer_instance is None:
            self._writer_instance = self._writer_factory()
        return self._writer_instance

    def _ensure_session(self, session_id: str) -> None:
        if session_id in self._created:
            return
        models = _nlp_models()
        session = models.Session(
            id=session_id,
            name=f"voice session {session_id[-8:]}",
            model=self.config.model,
            session_state=models.SessionState.ACTIVE.value,
            session_type=models.SessionType.CHAT.value,
            owner=self.config.owner,
            created=int(time.time()),
            thinking=False,
            voice=True,
        )
        writer = self._writer()
        writer.upsert_session(session)
        writer.ensure_session_meta(session_id)
        writer.redis_client.sadd(f"chatsession_list:{self.config.owner}", session_id)
        self._created.add(session_id)

    def _append(self, session_id: str, role: str, content: str) -> None:
        artifact = _nlp_models().Artifact(
            role=role, artifact="text", content=content, created=int(time.time())
        )
        self._writer().append_artifact_with_index(session_id, role, artifact)


PERSISTENCE = SessionPersistence()
