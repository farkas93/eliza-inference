from __future__ import annotations

import pathlib
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.vocode_bridge import persistence  # noqa: E402
from services.vocode_bridge.persistence import PersistenceConfig, SessionPersistence  # noqa: E402


class FakeModel:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEnumMember:
    def __init__(self, value):
        self.value = value


class FakeSessionState:
    ACTIVE = FakeEnumMember(1)
    INACTIVE = FakeEnumMember(0)


class FakeSessionType:
    CHAT = FakeEnumMember(0)


FAKE_MODELS = SimpleNamespace(
    Session=FakeModel, Artifact=FakeModel, SessionState=FakeSessionState, SessionType=FakeSessionType
)


class FakeRedisClient:
    def __init__(self):
        self.sadd_calls = []

    def sadd(self, key, member):
        self.sadd_calls.append((key, member))


class FakeWriter:
    def __init__(self):
        self.upserted = []
        self.meta_ensured = []
        self.appended = []
        self.state_changes = []
        self.redis_client = FakeRedisClient()

    def upsert_session(self, session):
        self.upserted.append(session)

    def ensure_session_meta(self, session_id):
        self.meta_ensured.append(session_id)

    def append_artifact_with_index(self, session_id, role, artifact):
        self.appended.append((session_id, role, artifact))

    def set_session_state(self, session_id, state):
        self.state_changes.append((session_id, state))


@pytest.fixture
def fake_writer(monkeypatch):
    writer = FakeWriter()
    monkeypatch.setattr(persistence, "_nlp_models", lambda: FAKE_MODELS)
    return writer


def make_persistence(writer, **config_overrides):
    config = PersistenceConfig(
        enabled=True, owner="user-1", model="test-model", **config_overrides
    )
    return SessionPersistence(config=config, writer_factory=lambda: writer)


def drain(instance):
    instance._queue.join()


def test_module_imports_without_nlp_data_ops():
    assert "nlp_data_ops" not in sys.modules


@pytest.mark.parametrize("raw", ["true", "1", "yes", "on", "TRUE"])
def test_config_from_env_enabled(monkeypatch, raw):
    monkeypatch.setenv("BRIDGE_SESSION_PERSISTENCE", raw)
    monkeypatch.setenv("BRIDGE_SESSION_OWNER", "user-9")
    monkeypatch.setenv("ELIZA_SMALL_MODEL", "qwen4-35b-a3b-ud-iq4-xs-256k")
    config = PersistenceConfig.from_env()
    assert config.enabled is True
    assert config.owner == "user-9"
    assert config.model == "qwen4-35b-a3b-ud-iq4-xs-256k"


@pytest.mark.parametrize("raw", ["false", "0", "no", "off", ""])
def test_config_from_env_disabled(monkeypatch, raw):
    monkeypatch.setenv("BRIDGE_SESSION_PERSISTENCE", raw)
    assert PersistenceConfig.from_env().enabled is False


def test_config_from_env_defaults(monkeypatch):
    for name in ("BRIDGE_SESSION_PERSISTENCE", "BRIDGE_SESSION_OWNER", "ELIZA_SMALL_MODEL"):
        monkeypatch.delenv(name, raising=False)
    config = PersistenceConfig.from_env()
    assert config.enabled is False
    assert config.owner == "genietor-device"
    assert config.model == "default"


def test_disabled_is_noop():
    def factory():
        raise AssertionError("writer must not be built when disabled")

    instance = SessionPersistence(
        config=PersistenceConfig(enabled=False, owner="user-1", model="m"),
        writer_factory=factory,
    )
    assert instance._thread is None
    instance.record_turn("bridge_1", "hello", "hi")
    instance.deactivate("bridge_1")
    assert instance.stats() == {
        "enabled": False,
        "dropped": 0,
        "errors": 0,
        "sessions_created": 0,
    }


def test_record_turn_creates_session_and_appends_pair(fake_writer):
    instance = make_persistence(fake_writer)
    try:
        instance.record_turn("bridge_abc123", "hello", "hi there")
        drain(instance)
    finally:
        instance.stop()

    assert len(fake_writer.upserted) == 1
    session = fake_writer.upserted[0]
    assert session.id == "bridge_abc123"
    assert session.owner == "user-1"
    assert session.model == "test-model"
    assert session.session_state == 1
    assert session.session_type == 0
    assert session.thinking is False
    assert session.voice is True
    assert isinstance(session.created, int)
    assert fake_writer.meta_ensured == ["bridge_abc123"]
    assert fake_writer.redis_client.sadd_calls == [("chatsession_list:user-1", "bridge_abc123")]

    assert [(sid, role) for sid, role, _ in fake_writer.appended] == [
        ("bridge_abc123", "user"),
        ("bridge_abc123", "assistant"),
    ]
    assert fake_writer.appended[0][2].artifact == "text"
    assert fake_writer.appended[0][2].content == "hello"
    assert fake_writer.appended[1][2].content == "hi there"


def test_second_turn_reuses_session(fake_writer):
    instance = make_persistence(fake_writer)
    try:
        instance.record_turn("bridge_1", "one", "first")
        instance.record_turn("bridge_1", "two", "second")
        drain(instance)
    finally:
        instance.stop()

    assert len(fake_writer.upserted) == 1
    assert [artifact.content for _, _, artifact in fake_writer.appended] == [
        "one",
        "first",
        "two",
        "second",
    ]


def test_deactivate_marks_inactive_once(fake_writer):
    instance = make_persistence(fake_writer)
    try:
        instance.record_turn("bridge_1", "one", "first")
        instance.deactivate("bridge_1")
        instance.deactivate("bridge_1")
        drain(instance)
    finally:
        instance.stop()

    assert fake_writer.state_changes == [("bridge_1", FakeSessionState.INACTIVE)]


def test_deactivate_without_turn_is_noop(fake_writer):
    instance = make_persistence(fake_writer)
    try:
        instance.deactivate("bridge_1")
        drain(instance)
    finally:
        instance.stop()

    assert fake_writer.upserted == []
    assert fake_writer.state_changes == []


def test_record_turn_ignores_empty_text(fake_writer):
    instance = make_persistence(fake_writer)
    try:
        instance.record_turn("bridge_1", "", "answer")
        instance.record_turn("bridge_1", "question", "  ")
        drain(instance)
    finally:
        instance.stop()

    assert fake_writer.upserted == []
    assert fake_writer.appended == []


def test_backpressure_drops_oldest(fake_writer, monkeypatch):
    entered_upsert = threading.Event()
    release_upsert = threading.Event()

    def blocking_upsert(session):
        entered_upsert.set()
        release_upsert.wait(timeout=5)
        fake_writer.upserted.append(session)

    monkeypatch.setattr(fake_writer, "upsert_session", blocking_upsert)
    instance = make_persistence(fake_writer, queue_size=1)
    try:
        instance.record_turn("bridge_1", "one", "first")
        assert entered_upsert.wait(timeout=5)
        instance.record_turn("bridge_1", "two", "second")
        instance.record_turn("bridge_1", "three", "third")
        release_upsert.set()
        drain(instance)
    finally:
        instance.stop()

    assert [artifact.content for _, _, artifact in fake_writer.appended] == [
        "one",
        "first",
        "three",
        "third",
    ]
    assert instance.stats()["dropped"] == 1


def test_writer_factory_failure_is_counted_and_retried(fake_writer, monkeypatch):
    calls = []

    def flaky_factory():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("redis unavailable")
        return fake_writer

    monkeypatch.setattr(persistence, "_nlp_models", lambda: FAKE_MODELS)
    instance = SessionPersistence(
        config=PersistenceConfig(enabled=True, owner="user-1", model="test-model"),
        writer_factory=flaky_factory,
    )
    try:
        instance.record_turn("bridge_1", "lost", "dropped")
        instance.record_turn("bridge_1", "kept", "saved")
        drain(instance)
    finally:
        instance.stop()

    assert instance.stats()["errors"] == 1
    assert len(fake_writer.upserted) == 1
    assert [artifact.content for _, _, artifact in fake_writer.appended] == ["kept", "saved"]


def test_stop_terminates_worker(fake_writer):
    instance = make_persistence(fake_writer)
    instance.record_turn("bridge_1", "one", "first")
    instance.stop()
    assert instance._thread is None
    instance.record_turn("bridge_1", "two", "second")
    assert [artifact.content for _, _, artifact in fake_writer.appended] == ["one", "first"]
