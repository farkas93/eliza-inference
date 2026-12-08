import os
from pathlib import Path

import pytest

from scripts.lib.service_recipe_state import clear, fingerprint, load, record


def test_service_recipe_records_and_detects_profile_and_launcher_drift(tmp_path):
    root = tmp_path / "repo"
    profile = root / "configs/profiles/stt/test.env"
    profile.parent.mkdir(parents=True)
    profile.write_text('SERVICE_NAME="stt"\nMODEL_DIR="$MODEL_HOME/stt"\n')
    (root / "scripts/lib").mkdir(parents=True)
    (root / "scripts/start").write_text("start")
    (root / "scripts/lib/common.sh").write_text("common")
    (root / "services/stt").mkdir(parents=True)
    (root / "services/stt/start.sh").write_text("launch")
    (root / "services/stt/app.py").write_text("server")
    state_path = tmp_path / "service-recipes.json"
    record(state_path, root, "stt", "stt/test")
    old = load(state_path)["stt"]["fingerprint"]
    assert old == fingerprint(root, "stt", "stt/test")
    first_env = dict(os.environ, MODEL_HOME="/first")
    second_env = dict(os.environ, MODEL_HOME="/second")
    assert fingerprint(root, "stt", "stt/test", env=first_env) != fingerprint(root, "stt", "stt/test", env=second_env)
    profile.write_text('SERVICE_NAME="stt"\nDEVICE="cpu"\n')
    assert fingerprint(root, "stt", "stt/test") != old
    record(state_path, root, "stt", "stt/test")
    updated = load(state_path)["stt"]["fingerprint"]
    (root / "services/stt/start.sh").write_text("changed launch")
    assert fingerprint(root, "stt", "stt/test") != updated
    clear(state_path, "stt")
    assert load(state_path) == {}
    state_path.write_text('{"custom":{"owner":"user"}}')
    with pytest.raises(ValueError, match="Invalid service recipe state"):
        record(state_path, root, "stt", "stt/test")
    assert state_path.read_text() == '{"custom":{"owner":"user"}}'
