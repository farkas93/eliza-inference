import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def fake_stack(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts/lib").mkdir(parents=True)
    for name in ("start-stack", "smoke-test-stack"):
        shutil.copy2(ROOT / "scripts" / name, root / "scripts" / name)
    shutil.copy2(ROOT / "scripts/lib/stack_config.py", root / "scripts/lib/stack_config.py")
    (root / "scripts/lib/common.sh").write_text(
        'load_env() { BASE_VENV="$TEST_BASE_VENV"; ELIZA_STACK_CONFIG="$TEST_STACK"; }\n'
        'stack_config_path() { printf "%s\\n" "$1"; }\n')
    config = root / "stack.toml"
    config.write_text('''
[[services]]
name="stt"
profile="stt/test"
health_url="http://example/stt"
[[services]]
name="eliza-medium"
profile="medium/test"
health_url="http://example/medium"
[[services]]
name="tts"
profile="tts/test"
health_url="http://example/tts"
''')
    venv = tmp_path / "venv/bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "curl").write_text("#!/bin/sh\nexit 0\n")
    (tools / "curl").chmod(0o755)
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
               TEST_BASE_VENV=str(venv.parent), TEST_STACK=str(config), TEST_CALLS=str(tmp_path / "calls"))
    return root, env


def test_stack_start_continues_other_recipe_services_after_a_start_failure(tmp_path):
    root, env = fake_stack(tmp_path)
    start = root / "scripts/start"
    start.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$TEST_CALLS"\n'
                     'if [ "$1" = eliza-medium ]; then exit 1; fi\n')
    start.chmod(0o755)
    status = root / "scripts/status-stack"
    status.write_text("#!/bin/sh\nexit 0\n")
    status.chmod(0o755)
    result = subprocess.run([str(root / "scripts/start-stack")], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert (tmp_path / "calls").read_text().splitlines() == ["eliza-medium", "stt", "tts"]
    assert "startup incomplete" in result.stderr


def test_stack_smoke_reports_each_failed_service_without_stopping_early(tmp_path):
    root, env = fake_stack(tmp_path)
    smoke = root / "scripts/smoke-test"
    smoke.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$TEST_CALLS"\n'
                     'if [ "$1" = stt ]; then echo "STT HTTP 500" >&2; exit 1; fi\n')
    smoke.chmod(0o755)
    result = subprocess.run([str(root / "scripts/smoke-test-stack")], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert (tmp_path / "calls").read_text().splitlines() == ["stt", "eliza-medium", "tts"]
    assert "STT HTTP 500" in result.stderr
    assert "Stack verification failed" in result.stderr
