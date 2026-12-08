import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def stub_stt_install(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts/installation-suite").mkdir(parents=True)
    (root / "scripts/lib").mkdir()
    (root / "configs/runtime").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/installation-suite/install-stt", root / "scripts/installation-suite/install-stt")
    shutil.copy2(ROOT / "configs/runtime/stt.requirements.txt", root / "configs/runtime/stt.requirements.txt")
    profile = root / "stt.env"
    profile.write_text('SERVICE_NAME="stt"\nMODEL_DIR="$TEST_MODEL_DIR"\n')
    (root / "scripts/lib/common.sh").write_text(
        'load_env() { STT_VENV="$TEST_STT_VENV"; }\n'
        'resolve_profile_path() { printf "%s\\n" "$TEST_PROFILE"; }\n'
        'ensure_venv() { :; }\n')
    model = tmp_path / "model"
    model.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (model / name).write_text("fixture")
    venv = tmp_path / "venv/bin"
    venv.mkdir(parents=True)
    python = venv / "python"
    python.write_text('''#!/bin/bash
set -eu
if [[ "${1:-}" == "-c" && ! -f "$REPAIRED" ]]; then
  echo "broken faster-whisper import" >&2
  exit 1
fi
exit 0
''')
    python.chmod(0o755)
    tools = tmp_path / "bin"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text('''#!/bin/bash
printf '%s\\n' "$*" >> "$UV_LOG"
if [[ " $* " == *" --reinstall "* ]]; then touch "$REPAIRED"; fi
''')
    uv.chmod(0o755)
    env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
               TEST_STT_VENV=str(venv.parent), TEST_PROFILE=str(profile), TEST_MODEL_DIR=str(model),
               REPAIRED=str(tmp_path / "repaired"), UV_LOG=str(tmp_path / "uv.log"))
    return root, env


def test_stt_setup_reinstalls_a_broken_runtime_before_verifying(tmp_path):
    root, env = stub_stt_install(tmp_path)
    result = subprocess.run([str(root / "scripts/installation-suite/install-stt"), "--no-download"],
                            cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Repairing incomplete or incompatible STT runtime packages" in result.stdout
    assert "--reinstall" in (tmp_path / "uv.log").read_text()


def test_stt_check_does_not_reinstall_a_broken_runtime(tmp_path):
    root, env = stub_stt_install(tmp_path)
    result = subprocess.run([str(root / "scripts/installation-suite/install-stt"), "--no-install", "--no-download"],
                            cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "STT runtime import or audio decode verification failed" in result.stderr
    assert not (tmp_path / "uv.log").exists()


def test_stt_check_exercises_audio_decoding_even_when_imports_succeed(tmp_path):
    root, env = stub_stt_install(tmp_path)
    python = Path(env["TEST_STT_VENV"]) / "bin/python"
    python.unlink()
    python.symlink_to(sys.executable)
    modules = tmp_path / "modules"
    modules.mkdir()
    for name in ("fastapi", "uvicorn", "multipart"):
        (modules / f"{name}.py").write_text("")
    backend = modules / "faster_whisper"
    backend.mkdir()
    (backend / "__init__.py").write_text("")
    (backend / "audio.py").write_text('''
import wave
def decode_audio(audio):
    with wave.open(audio, "rb") as wav:
        assert wav.getframerate() == 16000 and wav.getnframes() == 1600
    raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
''')
    env["PYTHONPATH"] = str(modules)
    result = subprocess.run([str(root / "scripts/installation-suite/install-stt"), "--no-install", "--no-download"],
                            cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "unexpected keyword argument 'metadata_errors'" in result.stderr
    assert "audio decode verification failed" in result.stderr
    assert not (tmp_path / "uv.log").exists()
