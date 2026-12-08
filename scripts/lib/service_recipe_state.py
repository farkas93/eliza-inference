"""Record the checked-in service recipe actually used at process startup."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .runtime_state import save_state, state_lock
else:
    from runtime_state import save_state, state_lock

SERVICES = {"eliza-small", "eliza-medium", "stt", "tts", "vocode-bridge", "voice-assistant"}
APP_SOURCES = {"stt": "services/stt/app.py", "tts": "services/tts/app.py",
               "vocode-bridge": "services/vocode_bridge/app.py"}
GLOBAL_ENV = ("MODEL_HOME", "HF_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
SERVICE_ENV = {
    "eliza-medium": ("LLAMA_SERVER_BIN", "LLAMA_MTP_SERVER_BIN", "LLAMA_QWEN4_MTP_SERVER_BIN",
                     "VLLM_VENV", "SGLANG_VENV", "ELIZA_MEDIUM_AUTORESTART",
                     "ELIZA_MEDIUM_RESTART_DELAY_SECONDS", "ELIZA_MEDIUM_RESTART_MAX_DELAY_SECONDS",
                     "ELIZA_MEDIUM_RESTART_RESET_SECONDS"),
    "eliza-small": ("LLAMA_SERVER_BIN", "VLLM_VENV"),
    "stt": ("STT_VENV",),
    "tts": ("TTS_VENV", "PIPER_BIN"),
    "vocode-bridge": ("VOCODE_VENV",),
    "voice-assistant": ("BASE_VENV",),
}


def fingerprint(root: Path, service: str, profile: str, *, env: dict[str, str] | None = None) -> str:
    if service not in SERVICES or not profile or Path(profile).is_absolute() or ".." in Path(profile).parts:
        raise ValueError("Invalid service recipe identity")
    root = root.resolve()
    profile_path = root / "configs/profiles" / (profile + ".env")
    service_dir = root / "services" / service
    sources = [profile_path, root / "scripts/start", root / "scripts/lib/common.sh", service_dir / "start.sh"]
    sources.extend(sorted(service_dir.glob("start-*.sh")))
    if service in APP_SOURCES:
        sources.append(root / APP_SOURCES[service])
    if service == "eliza-medium":
        sources.extend(root / "scripts/lib" / name for name in
                       ("run-service.sh", "service_supervisor.py", "llamacpp-runtimes.sh", "preflight_profile.py"))
    elif service == "eliza-small":
        sources.append(root / "scripts/lib/preflight_profile.py")
    digest = hashlib.sha256()
    for path in sources:
        content = path.read_bytes()
        name = path.relative_to(root).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big") + name + len(content).to_bytes(8, "big") + content)
    # Hash the actual resolved profile values, not just the profile name: a
    # MODEL_HOME, port or runtime override may have changed since startup.
    keys = set(GLOBAL_ENV) | set(SERVICE_ENV[service])
    for line in profile_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", line)
        if match:
            keys.add(match.group(1))
    code = "import json,os; print(json.dumps({k:os.environ.get(k,'') for k in " + repr(sorted(keys)) + "}, sort_keys=True))"
    try:
        result = subprocess.run(["bash", "-c", 'set -a; source "$1"; exec "$2" -c "$3"',
                                 "profile", str(profile_path), sys.executable, code],
                                env=os.environ if env is None else env, capture_output=True,
                                text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot evaluate service profile {profile}: {exc}") from exc
    if result.returncode:
        raise ValueError(f"Cannot evaluate service profile {profile}: {result.stderr.strip()}")
    try:
        values = json.loads(result.stdout)
    except ValueError as exc:
        raise ValueError(f"Invalid service profile output for {profile}") from exc
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    digest.update(len(encoded).to_bytes(8, "big") + encoded)
    return digest.hexdigest()


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("services"), dict)
            or any(not isinstance(entry, dict) for entry in value["services"].values())):
        raise ValueError(f"Invalid service recipe state: {path}")
    return value["services"]


def record(path: Path, root: Path, service: str, profile: str) -> None:
    revision = fingerprint(root, service, profile)
    with state_lock(path):
        state = load(path)
        state[service] = {"profile": profile, "fingerprint": revision}
        save_state(path, {"version": 1, "services": state})


def clear(path: Path, service: str) -> None:
    if not path.exists():
        return
    with state_lock(path):
        state = load(path)
        if service in state:
            del state[service]
            save_state(path, {"version": 1, "services": state})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record", "clear"))
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--service", required=True)
    parser.add_argument("--profile")
    args = parser.parse_args()
    if args.command == "record":
        if not args.profile:
            parser.error("record requires --profile")
        record(args.state, args.root, args.service, args.profile)
    else:
        clear(args.state, args.service)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
