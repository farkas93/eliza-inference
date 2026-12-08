from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile
import textwrap
import unittest

from scripts.lib.environment import EnvironmentManager


ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
START = ROOT_DIR / "scripts" / "start"
RESTART = ROOT_DIR / "scripts" / "restart"
STOP = ROOT_DIR / "scripts" / "stop"


class ServiceLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.temp_path = pathlib.Path(self.temporary_dir.name)
        self.bin_dir = self.temp_path / "bin"
        self.bin_dir.mkdir()
        fake_tmux = self.bin_dir / "tmux"
        fake_tmux.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env bash
                set -euo pipefail
                command_name="${1:-}"
                printf '%s\n' "$@" >> "$FAKE_TMUX_ARGS"
                shift || true
                session=""
                while [[ $# -gt 0 ]]; do
                  if [[ "$1" == "-t" || "$1" == "-s" ]]; then
                    session="${2:-}"
                    shift 2
                  else
                    shift
                  fi
                done
                marker="$FAKE_TMUX_DIR/$session"
                case "$command_name" in
                  has-session) [[ -f "$marker" ]] ;;
                  new-session)
                    if [[ -n "${ELIZA_ENVIRONMENT_LOCK_FD:-}" && -e "/proc/$$/fd/$ELIZA_ENVIRONMENT_LOCK_FD" ]]; then
                      touch "$FAKE_TMUX_DIR/lock-leaked"
                    fi
                    if [[ "${FAKE_TMUX_FAIL_NEW:-false}" != "true" ]]; then
                      touch "$marker"
                    fi
                    ;;
                  kill-session) rm -f "$marker" ;;
                  *) exit 2 ;;
                esac
                """
            ),
            encoding="utf-8",
        )
        fake_tmux.chmod(0o755)

        self.state_path = self.temp_path / "service_profiles.json"
        self.env = os.environ.copy()
        self.env.update(
            {
                "PATH": f"{self.bin_dir}:{self.env['PATH']}",
                "BASE_VENV": str(ROOT_DIR / ".venv"),
                "FAKE_TMUX_DIR": str(self.temp_path),
                "FAKE_TMUX_ARGS": str(self.temp_path / "tmux-args"),
                "LOG_DIR": str(self.temp_path / "logs"),
                "RUNTIME_STATE_FILE": str(self.state_path),
                "ELIZA_ENVIRONMENT_STATE": str(self.temp_path / "environment.json"),
                "START_LIVENESS_DELAY_SECONDS": "0",
            }
        )

    def tearDown(self) -> None:
        self.temporary_dir.cleanup()

    def run_command(self, command: pathlib.Path, profile: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(command), "eliza-small", "--profile", profile],
            cwd=ROOT_DIR,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def load_state(self) -> dict[str, str]:
        if not self.state_path.exists():
            return {}
        with self.state_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_start_rejects_different_profile_for_live_session(self) -> None:
        first = "small/gemma4-e4b-q4-llamacpp-128k"
        second = "small/gemma4-e2b-q4-llamacpp-8k"

        self.assertEqual(self.run_command(START, first).returncode, 0)
        result = self.run_command(START, second)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already running with profile", result.stderr)
        self.assertEqual(self.load_state()["eliza-small"], first)

    def test_restart_switches_recorded_profile(self) -> None:
        first = "small/gemma4-e4b-q4-llamacpp-128k"
        second = "small/gemma4-e2b-q4-llamacpp-8k"

        self.assertEqual(self.run_command(START, first).returncode, 0)
        result = self.run_command(RESTART, second)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.load_state()["eliza-small"], second)

    def test_stop_cannot_race_a_lifecycle_operation(self) -> None:
        profile = "small/gemma4-e4b-q4-llamacpp-128k"
        self.assertEqual(self.run_command(START, profile).returncode, 0)
        manager = EnvironmentManager(ROOT_DIR, state_path=pathlib.Path(self.env["ELIZA_ENVIRONMENT_STATE"]))
        with manager.lock():
            result = self.run_command(STOP, profile)
        self.assertEqual(result.returncode, 3)
        self.assertIn("Another host environment operation", result.stderr)
        self.assertTrue((self.temp_path / "eliza-small").exists())

    def test_restart_in_failed_mode_does_not_stop_the_existing_service(self) -> None:
        profile = "small/gemma4-e4b-q4-llamacpp-128k"
        self.assertEqual(self.run_command(START, profile).returncode, 0)
        pathlib.Path(self.env["ELIZA_ENVIRONMENT_STATE"]).write_text(
            json.dumps({"version": 1, "phase": "failed", "restore": []}))
        result = self.run_command(RESTART, profile)
        self.assertEqual(result.returncode, 3)
        self.assertTrue((self.temp_path / "eliza-small").exists())

    def test_start_records_canonical_profile_for_alias(self) -> None:
        result = self.run_command(START, "small/gemma4-e2b-fast")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.load_state()["eliza-small"],
            "small/gemma4-e2b-q4-llamacpp-8k",
        )
        recipe = json.loads((self.temp_path / "service_recipes.json").read_text())
        self.assertEqual(recipe["services"]["eliza-small"]["profile"], "small/gemma4-e2b-q4-llamacpp-8k")
        self.assertEqual(len(recipe["services"]["eliza-small"]["fingerprint"]), 64)

    def test_small_service_receives_the_current_host_environment(self) -> None:
        self.env["MODEL_HOME"] = str(self.temp_path / "current-models")
        self.env["ELIZA_SMALL_PORT"] = "9123"
        result = self.run_command(START, "small/gemma4-e4b-q4-llamacpp-128k")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.temp_path / "tmux-args").read_text()
        self.assertIn("MODEL_HOME=" + self.env["MODEL_HOME"], args)
        self.assertIn("ELIZA_SMALL_PORT=9123", args)
        self.assertFalse((self.temp_path / "lock-leaked").exists())

    def test_stt_launch_uses_current_environment_even_with_stale_tmux_server(self) -> None:
        root = self.temp_path / "repo with spaces"
        (root / "scripts/lib").mkdir(parents=True)
        (root / "configs/profiles/stt").mkdir(parents=True)
        (root / "services/stt").mkdir(parents=True)
        for relative in ("scripts/start", "scripts/lib/common.sh", "scripts/lib/environment.py",
                         "scripts/lib/runtime_state.py", "scripts/lib/slurm_access.py", "scripts/lib/slurm_admin.py",
                         "scripts/lib/service_recipe_state.py"):
            shutil.copy2(ROOT_DIR / relative, root / relative)
        (root / "configs/profiles/stt/test.env").write_text(
            'SERVICE_NAME="stt"\nBACKEND="faster-whisper"\nMODEL_DIR="$MODEL_HOME/stt"\n'
            'PORT="${STT_PORT:-8011}"\n')
        output = self.temp_path / "service-env"
        launcher = root / "services/stt/start.sh"
        launcher.write_text('#!/bin/bash\nprintf "%s|%s|%s" "$MODEL_DIR" "$PORT" "$STT_VENV" > '
                            + shlex.quote(str(output)) + "\n")
        launcher.chmod(0o755)
        (root / "services/stt/app.py").write_text("server source")
        tmux = self.bin_dir / "tmux"
        tmux.write_text('''#!/bin/bash
set -eu
case "$1" in
  has-session) [[ -f "$FAKE_TMUX_DIR/eliza-stt" ]] ;;
  new-session)
    touch "$FAKE_TMUX_DIR/eliza-stt"
    command="${@: -1}"
    env -i HOME="$HOME" PATH="/usr/bin:/bin" bash -c "$command"
    ;;
  kill-session) rm -f "$FAKE_TMUX_DIR/eliza-stt" ;;
esac
''')
        tmux.chmod(0o755)
        env = dict(self.env, ELIZA_HOST="unit-test", MODEL_HOME=str(self.temp_path / "current models"),
                   STT_PORT="9123", STT_VENV=str(self.temp_path / "current stt"))
        result = subprocess.run([str(root / "scripts/start"), "stt", "--profile", "stt/test"],
                                cwd=root, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_text(),
                         f'{self.temp_path / "current models/stt"}|9123|{self.temp_path / "current stt"}')

    def test_failed_launch_does_not_record_profile(self) -> None:
        self.env["FAKE_TMUX_FAIL_NEW"] = "true"
        result = self.run_command(START, "small/gemma4-e4b-q4-llamacpp-128k")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exited during startup", result.stderr)
        self.assertNotIn("eliza-small", self.load_state())

    def test_medium_launch_uses_supervisor_and_forwards_current_environment(self) -> None:
        profile = "medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k"
        self.env["ELIZA_MEDIUM_RESTART_DELAY_SECONDS"] = "7"
        self.env["SERVICE_SUPERVISOR_DIR"] = str(self.temp_path / "runtime")
        result = subprocess.run([str(START), "eliza-medium", "--profile", profile],
                                cwd=ROOT_DIR, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.temp_path / "tmux-args").read_text()
        self.assertIn("scripts/lib/run-service.sh", args)
        self.assertIn("ELIZA_MEDIUM_RESTART_DELAY_SECONDS=7", args)
        self.assertEqual(self.load_state()["eliza-medium"], profile)

    def test_switching_from_flash_stops_the_live_backend_not_the_new_one(self) -> None:
        docker = self.bin_dir / "docker"
        docker.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$FAKE_DOCKER_ARGS"\n'
                          'if [[ "$1" == "inspect" ]]; then printf "running\\n"; fi\n')
        docker.chmod(0o755)
        self.env["FAKE_DOCKER_ARGS"] = str(self.temp_path / "docker-args")
        self.env["FLASH_CONTAINER"] = "old-flash-container"
        self.env["SERVICE_SUPERVISOR_DIR"] = str(self.temp_path / "runtime")
        old_profile = ROOT_DIR / "configs/profiles/medium/qwen38-flash-switch-test-tmp.env"
        old_profile.write_text(
            (ROOT_DIR / "configs/deprecated/medium/qwen3.8-flash-next-flash-docker-500k.env")
            .read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self.addCleanup(old_profile.unlink, missing_ok=True)
        old = "medium/qwen38-flash-switch-test-tmp"
        new = "medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k"
        first = subprocess.run([str(START), "eliza-medium", "--profile", old],
                               cwd=ROOT_DIR, env=self.env, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        changed = subprocess.run([str(RESTART), "eliza-medium", "--profile", new],
                                 cwd=ROOT_DIR, env=self.env, capture_output=True, text=True)
        self.assertEqual(changed.returncode, 0, changed.stderr)
        # The live profile explicitly selects this container; the new native
        # profile has no Docker cleanup hook at all.
        self.assertIn("stop qwen38-flash", (self.temp_path / "docker-args").read_text())
        self.assertEqual(self.load_state()["eliza-medium"], new)


if __name__ == "__main__":
    unittest.main()
