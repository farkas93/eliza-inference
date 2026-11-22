from __future__ import annotations

import importlib.util
import os
import pathlib
import socket
import subprocess
import unittest
from unittest.mock import patch

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
HOSTS_DIR = ROOT_DIR / "configs" / "hosts"


def run_bash(script: str, env: dict[str, str] | None = None) -> str:
    merged = dict(os.environ, **(env or {}))
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=ROOT_DIR,
        env=merged,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout


def load_host_detect():
    spec = importlib.util.spec_from_file_location("host_detect", ROOT_DIR / "scripts/lib/host_detect.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HostConfigTest(unittest.TestCase):
    def test_spark_host_file_reproduces_builtin_defaults(self) -> None:
        text = (HOSTS_DIR / "spark.env").read_text()
        self.assertIn('ELIZA_HOST_CLASS="spark-128gb"', text)
        self.assertIn(
            'DEFAULT_PROFILE_eliza_medium="medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k"',
            text,
        )
        self.assertIn('ELIZA_STACK_CONFIG="configs/eliza-stack.toml"', text)

    def test_desktop_host_file_targets_24gb_node(self) -> None:
        text = (HOSTS_DIR / "desktop.env").read_text()
        self.assertIn('ELIZA_HOST_CLASS="desktop-24gb"', text)
        self.assertIn('ELIZA_STACK_CONFIG="configs/eliza-stack.desktop.toml"', text)
        self.assertIn(
            'DEFAULT_PROFILE_eliza_medium="medium/qwen3.8-27b-ud-iq4-xs-24gb-192k"',
            text,
        )

    def test_host_default_profile_is_used_when_no_profile_given(self) -> None:
        out = run_bash(
            'source scripts/lib/common.sh; load_env; '
            'parse_service_profile eliza-medium >/dev/null; printf "%s" "$PROFILE"',
            {"ELIZA_HOST": "desktop"},
        )
        self.assertEqual(out.strip(), "medium/qwen3.8-27b-ud-iq4-xs-24gb-192k")

    def test_builtin_defaults_survive_without_a_host_match(self) -> None:
        out = run_bash(
            'source scripts/lib/common.sh; load_env; '
            'parse_service_profile eliza-medium >/dev/null; printf "%s" "$PROFILE"',
            {"ELIZA_HOST": "no-such-host"},
        )
        self.assertEqual(out.strip(), "medium/qwen3.8-flash-next-ud-iq4-xs-llamacpp-mtp-256k")

    def test_stack_config_follows_the_host_file(self) -> None:
        out = run_bash(
            'source scripts/lib/common.sh; load_env; '
            'stack_config_path "${ELIZA_STACK_CONFIG:-configs/eliza-stack.toml}"',
            {"ELIZA_HOST": "desktop"},
        )
        self.assertTrue(out.strip().endswith(str(pathlib.Path("configs/eliza-stack.desktop.toml"))))
        self.assertTrue(pathlib.Path(out.strip()).is_file())

    def test_explicit_stack_config_overrides_the_host_file(self) -> None:
        out = run_bash(
            'source scripts/lib/common.sh; load_env; '
            'stack_config_path "${ELIZA_STACK_CONFIG:-configs/eliza-stack.toml}"',
            {"ELIZA_HOST": "desktop", "ELIZA_STACK_CONFIG": "/tmp/stack.toml"},
        )
        self.assertEqual(out.strip(), "/tmp/stack.toml")

    def test_environment_defaults_win_over_host_file(self) -> None:
        out = run_bash(
            'source scripts/lib/common.sh; load_env; '
            'parse_service_profile eliza-medium >/dev/null; printf "%s" "$PROFILE"',
            {
                "ELIZA_HOST": "desktop",
                "DEFAULT_PROFILE_eliza_medium": "medium/qwen3.8-27b-ud-iq4-xs-24gb-4x32k",
            },
        )
        self.assertEqual(out.strip(), "medium/qwen3.8-27b-ud-iq4-xs-24gb-4x32k")

    def test_detection_matches_hostname_and_refuses_ambiguity(self) -> None:
        module = load_host_detect()
        with patch.object(module, "gpu_matches", return_value=False):
            with patch.object(socket, "gethostname", return_value="eliza-desktop"):
                self.assertEqual(module.detect(HOSTS_DIR), "desktop")
            with patch.object(socket, "gethostname", return_value="dgx-spark.lan"):
                self.assertEqual(module.detect(HOSTS_DIR), "spark")
            with patch.object(socket, "gethostname", return_value="unclassified-box"):
                self.assertEqual(module.detect(HOSTS_DIR), "")


if __name__ == "__main__":
    unittest.main()
