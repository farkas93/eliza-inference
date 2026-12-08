from __future__ import annotations

import pathlib
import os
import shutil
import subprocess
import tempfile
import unittest


ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]


class InstallScriptTest(unittest.TestCase):
    def test_dgx_sglang_source_build_disables_optional_rust_extensions(self) -> None:
        installer = (ROOT_DIR / "scripts" / "installation-suite" / "install-sglang").read_text(
            encoding="utf-8"
        )

        self.assertIn('SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS:-none}"', installer)
        self.assertIn('SGLANG_BUILD_RUST_EXTS="$SGLANG_BUILD_RUST_EXTS" uv pip install', installer)

    def test_clean_system_runs_defaults_and_starts_before_smoke_tests(self) -> None:
        installer = (ROOT_DIR / "scripts" / "installation-suite" / "setup-clean-system").read_text(
            encoding="utf-8"
        )

        self.assertNotIn('if [[ $# -eq 0 ]]', installer)
        start_index = installer.index('"$ROOT_DIR/scripts/restart" eliza-medium')
        smoke_index = installer.index('"$ROOT_DIR/scripts/smoke-test" eliza-medium')
        self.assertLess(start_index, smoke_index)

    def test_clean_system_help_uses_the_selected_stack_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            config = root / "stack.toml"
            config.write_text('''
[[services]]
name = "stt"
profile = "stt/recipe-stt"
[[services]]
name = "tts"
profile = "tts/recipe-tts"
[[services]]
name = "eliza-small"
profile = "small/recipe-small"
[[services]]
name = "eliza-medium"
profile = "medium/recipe-medium"
''')
            env = dict(os.environ, HOME=str(root), ELIZA_HOST="unit-test", ELIZA_STACK_CONFIG=str(config),
                       BASE_VENV=str(root / "missing-venv"))
            result = subprocess.run([str(ROOT_DIR / "scripts/setup"), "clean-system", "--help"],
                                    cwd=ROOT_DIR, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for profile in ("stt/recipe-stt", "tts/recipe-tts", "small/recipe-small", "medium/recipe-medium"):
                self.assertIn("Default: " + profile, result.stdout)

    def test_cli_setup_preserves_an_unmanaged_existing_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            launcher = root / "bin/eliza-cli"
            launcher.parent.mkdir()
            launcher.write_text("#!/bin/sh\n# custom launcher\n")
            env = dict(os.environ, HOME=str(root), ELIZA_CLI_BIN_DIR=str(launcher.parent))
            result = subprocess.run([str(ROOT_DIR / "install-cli"), "--no-completion"], cwd=ROOT_DIR,
                                    env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Preserving CLI launcher", result.stderr)
            self.assertEqual(launcher.read_text(), "#!/bin/sh\n# custom launcher\n")

    def test_cli_path_block_uses_the_future_shell_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            repo = root / "repo"
            (repo / "eliza-cli").mkdir(parents=True)
            shutil.copy2(ROOT_DIR / "install-cli", repo / "install-cli")
            (repo / "eliza-cli/main.py").write_text("# fixture")
            (repo / "eliza-cli/requirements.txt").write_text("# fixture")
            tools = root / "tools"
            tools.mkdir()
            uv = tools / "uv"
            uv.write_text("#!/bin/sh\nexit 0\n")
            uv.chmod(0o755)
            home = root / "home"
            home.mkdir()
            env = dict(os.environ, HOME=str(home), PATH=str(tools) + os.pathsep + os.environ["PATH"],
                       ELIZA_CLI_BIN_DIR=str(home / ".local/bin"))
            result = subprocess.run([str(repo / "install-cli"), "--no-completion"], cwd=repo,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            shell_rc = (home / ".bashrc").read_text()
            self.assertIn('export PATH="$HOME/.local/bin:$PATH"', shell_rc)
            self.assertNotIn(str(home), shell_rc)


if __name__ == "__main__":
    unittest.main()
