from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

STUB_COMMON = """load_env() { :; }
require_command() {
  command -v "$1" >/dev/null 2>&1 || { echo "Missing command: $1" >&2; return 1; }
}
"""

STUB_CURL = """#!/bin/bash
out=""
url=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    -o) out="${args[$((i + 1))]}" ;;
    http*) url="${args[$i]}" ;;
  esac
done
if [[ "$url" == *api.github.com* ]]; then
  if [[ "${STUB_BASALT_API_FAIL:-false}" == "true" ]]; then
    exit 22
  fi
  printf '{"tag_name": "%s"}\\n' "${STUB_BASALT_TAG:-v0.10.0}"
  exit 0
fi
if [[ -z "$out" ]]; then
  exit 0
fi
tar -czf "$out" -C "$STUB_BASALT_FIXTURE" "$STUB_BASALT_TOPDIR"
"""

STUB_UV = """#!/bin/sh
exit 0
"""


class InstallBasaltTests(unittest.TestCase):
    def install_root(self, tmp: pathlib.Path) -> pathlib.Path:
        root = tmp / "repo"
        (root / "scripts" / "installation-suite").mkdir(parents=True)
        (root / "scripts" / "lib").mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/installation-suite/install-basalt",
                     root / "scripts/installation-suite/install-basalt")
        (root / "scripts/lib/common.sh").write_text(STUB_COMMON)
        return root

    def stub_tools(self, tmp: pathlib.Path) -> pathlib.Path:
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        for name, body in (("curl", STUB_CURL), ("uv", STUB_UV)):
            path = bin_dir / name
            path.write_text(body)
            path.chmod(0o755)
        return bin_dir

    def fixture_dir(self, tmp: pathlib.Path) -> pathlib.Path:
        top = "basalt-v0.10.0-linux-x64"
        fixture = tmp / "fixture"
        model = fixture / top
        (model / "bin").mkdir(parents=True)
        engine = model / "bin" / "basalt"
        engine.write_text("#!/bin/sh\nexit 0\n")
        engine.chmod(0o755)
        (model / "pyproject.toml").write_text("[project]\nname = \"basalt\"\n")
        return fixture

    def run_env(self, tmp: pathlib.Path, bin_dir: pathlib.Path, **extra: str) -> dict:
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        env["HOME"] = str(tmp / "home")
        env["STUB_BASALT_FIXTURE"] = str(self.fixture_dir(tmp))
        env["STUB_BASALT_TOPDIR"] = "basalt-v0.10.0-linux-x64"
        env["STUB_BASALT_TAG"] = "v0.10.0"
        env["STUB_BASALT_API_FAIL"] = "false"
        env.pop("BASALT_DIR", None)
        env.pop("BASALT_VERSION", None)
        env.update(extra)
        return env

    def run_installer(self, root: pathlib.Path, args: list[str],
                      env: dict) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(root / "scripts/installation-suite/install-basalt"), *args],
            env=env, capture_output=True, text=True, timeout=120)

    def existing_install(self, home: pathlib.Path, version: str, *,
                         engine: bool = True) -> pathlib.Path:
        install = home / "src" / "basalt"
        install.mkdir(parents=True)
        if engine:
            (install / "bin").mkdir()
            engine_path = install / "bin" / "basalt"
            engine_path.write_text("#!/bin/sh\nexit 0\n")
            engine_path.chmod(0o755)
        if version:
            (install / ".eliza-release-version").write_text(f"{version}\n")
        return install

    def test_fresh_install_unpacks_the_release(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            install = tmp / "home" / "src" / "basalt"
            self.assertTrue((install / "bin" / "basalt").is_file())
            self.assertEqual((install / ".eliza-release-version").read_text().strip(),
                             "v0.10.0")
            self.assertIn("[ok] unpacked basalt v0.10.0", result.stdout)

    def test_matching_version_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            self.existing_install(tmp / "home", "v0.10.0")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("[skip] basalt v0.10.0 already installed", result.stdout)

    def test_upgrade_over_an_existing_install_needs_no_force(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            install = self.existing_install(tmp / "home", "v0.9.0")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("[upgrade] basalt v0.9.0 -> v0.10.0", result.stdout)
            self.assertEqual((install / ".eliza-release-version").read_text().strip(),
                             "v0.10.0")
            self.assertTrue((install / "bin" / "basalt").is_file())

    def test_missing_marker_over_an_existing_engine_upgrades_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            install = self.existing_install(tmp / "home", "")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((install / ".eliza-release-version").read_text().strip(),
                             "v0.10.0")

    def test_unknown_nonempty_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            install = tmp / "home" / "src" / "basalt"
            install.mkdir(parents=True)
            (install / "important-data.txt").write_text("keep me\n")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not empty", result.stderr)
            self.assertTrue((install / "important-data.txt").is_file())

    def test_unreachable_release_api_keeps_an_installed_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp), STUB_BASALT_API_FAIL="true")
            install = self.existing_install(tmp / "home", "v0.9.0")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("keeping the installed engine", result.stderr)
            self.assertEqual((install / ".eliza-release-version").read_text().strip(),
                             "v0.9.0")

    def test_unreachable_release_api_still_fails_without_an_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp), STUB_BASALT_API_FAIL="true")
            result = self.run_installer(root, [], env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Could not resolve the latest release tag", result.stderr)


if __name__ == "__main__":
    unittest.main()