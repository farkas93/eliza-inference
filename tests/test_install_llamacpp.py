"""Drive the llama.cpp installer with stubbed toolchains and a scratch host."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

STUB_GIT = """#!/bin/bash
set -euo pipefail
if [[ "$1" == "-C" ]]; then shift 2; fi
case "$1" in
  clone)
    target="${@: -1}"
    mkdir -p "$target/.git" "$target/gguf-py/gguf/scripts"
    : > "$target/convert_hf_to_gguf.py"
    : > "$target/gguf-py/gguf/scripts/gguf_dump.py"
    ;;
  rev-parse)
    cat "${STUB_GIT_HEAD:-/dev/null}" 2>/dev/null || true
    ;;
  pull)
    if [[ -n "${STUB_GIT_HEAD:-}" && -n "${STUB_PULL_HEAD:-}" ]]; then
      printf '%s\\n' "$STUB_PULL_HEAD" > "$STUB_GIT_HEAD"
    fi
    ;;
esac
"""

STUB_CMAKE = """#!/bin/bash
set -euo pipefail
if [[ -n "${STUB_LOG:-}" ]]; then
  printf '%s\\n' "$*" >> "$STUB_LOG"
fi
if [[ "$1" == "--build" ]]; then
  build="$2"
  shift 2
  targets=()
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--target" ]]; then
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        targets+=("$1")
        shift
      done
    else
      shift
    fi
  done
  mkdir -p "$build/bin"
  for target in "${targets[@]}"; do
    printf '#!/bin/sh\\nprintf "stub %s\\\\n"\\n' "$target" > "$build/bin/$target"
    chmod 755 "$build/bin/$target"
  done
fi
"""

STUB_TOOL = """#!/bin/bash
printf '%s\\n' "stub {name}"
"""


class InstallLlamaCppTests(unittest.TestCase):
    def install_root(self, tmp: pathlib.Path) -> pathlib.Path:
        root = tmp / "repo"
        (root / "scripts" / "installation-suite").mkdir(parents=True)
        (root / "scripts" / "lib").mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/installation-suite/install-llamacpp",
                     root / "scripts/installation-suite/install-llamacpp")
        shutil.copy2(ROOT / "scripts/lib/llamacpp-runtimes.sh",
                     root / "scripts/lib/llamacpp-runtimes.sh")
        shutil.copy2(ROOT / "scripts/lib/slurm_access.py",
                     root / "scripts/lib/slurm_access.py")
        (root / "scripts/lib/common.sh").write_text("load_env() { :; }\n")
        return root

    def stub_tools(self, tmp: pathlib.Path, *, llama_server: bool = False) -> pathlib.Path:
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        for name, body in (("git", STUB_GIT), ("cmake", STUB_CMAKE)):
            path = bin_dir / name
            path.write_text(body)
            path.chmod(0o755)
        for name in ("curl", "cc", "c++", "gcc", "g++", "pkg-config", "ninja"):
            path = bin_dir / name
            path.write_text(STUB_TOOL.format(name=name))
            path.chmod(0o755)
        if llama_server:
            path = bin_dir / "llama-server"
            path.write_text(STUB_TOOL.format(name="llama-server"))
            path.chmod(0o755)
        return bin_dir

    def run_env(self, tmp: pathlib.Path, bin_dir: pathlib.Path) -> dict:
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        env["HOME"] = str(tmp / "home")
        env["STUB_LOG"] = str(tmp / "cmake.log")
        for key in ("LLAMA_CPP_DIR", "LLAMA_CPP_BUILD_DIR", "LLAMA_SERVER_BIN",
                    "MODELS_BUCKET", "MODELS_PREFIX", "ELIZA_SHARED_DIR"):
            env.pop(key, None)
        env["ELIZA_SLURM_USER"] = "no-such-job-account"
        return env

    def run_installer(self, root: pathlib.Path, args: list[str], env: dict) -> subprocess.CompletedProcess:
        return subprocess.run([str(root / "scripts/installation-suite/install-llamacpp"), *args],
                              env=env, capture_output=True, text=True, timeout=120)

    def complete_checkout(self, checkout: pathlib.Path, *, binaries: bool = True) -> None:
        (checkout / ".git").mkdir(parents=True)
        (checkout / "gguf-py" / "gguf" / "scripts").mkdir(parents=True)
        (checkout / "convert_hf_to_gguf.py").write_text("# converter\n")
        (checkout / "gguf-py" / "gguf" / "scripts" / "gguf_dump.py").write_text("# dump\n")
        if binaries:
            build_bin = checkout / "build" / "bin"
            build_bin.mkdir(parents=True)
            for name in ("llama-server", "llama-cli", "llama-mtmd-cli", "llama-quantize"):
                path = build_bin / name
                path.write_text("#!/bin/sh\nprintf 'stub\\n'\n")
                path.chmod(0o755)

    def test_external_llama_server_does_not_skip_the_requested_build(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp, llama_server=True))
            result = self.run_installer(root, ["--dir", str(tmp / "runtime/llama.cpp")], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("already available elsewhere", result.stdout)
            log = (tmp / "cmake.log").read_text()
            self.assertIn("--build", log)
            self.assertIn("llama-quantize", log)
            self.assertTrue((tmp / "runtime/llama.cpp/build/bin/llama-quantize").exists())

    def test_complete_build_directory_is_not_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--dir", str(checkout), "--no-update"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("already present", result.stdout)
            self.assertFalse((tmp / "cmake.log").exists())

    def test_existing_build_is_rebuilt_after_the_checkout_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["STUB_GIT_HEAD"] = str(tmp / "git-head")
            pathlib.Path(env["STUB_GIT_HEAD"]).write_text("aaaa1111\n")
            env["STUB_PULL_HEAD"] = "bbbb2222"
            result = self.run_installer(root, ["--dir", str(checkout)], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("newer revision", result.stdout)
            self.assertIn("--build", (tmp / "cmake.log").read_text())

    def test_shared_build_gives_the_job_account_a_usable_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["ELIZA_SHARED_DIR"] = str(tmp / "opt/eliza")
            env["ELIZA_SLURM_USER"] = os.environ["USER"]
            result = self.run_installer(root, ["--shared"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            checkout = tmp / "opt/eliza/llama.cpp"
            self.assertIn("shared runtime root", result.stdout)
            self.assertIn("can read and execute the export runtime", result.stdout)
            self.assertIn(f'LLAMA_CPP_DIR="{checkout}"', (root / ".env").read_text())
            self.assertIn(
                f'LLAMA_SERVER_BIN="{checkout / "build/bin/llama-server"}"',
                (root / ".env").read_text(),
            )
            shared_root = tmp / "opt/eliza"
            self.assertEqual(shared_root.stat().st_gid, os.getgid())
            self.assertTrue(shared_root.stat().st_mode & 0o2000)
            self.assertTrue(checkout.stat().st_mode & 0o2000)

    def test_shared_mode_replaces_a_stale_env_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            (root / ".env").write_text(
                'LLAMA_CPP_DIR="/home/old/src/llama.cpp"\n'
                'LLAMA_SERVER_BIN="/home/old/src/llama.cpp/build/bin/llama-server"\n'
            )
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["ELIZA_SHARED_DIR"] = str(tmp / "opt/eliza")
            env["ELIZA_SLURM_USER"] = os.environ["USER"]
            result = self.run_installer(root, ["--shared"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            env_text = (root / ".env").read_text()
            self.assertNotIn("/home/old", env_text)
            self.assertIn(
                'LLAMA_SERVER_BIN="{}"'.format(tmp / "opt/eliza/llama.cpp/build/bin/llama-server"),
                env_text,
            )

    def test_export_access_blocks_the_installer_when_export_is_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            private = tmp / "private"
            private.mkdir()
            private.chmod(0o700)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["ELIZA_SLURM_USER"] = "nobody"
            env["MODELS_BUCKET"] = "eliza-models"
            result = self.run_installer(root, ["--dir", str(private / "llama.cpp")], env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("[blocked]", result.stderr)
            self.assertIn("./scripts/setup llamacpp --shared", result.stderr)

    def test_shared_mode_names_the_fix_when_the_job_group_cannot_be_granted(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            shared_root = tmp / "opt/eliza"
            shared_root.mkdir(parents=True)
            shared_root.chmod(0o2750)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["ELIZA_SHARED_DIR"] = str(shared_root)
            env["ELIZA_SLURM_USER"] = "nobody"
            result = self.run_installer(root, ["--shared"], env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("cannot be given to group", result.stderr)
            self.assertIn("sudo chgrp -R", result.stderr)

    def test_shared_is_refused_for_a_pinned_mtp_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--shared", "--qwen4-mtp"], env)
            self.assertEqual(result.returncode, 2)
            self.assertIn("pinned MTP checkout", result.stderr)

    def test_shared_is_refused_for_a_pinned_dory_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--shared", "--dory"], env)
            self.assertEqual(result.returncode, 2)
            self.assertIn("pinned Dory checkout", result.stderr)

    def test_dory_is_mutually_exclusive_with_the_mtp_runtimes(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--qwen4-mtp", "--dory"], env)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Select only one pinned runtime", result.stderr)

    def test_shared_help_documents_the_group_accessible_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--help"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--shared", result.stdout)


if __name__ == "__main__":
    unittest.main()
