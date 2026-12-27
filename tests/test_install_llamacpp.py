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
if [[ "$1" == "-C" ]]; then
  [[ -d "$2/.git" ]] || exit 128
  shift 2
fi
if [[ -n "${STUB_GIT_LOG:-}" ]]; then
  printf '%s\\n' "$*" >> "$STUB_GIT_LOG"
fi
case "$1" in
  clone)
    target="${@: -1}"
    mkdir -p "$target/.git" "$target/gguf-py/gguf/scripts"
    : > "$target/convert_hf_to_gguf.py"
    : > "$target/gguf-py/gguf/scripts/gguf_dump.py"
    ;;
  rev-parse)
    if [[ -n "${STUB_GIT_HEAD:-}" ]]; then
      cat "$STUB_GIT_HEAD"
    else
      printf '%040d\\n' 1
    fi
    ;;
  pull)
    if [[ -n "${STUB_GIT_HEAD:-}" && -n "${STUB_PULL_HEAD:-}" ]]; then
      printf '%s\\n' "$STUB_PULL_HEAD" > "$STUB_GIT_HEAD"
    fi
    ;;
  status)
    if [[ -n "${STUB_GIT_DIRTY:-}" ]]; then
      printf '%s\\n' ' M local-change'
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
  revision="$(cat "$STUB_GIT_HEAD" 2>/dev/null || printf '%040d' 1)"
  revision="${STUB_SERVER_REVISION:-$revision}"
  for target in "${targets[@]}"; do
    if [[ "$target" == "llama-server" ]]; then
      printf '#!/bin/sh\\nprintf "version: 1 (%s)\\\\n"\\n' "${revision:0:7}" > "$build/bin/$target"
    else
      printf '#!/bin/sh\\nprintf "stub %s\\\\n"\\n' "$target" > "$build/bin/$target"
    fi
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
        shutil.copy2(ROOT / "scripts/lib/slurm_admin.py",
                     root / "scripts/lib/slurm_admin.py")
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
        env["STUB_GIT_LOG"] = str(tmp / "git.log")
        env["STUB_GIT_HEAD"] = str(tmp / "git-head")
        pathlib.Path(env["STUB_GIT_HEAD"]).write_text("0" * 39 + "1\n")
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
                version = "version: 1 (0000000)" if name == "llama-server" else "stub"
                path.write_text(f"#!/bin/sh\nprintf '{version}\\n'\n")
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

    def test_explicit_checkout_replaces_inherited_default_build_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["LLAMA_CPP_DIR"] = str(tmp / "old/llama.cpp")
            env["LLAMA_CPP_BUILD_DIR"] = str(tmp / "old/llama.cpp/build")
            checkout = tmp / "shared/llama.cpp"
            result = self.run_installer(root, ["--dir", str(checkout)], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((checkout / "build/bin/llama-quantize").is_file())
            self.assertFalse((tmp / "old/llama.cpp/build").exists())

    def test_explicit_custom_build_directory_remains_honored(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["LLAMA_CPP_DIR"] = str(tmp / "old/llama.cpp")
            env["LLAMA_CPP_BUILD_DIR"] = str(tmp / "custom-build")
            result = self.run_installer(root, ["--dir", str(tmp / "new/llama.cpp")], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((tmp / "custom-build/bin/llama-quantize").is_file())

    def test_shared_checkout_replaces_inherited_default_build_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env.update(LLAMA_CPP_DIR=str(tmp / "old/llama.cpp"),
                       LLAMA_CPP_BUILD_DIR=str(tmp / "old/llama.cpp/build"),
                       ELIZA_SHARED_DIR=str(tmp / "shared"), ELIZA_SLURM_USER=os.environ["USER"])
            result = self.run_installer(root, ["--shared", "--no-update"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((tmp / "shared/llama.cpp/build/bin/llama-quantize").is_file())
            self.assertFalse((tmp / "old/llama.cpp/build").exists())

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
            self.assertNotIn("pull --ff-only", (tmp / "git.log").read_text())

    def test_existing_unchanged_build_checks_for_updates_without_rebuilding(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--dir", str(checkout)], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("pull --ff-only", (tmp / "git.log").read_text())
            self.assertFalse((tmp / "cmake.log").exists())

    def test_unchanged_checkout_with_stale_server_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            pathlib.Path(env["STUB_GIT_HEAD"]).write_text("c0bdc415ba4e845d6d26dc952148a2be50bd4201\n")
            result = self.run_installer(root, ["--dir", str(checkout), "--no-update"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("does not report source revision", result.stdout)
            self.assertIn("--build", (tmp / "cmake.log").read_text())
            self.assertIn("c0bdc41", subprocess.check_output(
                [str(checkout / "build/bin/llama-server"), "--version"], text=True))

    def test_build_that_still_reports_the_wrong_revision_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            pathlib.Path(env["STUB_GIT_HEAD"]).write_text("c0bdc415ba4e845d6d26dc952148a2be50bd4201\n")
            env["STUB_SERVER_REVISION"] = "old0000"
            result = self.run_installer(root, ["--dir", str(checkout), "--no-update"], env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Built llama-server does not report source revision", result.stderr)

    def test_clean_rebuild_removes_the_existing_build_even_with_no_update(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            old_cache = checkout / "build/old-cache"
            old_cache.write_text("old")
            env = self.run_env(tmp, self.stub_tools(tmp))
            result = self.run_installer(root, ["--dir", str(checkout), "--no-update", "--clean"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(old_cache.exists())
            self.assertIn("--build", (tmp / "cmake.log").read_text())
            self.assertNotIn("pull --ff-only", (tmp / "git.log").read_text())

    def test_existing_build_does_not_hide_dirty_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "runtime/llama.cpp"
            self.complete_checkout(checkout)
            env = self.run_env(tmp, self.stub_tools(tmp))
            env["STUB_GIT_DIRTY"] = "1"
            result = self.run_installer(root, ["--dir", str(checkout)], env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("local changes", result.stderr)
            self.assertNotIn("pull --ff-only", (tmp / "git.log").read_text())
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
            self.assertIn("pull --ff-only", (tmp / "git.log").read_text())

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

    def test_existing_shared_build_repoints_serving_after_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "opt/eliza/llama.cpp"
            self.complete_checkout(checkout)
            (root / ".env").write_text('LLAMA_SERVER_BIN="/old/server"\n')
            env = self.run_env(tmp, self.stub_tools(tmp))
            env.update(ELIZA_SHARED_DIR=str(checkout.parent), ELIZA_SLURM_USER=os.environ["USER"])
            result = self.run_installer(root, ["--shared", "--no-update"], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'LLAMA_SERVER_BIN="{checkout / "build/bin/llama-server"}"',
                          (root / ".env").read_text())
            self.assertFalse((tmp / "cmake.log").exists())

    def test_failed_shared_verification_preserves_existing_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            checkout = tmp / "opt/eliza/llama.cpp"
            self.complete_checkout(checkout)
            original = 'LLAMA_SERVER_BIN="/old/server"\n'
            (root / ".env").write_text(original)
            (root / "scripts/lib/slurm_access.py").write_text("raise SystemExit('blocked')\n")
            env = self.run_env(tmp, self.stub_tools(tmp))
            env.update(ELIZA_SHARED_DIR=str(checkout.parent), ELIZA_SLURM_USER=os.environ["USER"])
            result = self.run_installer(root, ["--shared", "--no-update"], env)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((root / ".env").read_text(), original)

    def test_shared_setup_repairs_dubious_ownership_once_and_verifies_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = pathlib.Path(directory)
            root = self.install_root(tmp)
            bin_dir = self.stub_tools(tmp)
            (root / "scripts/lib/slurm_access.py").write_text("print('[ok] access')\n")
            chgrp = bin_dir / "chgrp"
            chgrp.write_text("#!/bin/sh\nexit 0\n")
            chgrp.chmod(0o755)
            sudo = bin_dir / "sudo"
            sudo.write_text('''#!/bin/bash
set -eu
printf '%s\\n' "$*" >> "$SUDO_LOG"
if [[ "$1" == "-u" ]]; then
  if [[ ! -f "$TRUSTED" ]]; then
    printf '%s\\n' 'fatal: detected dubious ownership' >&2
    exit 128
  fi
  printf '%040d\\n' 1
else
  [[ "$1 $2 $3 $4" == "git config --system --add" ]]
  touch "$TRUSTED"
fi
''')
            sudo.chmod(0o755)
            env = self.run_env(tmp, bin_dir)
            env.update(ELIZA_SHARED_DIR=str(tmp / "opt/eliza"), ELIZA_SLURM_USER="nobody",
                       SUDO_LOG=str(tmp / "sudo.log"), TRUSTED=str(tmp / "trusted"))
            first = self.run_installer(root, ["--shared"], env)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("can read llama.cpp Git revision", first.stdout)
            second = self.run_installer(root, ["--shared"], env)
            self.assertEqual(second.returncode, 0, second.stderr)
            log = (tmp / "sudo.log").read_text()
            self.assertEqual(log.count("git config --system --add safe.directory"), 1)
            self.assertIn(str(tmp / "opt/eliza/llama.cpp"), log)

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
