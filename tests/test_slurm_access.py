from __future__ import annotations

import json
import os
import pathlib
import pwd
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import slurm_access  # noqa: E402

OUTSIDER = "nobody"


def _export_fixture(base: pathlib.Path) -> pathlib.Path:
    llama = base / "llama.cpp"
    (llama / "build" / "bin").mkdir(parents=True)
    (llama / "gguf-py" / "gguf" / "scripts").mkdir(parents=True)
    (llama / "convert_hf_to_gguf.py").write_text("# converter\n")
    (llama / "gguf-py" / "gguf" / "scripts" / "gguf_dump.py").write_text("# dump\n")
    quantizer = llama / "build" / "bin" / "llama-quantize"
    quantizer.write_text("#!/bin/sh\n")
    quantizer.chmod(0o755)
    return llama


class PrecedenceTests(unittest.TestCase):
    """Owner/group/other decisions, evaluated without touching the path chain."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.target = self.base / "llama-quantize"
        self.target.write_text("#!/bin/sh\n")
        self.gid = os.stat(self.base).st_gid

    def evaluate(self, mode: int, uid: int, groups: set[int]) -> str | None:
        self.target.chmod(mode)
        return slurm_access._evaluate(self.target, "rx", uid, groups, "job-user")

    def test_owner_bits_win(self):
        self.assertIsNone(self.evaluate(0o700, os.getuid(), set()))

    def test_group_bits_grant_a_group_member(self):
        self.assertIsNone(self.evaluate(0o750, 424242, {self.gid}))

    def test_group_bits_denied_without_membership(self):
        blocker = self.evaluate(0o750, 424242, set())
        self.assertIsNotNone(blocker)
        self.assertIn("lacks 'rx'", blocker)

    def test_other_bits_are_the_last_resort(self):
        self.assertIsNone(self.evaluate(0o705, 424242, set()))
        self.assertIsNotNone(self.evaluate(0o704, 424242, set()))

    def test_worker_git_error_is_not_silenced(self):
        with patch.object(slurm_access.pwd, "getpwnam", return_value=SimpleNamespace(pw_uid=424242)), \
             patch.object(slurm_access.subprocess, "run", return_value=SimpleNamespace(
                 returncode=128, stdout="", stderr="fatal: detected dubious ownership")) as run:
            revision, error = slurm_access.worker_git_revision(self.base, "eliza-slurm")
        self.assertIsNone(revision)
        self.assertIn("dubious ownership", error)
        self.assertIn("git-revision", run.call_args.args[0])


class ExportRuntimeAccessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.tmp.name)
        self.base.chmod(0o700)
        self.addCleanup(self.tmp.cleanup)
        self.llama = _export_fixture(self.base)
        self.owner = os.environ["USER"]

    def test_owner_account_with_a_usable_runtime_is_ready(self):
        report = slurm_access.export_runtime_access(self.llama, self.owner)
        self.assertTrue(report["ok"], report["blockers"])
        self.assertEqual(report["user"], self.owner)

    def test_missing_execute_bit_on_the_quantizer_blocks_export(self):
        (self.llama / "build" / "bin" / "llama-quantize").chmod(0o640)
        report = slurm_access.export_runtime_access(self.llama, self.owner)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["blockers"]), 1)
        self.assertIn("llama-quantize", report["blockers"][0])

    def test_actual_worker_probe_checks_readability_and_executability(self):
        self.assertIsNone(slurm_access.worker_export_access(self.llama, self.owner))
        (self.llama / "build/bin/llama-quantize").chmod(0o644)
        error = slurm_access.worker_export_access(self.llama, self.owner)
        self.assertIn("EXPORT_ACCESS:", error)
        self.assertIn("llama-quantize", error)

    def test_missing_converter_blocks_export(self):
        (self.llama / "convert_hf_to_gguf.py").unlink()
        report = slurm_access.export_runtime_access(self.llama, self.owner)
        self.assertFalse(report["ok"])
        self.assertIn("convert_hf_to_gguf.py: does not exist", " ".join(report["blockers"]))

    @unittest.skipUnless(any(a.pw_name == OUTSIDER for a in pwd.getpwall()), f"{OUTSIDER} is unavailable")
    def test_walk_stops_at_the_outermost_unusable_directory(self):
        report = slurm_access.export_runtime_access(self.llama, OUTSIDER)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["blockers"]), 1)
        blocked = report["blockers"][0].split(":")[0]
        self.assertTrue(str(self.llama).startswith(blocked), report["blockers"])

    @unittest.skipUnless(any(a.pw_name == OUTSIDER for a in pwd.getpwall()), f"{OUTSIDER} is unavailable")
    def test_command_reports_blocked_access_as_exit_code(self):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "lib" / "slurm_access.py"),
             "--llama-dir", str(self.llama), "--user", OUTSIDER, "--json"],
            capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1)
        payload = json.loads(completed.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["user"], OUTSIDER)

    def test_unknown_account_is_reported_once(self):
        report = slurm_access.export_runtime_access(self.llama, "no-such-account-here")
        self.assertEqual(report["blockers"], ["no-such-account-here: account does not exist on this host"])
        self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
