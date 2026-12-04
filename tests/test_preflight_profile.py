from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "scripts/lib/preflight_profile.py"

FAKE_NVIDIA_SMI = "#!/bin/bash\nprintf '24576, %s\\n' \"$FAKE_USED_MIB\"\n"


class PreflightProfileTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.nvidia_smi = self.bin / "nvidia-smi"
        self.nvidia_smi.write_text(FAKE_NVIDIA_SMI)
        self.nvidia_smi.chmod(0o755)
        self.model_dir = self.root / "models"
        self.model_dir.mkdir()
        self.model = self.model_dir / "Qwen3.8-27B-UD-IQ4_XS.gguf"
        with self.model.open("wb") as handle:
            handle.seek(20 * 1024 * 1024 - 1)
            handle.write(b"\0")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_preflight(self, **overrides: str) -> subprocess.CompletedProcess:
        env = dict(
            os.environ,
            BACKEND="llamacpp",
            MODEL_DIR=str(self.model_dir),
            MODEL_FILE=self.model.name,
            PATH=f"{self.bin}:{os.environ['PATH']}",
            FAKE_USED_MIB="0",
        )
        env.update(overrides)
        return subprocess.run([sys.executable, str(PREFLIGHT)], env=env, capture_output=True, text=True)

    def test_ample_vram_passes(self) -> None:
        result = self.run_preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[preflight] ok", result.stdout)

    def test_weights_that_do_not_fit_stop_the_launch(self) -> None:
        result = self.run_preflight(FAKE_USED_MIB="24000")
        self.assertEqual(result.returncode, 78)
        self.assertIn("only 576 MiB", result.stdout)

    def test_profile_for_other_hardware_class_is_rejected(self) -> None:
        result = self.run_preflight(HARDWARE="desktop-24gb", ELIZA_HOST_CLASS="spark-128gb")
        self.assertEqual(result.returncode, 78)
        self.assertIn("desktop-24gb", result.stdout)

    def test_matching_host_class_is_accepted(self) -> None:
        result = self.run_preflight(HARDWARE="desktop-24gb", ELIZA_HOST_CLASS="desktop-24gb")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_model_artifact_is_a_configuration_error(self) -> None:
        result = self.run_preflight(MODEL_FILE="absent.gguf")
        self.assertEqual(result.returncode, 78)
        self.assertIn("Missing or empty model artifact", result.stdout)

    def test_other_backends_are_skipped(self) -> None:
        result = self.run_preflight(BACKEND="sglang", MODEL_FILE="absent.gguf")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_nvidia_smi_only_skips_the_vram_check(self) -> None:
        result = self.run_preflight(PATH="/usr/bin:/bin")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("skipping VRAM check", result.stdout)

    def test_vram_resident_override_relaxes_the_fit_check(self) -> None:
        # Grow the artifact to 30 MiB: free VRAM (1030 MiB) cannot hold
        # weights plus the 1024 MiB margin, but can hold the small
        # VRAM-resident override (5 + 1024 <= 1030).
        with self.model.open("r+b") as handle:
            handle.seek(20 * 1024 * 1024 - 1)
            handle.write(bytes(10 * 1024 * 1024))
        result = self.run_preflight(FAKE_USED_MIB="23546")
        self.assertEqual(result.returncode, 78)
        result = self.run_preflight(FAKE_USED_MIB="23546", PREFLIGHT_WEIGHTS_MIB="5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VRAM-resident", result.stdout)


if __name__ == "__main__":
    unittest.main()
