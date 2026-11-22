from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

ECHO_SERVER = (
    "#!/bin/bash\n"
    'if [[ "$1" == "--help" || "$1" == "--version" ]]; then exit 0; fi\n'
    'printf "%s\\n" "$@"\n'
)


class LlamaCppLaunchFlagTest(unittest.TestCase):
    def setUp(self) -> None:
        self._stack = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._stack.name)
        self.server = self.root / "llama-server"
        self.server.write_text(ECHO_SERVER)
        self.server.chmod(0o755)
        self.model_dir = self.root / "models"
        self.model_dir.mkdir()
        (self.model_dir / "main.gguf").write_bytes(b"weights")

    def tearDown(self) -> None:
        self._stack.cleanup()

    def launch(self, launcher: str, **overrides: str) -> list[str]:
        env = dict(os.environ, LLAMA_SERVER_BIN=str(self.server),
                   MODEL_DIR=str(self.model_dir), MODEL_FILE="main.gguf")
        env.update(overrides)
        result = subprocess.run([str(ROOT / launcher)], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()[1:]

    def test_unset_gpu_layers_keeps_the_offload_all_default(self) -> None:
        args = self.launch("services/eliza-medium/start-llamacpp.sh")
        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "999")

    def test_auto_gpu_layers_defers_to_runtime_fit(self) -> None:
        args = self.launch("services/eliza-medium/start-llamacpp.sh", N_GPU_LAYERS="auto")
        self.assertNotIn("--n-gpu-layers", args)

    def test_context_size_is_always_explicit(self) -> None:
        args = self.launch("services/eliza-medium/start-llamacpp.sh")
        self.assertEqual(args[args.index("--ctx-size") + 1], "32768")
        args = self.launch("services/eliza-medium/start-llamacpp.sh", CTX_SIZE="196608")
        self.assertEqual(args[args.index("--ctx-size") + 1], "196608")

    def test_memory_and_slot_knobs_reach_the_server(self) -> None:
        args = self.launch(
            "services/eliza-medium/start-llamacpp.sh",
            N_GPU_LAYERS="auto",
            KV_UNIFIED="on",
            KV_UNIFIED_PER_SLOT="98304",
            FIT_TARGET="512",
            FIT_CTX="8192",
            THREADS="12",
            METRICS="on",
            LLAMA_EXTRA_ARGS="--top-k 40",
        )
        self.assertIn("--kv-unified", args)
        self.assertNotIn("--no-kv-unified", args)
        self.assertEqual(args[args.index("--kv-unified-per-slot") + 1], "98304")
        self.assertEqual(args[args.index("--fit-target") + 1], "512")
        self.assertEqual(args[args.index("--fit-ctx") + 1], "8192")
        self.assertEqual(args[args.index("--threads") + 1], "12")
        self.assertIn("--metrics", args)
        self.assertEqual(args[args.index("--top-k") + 1], "40")

    def test_kv_unified_can_be_switched_off(self) -> None:
        args = self.launch("services/eliza-medium/start-llamacpp.sh", KV_UNIFIED="off")
        self.assertIn("--no-kv-unified", args)
        self.assertNotIn("--kv-unified", args)

    def test_small_launcher_supports_the_same_knobs(self) -> None:
        args = self.launch(
            "services/eliza-small/start-llamacpp.sh",
            N_GPU_LAYERS="auto",
            PARALLEL="2",
            CACHE_TYPE_K="q8_0",
            CACHE_TYPE_V="q8_0",
            FIT_TARGET="512",
        )
        self.assertNotIn("--n-gpu-layers", args)
        self.assertEqual(args[args.index("--parallel") + 1], "2")
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(args[args.index("--fit-target") + 1], "512")

    def test_small_launcher_keeps_offload_all_default(self) -> None:
        args = self.launch("services/eliza-small/start-llamacpp.sh")
        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "999")


if __name__ == "__main__":
    unittest.main()
