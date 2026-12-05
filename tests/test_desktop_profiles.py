from __future__ import annotations

import pathlib
import re
import tomllib
import unittest

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT_DIR / "configs" / "profiles"
DESKTOP_STACK = ROOT_DIR / "configs" / "eliza-stack.desktop.toml"
DESKTOP_CLASS = "desktop-24gb"
LADDER_GLOB = "medium/qwen3.8-27b-ud-iq4-xs-24gb-*.env"
ASSIGNMENT = re.compile(r"^([A-Z0-9_]+)=\"?([^\"']*)\"?$")
ALIAS_PATTERN = re.compile(r'^\s*([^#].*?)\)\s+profile="([^"]+)"\s*;;\s*$')


def parse_env(path: pathlib.Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ASSIGNMENT.match(line.strip())
        if match:
            values[match.group(1)] = match.group(2)
    return values


class DesktopProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles = sorted(PROFILE_DIR.glob(LADDER_GLOB))
        with DESKTOP_STACK.open("rb") as handle:
            cls.stack = tomllib.load(handle)

    def test_ladder_exists(self) -> None:
        self.assertEqual(len(self.profiles), 6)

    def test_ladder_profiles_fit_the_24gb_class(self) -> None:
        for path in self.profiles:
            with self.subTest(profile=path.name):
                values = parse_env(path)
                self.assertEqual(values["BACKEND"], "llamacpp")
                self.assertEqual(values["HARDWARE"], DESKTOP_CLASS)
                self.assertEqual(values["MODEL_FILE"], "Qwen3.8-27B-UD-IQ4_XS.gguf")
                self.assertEqual(values["FLASH_ATTN"], "on")
                self.assertEqual(values["N_GPU_LAYERS"], "auto")
                self.assertIn(values["CACHE_TYPE_K"], {"f16", "q8_0"})
                self.assertIn(values["CACHE_TYPE_V"], {"f16", "q8_0", "q4_0"})
                self.assertLessEqual(int(values["UBATCH_SIZE"]), int(values["BATCH_SIZE"]))
                self.assertIn("FIT_TARGET", values)

    def test_slot_context_is_even_and_usable(self) -> None:
        for path in self.profiles:
            with self.subTest(profile=path.name):
                values = parse_env(path)
                ctx = int(values["CTX_SIZE"])
                slots = int(values["PARALLEL"])
                self.assertGreaterEqual(slots, 1)
                self.assertEqual(ctx % slots, 0)
                self.assertGreaterEqual(ctx // slots, 16384)

    def test_model_alias_is_unique_per_profile(self) -> None:
        names = [parse_env(path)["MODEL_NAME"] for path in self.profiles]
        self.assertEqual(len(names), len(set(names)))

    def test_desktop_stack_enables_only_eliza_medium(self) -> None:
        services = [service for service in self.stack["services"] if service.get("enabled", True)]
        self.assertEqual([service["name"] for service in services], ["eliza-medium"])
        self.assertEqual(services[0]["profile"], "medium/qwen3.8-27b-ud-iq4-xs-24gb-192k")
        self.assertIn(":8001/", services[0]["health_url"])

    def test_desktop_stack_model_entries_resolve(self) -> None:
        public_names = []
        for name, model in self.stack["models"].items():
            with self.subTest(model=name):
                self.assertEqual(model["service"], "eliza-medium")
                self.assertTrue((PROFILE_DIR / f"{model['profile']}.env").is_file())
                public_names.append(model["public_name"])
        self.assertEqual(len(public_names), len(set(public_names)))

    def test_desktop_aliases_resolve_to_ladder_profiles(self) -> None:
        resolved: dict[str, str] = {}
        for line in (PROFILE_DIR / "aliases.sh").read_text(encoding="utf-8").splitlines():
            match = ALIAS_PATTERN.match(line)
            if match is None:
                continue
            for alias in match.group(1).split("|"):
                resolved[alias.strip()] = match.group(2)
        desktop_aliases = {alias: target for alias, target in resolved.items() if "desktop" in alias}
        self.assertGreaterEqual(len(desktop_aliases), 6)
        for alias, target in desktop_aliases.items():
            with self.subTest(alias=alias):
                self.assertTrue((PROFILE_DIR / f"{target}.env").is_file())
                self.assertEqual(parse_env(PROFILE_DIR / f"{target}.env")["HARDWARE"], DESKTOP_CLASS)


class Qwen4DesktopProfileTest(unittest.TestCase):
    QWEN4_GLOB = "medium/qwen4-35b-a3b-ud-iq4-xs-24gb-*.env"

    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles = sorted(PROFILE_DIR.glob(cls.QWEN4_GLOB))

    def test_qwen4_ladder_exists(self) -> None:
        self.assertEqual(
            {path.name for path in self.profiles},
            {f"qwen4-35b-a3b-ud-iq4-xs-24gb-{context}.env" for context in ("96k", "128k", "192k", "256k")},
        )

    def test_qwen4_profiles_fit_the_24gb_class(self) -> None:
        for path in self.profiles:
            with self.subTest(profile=path.name):
                values = parse_env(path)
                self.assertEqual(values["BACKEND"], "llamacpp")
                self.assertEqual(values["HARDWARE"], DESKTOP_CLASS)
                self.assertEqual(values["MODEL_FILE"], "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
                self.assertEqual(values["HF_INCLUDE_MODEL"], "UD-IQ4_XS/*")
                self.assertEqual(values["MMPROJ_FILE"], "mmproj-BF16.gguf")
                self.assertEqual(values["N_GPU_LAYERS"], "auto")
                self.assertEqual(values["CACHE_TYPE_K"], "q8_0")
                self.assertIn(values["CACHE_TYPE_V"], {"q8_0", "q4_0"})
                self.assertEqual(values["OVERRIDE_TENSOR"], "per_layer_token_embd=CPU")
                self.assertEqual(values["LOAD_MODE"], "mmap")
                self.assertEqual(values["LAZY_MODE"], "on")
                self.assertEqual(values["SPEC_TYPE"], "draft-mtp")
                self.assertEqual(values["EMBEDDED_MTP"], "true")
                self.assertEqual(values["SPEC_DRAFT_N_MAX"], "2")
                self.assertLessEqual(int(values["UBATCH_SIZE"]), int(values["BATCH_SIZE"]))
                # --fit-target aborts when --override-tensor is set, so these
                # profiles reserve VRAM headroom explicitly via --n-cpu-moe.
                self.assertNotIn("FIT_TARGET", values)
                self.assertGreaterEqual(int(values["N_CPU_MOE"]), 1)

    def test_qwen4_contexts_match_their_names(self) -> None:
        expected = {"96k": (98304, "q8_0"), "128k": (131072, "q8_0"),
                    "192k": (196608, "q4_0"), "256k": (262144, "q4_0")}
        for path in self.profiles:
            with self.subTest(profile=path.name):
                values = parse_env(path)
                context, cache_v = expected[path.stem.rsplit("-", 1)[-1]]
                self.assertEqual(int(values["CTX_SIZE"]), context)
                self.assertEqual(values["CACHE_TYPE_V"], cache_v)

    def test_qwen4_preflight_uses_vram_resident_weights(self) -> None:
        # VRAM-resident artifacts: main shard + vision projector. The 11 GiB
        # engram shard stays on the SSD and must not count against VRAM.
        main_shard = 20_516_282_464
        projector = 902_822_144
        expected = (main_shard + projector + 1024 * 1024 - 1) // (1024 * 1024)
        self.assertEqual(expected, 20_427)
        for path in self.profiles:
            with self.subTest(profile=path.name):
                values = parse_env(path)
                self.assertEqual(int(values["PREFLIGHT_WEIGHTS_MIB"]), expected)

    def test_qwen4_model_aliases_are_unique_and_desktop_scoped(self) -> None:
        names = [parse_env(path)["MODEL_NAME"] for path in self.profiles]
        self.assertEqual(set(names), {f"qwen4-35b-a3b-ud-iq4-xs-{context}" for context in ("96k", "128k", "192k", "256k")})


if __name__ == "__main__":
    unittest.main()
