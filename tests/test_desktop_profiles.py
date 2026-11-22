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


if __name__ == "__main__":
    unittest.main()
