from __future__ import annotations

import json
import pathlib
import socketserver
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "eliza-cli"))

from core.discovery import DiscoveryEngine
from core.models import Profile, Service, Stack
from core.opencode_export import (
    build_opencode_config,
    probe_live_context,
    render_opencode_config,
    resolve_context,
    resolve_model_id,
)


def _start_server(routes: dict) -> tuple[int, ThreadingHTTPServer, threading.Thread]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server.server_address[1], server, thread


def make_profile(**overrides) -> Profile:
    defaults = dict(
        path="/tmp/profile.env",
        name="medium/test-profile",
        service_name="eliza-medium",
        backend="llamacpp",
        model_repo="",
        model_dir="/models",
        model_file="test.gguf",
        model_name="test-model",
        host="0.0.0.0",
        port=8001,
        ctx_size=262144,
        batch_size=1024,
        ubatch_size=1024,
        n_gpu_layers="999",
        jinja=True,
    )
    defaults.update(overrides)
    return Profile(**defaults)


def make_service(**overrides) -> Service:
    defaults = dict(
        name="eliza-medium",
        enabled=True,
        profile_id="medium/test-profile",
        health_url="http://127.0.0.1:8001/v1/models",
        base_url="http://127.0.0.1:8001/v1",
        public_name="eliza-medium",
    )
    defaults.update(overrides)
    return Service(**defaults)


class LiveContextProbeTest(unittest.TestCase):
    def test_llamacpp_prefers_the_smallest_slot_context(self) -> None:
        port, server, _ = _start_server(
            {
                "/slots": [{"id": 0, "n_ctx": 65536}, {"id": 1, "n_ctx": 32768}],
                "/props": {"default_generation_settings": {"n_ctx": 65536}},
            }
        )
        try:
            context, source = probe_live_context(f"http://127.0.0.1:{port}/v1", "llamacpp")
        finally:
            server.shutdown()
        self.assertEqual(context, 32768)
        self.assertEqual(source, "live:llamacpp")

    def test_llamacpp_falls_back_to_props_when_slots_are_missing(self) -> None:
        port, server, _ = _start_server(
            {"/props": {"default_generation_settings": {"n_ctx": 131072}}}
        )
        try:
            context, source = probe_live_context(f"http://127.0.0.1:{port}/v1", "llamacpp")
        finally:
            server.shutdown()
        self.assertEqual(context, 131072)
        self.assertEqual(source, "live:llamacpp")

    def test_vllm_reads_max_model_len_from_server_info(self) -> None:
        port, server, _ = _start_server(
            {"/get_server_info": {"max_model_len": 2048, "context_length": 999999}}
        )
        try:
            context, source = probe_live_context(f"http://127.0.0.1:{port}/v1", "vllm")
        finally:
            server.shutdown()
        self.assertEqual(context, 2048)
        self.assertEqual(source, "live:vllm")

    def test_sglang_reads_context_length_from_server_info(self) -> None:
        port, server, _ = _start_server(
            {"/get_server_info": {"context_length": 131072, "max_model_len": 2048}}
        )
        try:
            context, source = probe_live_context(f"http://127.0.0.1:{port}/v1", "sglang")
        finally:
            server.shutdown()
        self.assertEqual(context, 131072)
        self.assertEqual(source, "live:sglang")

    def test_unsupported_backend_and_dead_service_yield_no_context(self) -> None:
        self.assertEqual(probe_live_context("http://127.0.0.1:9/v1", "ds4"), (None, "live"))
        self.assertEqual(probe_live_context("http://127.0.0.1:9/v1", "llamacpp"), (None, "live"))
        self.assertEqual(probe_live_context("", "llamacpp"), (None, "live"))


class ContextResolutionTest(unittest.TestCase):
    def test_stopped_service_uses_profile_ctx_size(self) -> None:
        service = make_service(health="-")
        context, source = resolve_context(service, make_profile(ctx_size=131072))
        self.assertEqual((context, source), (131072, "profile:CTX_SIZE"))

    def test_max_model_len_takes_precedence_over_ctx_size(self) -> None:
        service = make_service(health="-")
        profile = make_profile(backend="sglang", ctx_size=0, max_model_len=262144)
        context, source = resolve_context(service, profile)
        self.assertEqual((context, source), (262144, "profile:MAX_MODEL_LEN"))

    def test_running_service_prefers_live_value(self) -> None:
        port, server, _ = _start_server(
            {"/slots": [{"id": 0, "n_ctx": 4096}], "/props": {"default_generation_settings": {"n_ctx": 4096}}}
        )
        try:
            service = make_service(health="ok", base_url=f"http://127.0.0.1:{port}/v1")
            context, source = resolve_context(service, make_profile(ctx_size=262144))
        finally:
            server.shutdown()
        self.assertEqual((context, source), (4096, "live:llamacpp"))

    def test_no_probe_keeps_static_value_even_when_running(self) -> None:
        port, server, _ = _start_server(
            {"/slots": [{"id": 0, "n_ctx": 4096}], "/props": {"default_generation_settings": {"n_ctx": 4096}}}
        )
        try:
            service = make_service(health="ok", base_url=f"http://127.0.0.1:{port}/v1")
            context, source = resolve_context(service, make_profile(ctx_size=262144), probe=False)
        finally:
            server.shutdown()
        self.assertEqual((context, source), (262144, "profile:CTX_SIZE"))

    def test_missing_profile_and_size_are_unknown(self) -> None:
        context, source = resolve_context(make_service(health="-"), None)
        self.assertEqual((context, source), (None, "unknown"))


class ModelIdResolutionTest(unittest.TestCase):
    def test_live_model_wins(self) -> None:
        service = make_service(live_model="served-id")
        self.assertEqual(resolve_model_id(service, make_profile()), "served-id")

    def test_llamacpp_uses_model_name_alias(self) -> None:
        service = make_service(live_model="-")
        self.assertEqual(resolve_model_id(service, make_profile(model_name="qwen3.8-flash-next")), "qwen3.8-flash-next")

    def test_llamacpp_without_name_falls_back_to_model_file(self) -> None:
        service = make_service(live_model="-")
        profile = make_profile(model_name="")
        self.assertEqual(resolve_model_id(service, profile), "test.gguf")

    def test_sglang_uses_served_model_name(self) -> None:
        service = make_service(live_model="-")
        profile = make_profile(backend="sglang", served_model_name="eliza-small", model_name="ignored")
        self.assertEqual(resolve_model_id(service, profile), "eliza-small")

    def test_vllm_uses_model_id(self) -> None:
        service = make_service(live_model="-")
        profile = make_profile(backend="vllm", model_id="org/model-v2")
        self.assertEqual(resolve_model_id(service, profile), "org/model-v2")

    def test_missing_profile_falls_back_to_service_name(self) -> None:
        service = make_service(live_model="-")
        self.assertEqual(resolve_model_id(service, None), "eliza-medium")


class OpencodeConfigBuildTest(unittest.TestCase):
    def _write_stack(self, root: pathlib.Path, medium_base_url: str) -> None:
        medium_health_url = f"{medium_base_url.rstrip('/')}/models"
        (root / "configs").mkdir()
        (root / "configs" / "profiles" / "medium").mkdir(parents=True)
        (root / "configs" / "profiles" / "small").mkdir()
        (root / "configs" / "eliza-stack.toml").write_text(
            f"""
[stack]
name = "test-stack"

[[services]]
name = "eliza-medium"
profile = "medium/qwen-test-llamacpp"
health_url = "{medium_health_url}"
enabled = true

[[services]]
name = "eliza-small"
profile = "small/gemma-sglang"
health_url = "http://127.0.0.1:9/health"
enabled = true

[[services]]
name = "stt"
profile = "stt/faster-whisper-small-cpu"
health_url = "http://127.0.0.1:9/health"
enabled = true

[models.eliza-medium]
base_url = "{medium_base_url}"
public_name = "eliza-medium"

[models.eliza-small]
base_url = "http://127.0.0.1:8002/v1"
public_name = "eliza-small"
"""
        )
        (root / "configs" / "profiles" / "medium" / "qwen-test-llamacpp.env").write_text(
            'SERVICE_NAME="eliza-medium"\nBACKEND="llamacpp"\nMODEL_NAME="qwen3.8-flash-next"\n'
            'PORT="8001"\nCTX_SIZE="262144"\nMAX_TOKENS="4096"\n'
        )
        (root / "configs" / "profiles" / "small" / "gemma-sglang.env").write_text(
            'SERVICE_NAME="eliza-small"\nBACKEND="sglang"\nMODEL_ID="org/gemma-test"\n'
            'SERVED_MODEL_NAME="eliza-small"\nPORT="8002"\nMAX_MODEL_LEN="131072"\n'
        )

    def test_static_export_for_stopped_stack(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            self._write_stack(root, "http://127.0.0.1:9/v1")
            stack = DiscoveryEngine(root).discover(probe=False)
            warnings: list[str] = []
            config = build_opencode_config(stack, probe=False, warn=warnings.append)

        self.assertEqual(set(config["provider"]), {"eliza-medium", "eliza-small"})
        medium = config["provider"]["eliza-medium"]
        self.assertEqual(medium["npm"], "@ai-sdk/openai-compatible")
        self.assertEqual(medium["name"], "Eliza Medium")
        self.assertEqual(medium["options"], {"baseURL": "http://127.0.0.1:9/v1"})
        self.assertEqual(
            medium["models"]["eliza-medium"],
            {"name": "Eliza Medium", "limit": {"context": 262144, "output": 4096}},
        )
        small = config["provider"]["eliza-small"]
        self.assertEqual(
            small["models"]["eliza-small"],
            {"name": "Eliza Small", "limit": {"context": 131072}},
        )
        self.assertEqual(warnings, [])

    def test_live_export_uses_running_backend_context_and_model(self) -> None:
        port, server, _ = _start_server(
            {
                "/slots": [{"id": 0, "n_ctx": 32768}],
                "/props": {"default_generation_settings": {"n_ctx": 32768}},
                "/v1/models": {"data": [{"id": "live-qwen"}]},
            }
        )
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                self._write_stack(root, f"http://127.0.0.1:{port}/v1")
                stack = DiscoveryEngine(root).discover(probe=True)
                config = build_opencode_config(stack, probe=True, warn=lambda msg: None)
        finally:
            server.shutdown()

        medium = config["provider"]["eliza-medium"]
        self.assertEqual(medium["models"]["eliza-medium"]["limit"]["context"], 32768)
        small = config["provider"]["eliza-small"]["models"]["eliza-small"]["limit"]
        self.assertEqual(small, {"context": 131072})

    def test_render_output_is_valid_json_with_warnings_on_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "configs").mkdir()
            (root / "configs" / "eliza-stack.toml").write_text(
                """
[stack]
name = "empty"

[[services]]
name = "eliza-medium"
profile = "medium/missing-profile"
health_url = "http://127.0.0.1:9/v1/models"
enabled = true

[models.eliza-medium]
base_url = "http://127.0.0.1:8001/v1"
public_name = "eliza-medium"
"""
            )
            stack = DiscoveryEngine(root).discover(probe=False)
            rendered = render_opencode_config(stack, probe=False)

        self.assertEqual(json.loads(rendered), {"provider": {}})

    def test_host_override_rewrites_base_urls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            self._write_stack(root, "http://127.0.0.1:9/v1")
            stack = DiscoveryEngine(root).discover(probe=False)
            config = build_opencode_config(stack, probe=False, host="10.42.47.8")

        medium = config["provider"]["eliza-medium"]
        self.assertEqual(medium["options"], {"baseURL": "http://10.42.47.8:9/v1"})
        small = config["provider"]["eliza-small"]
        self.assertEqual(small["options"], {"baseURL": "http://10.42.47.8:8002/v1"})

    def test_key_falls_back_to_served_model_id_without_public_name(self) -> None:
        service = make_service(public_name=None, live_model="served-alias")
        profile = make_profile()
        stack = Stack(name="t", services={"eliza-medium": service}, profiles={"medium/test-profile": profile})
        config = build_opencode_config(stack, probe=False)

        self.assertEqual(list(config["provider"]), ["served-alias"])
        entry = config["provider"]["served-alias"]
        self.assertEqual(entry["name"], "served-alias")
        self.assertEqual(list(entry["models"]), ["served-alias"])


if __name__ == "__main__":
    unittest.main()
