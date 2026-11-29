"""Render an opencode provider configuration for the eliza inference stack.

opencode only auto-compacts sessions and reports context usage when a model
declares a context limit. Custom OpenAI-compatible providers do not advertise
one, so this module exports an opencode `providers` snippet with explicit
`limit` values resolved from the active profile and, when the service is
running, from the live backend.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

from .models import Profile, Service, Stack

PROVIDER_NPM = "@ai-sdk/openai-compatible"
PROBE_TIMEOUT = 2.0
UNKNOWN_MODEL_IDS = ("", "-", "unavailable")

ResolvedContext = Tuple[Optional[int], str]


def _get_json(url: str, timeout: float = PROBE_TIMEOUT) -> Any:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if not 200 <= response.status < 300:
            raise urllib.error.URLError(f"unexpected status {response.status} for {url}")
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _root_url(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


def _slot_context(root: str) -> Optional[int]:
    slots = _get_json(f"{root}/slots")
    if not isinstance(slots, list) or not slots:
        return None
    values = [
        slot["n_ctx"]
        for slot in slots
        if isinstance(slot, dict) and isinstance(slot.get("n_ctx"), int) and slot["n_ctx"] > 0
    ]
    return min(values) if values else None


def _llamacpp_context(root: str) -> Optional[int]:
    try:
        context = _slot_context(root)
    except Exception:
        context = None
    if context is not None:
        return context
    try:
        props = _get_json(f"{root}/props")
    except Exception:
        return None
    if not isinstance(props, dict):
        return None
    settings = props.get("default_generation_settings")
    if isinstance(settings, dict) and isinstance(settings.get("n_ctx"), int) and settings["n_ctx"] > 0:
        return settings["n_ctx"]
    if isinstance(props.get("n_ctx"), int) and props["n_ctx"] > 0:
        return props["n_ctx"]
    return None


def _server_info_context(root: str, key: str) -> Optional[int]:
    info = _get_json(f"{root}/get_server_info")
    if not isinstance(info, dict):
        return None
    value = info.get(key)
    if isinstance(value, int) and value > 0:
        return value
    return None


def probe_live_context(base_url: str, backend: str) -> ResolvedContext:
    """Query a running backend for the context window it actually loaded."""
    if not base_url:
        return None, "live"
    root = _root_url(base_url)
    try:
        if backend == "llamacpp":
            context = _llamacpp_context(root)
        elif backend == "vllm":
            context = _server_info_context(root, "max_model_len")
        elif backend == "sglang":
            context = _server_info_context(root, "context_length")
        else:
            context = None
    except Exception:
        context = None
    if context is None:
        return None, "live"
    return context, f"live:{backend}"


def resolve_model_id(service: Service, profile: Optional[Profile]) -> str:
    live = service.live_model
    if live not in UNKNOWN_MODEL_IDS:
        return live
    if profile is not None:
        if profile.backend == "sglang" and profile.served_model_name:
            return profile.served_model_name
        if profile.backend == "vllm" and (profile.model_id or profile.model_repo):
            return profile.model_id or profile.model_repo
        if profile.model_name:
            return profile.model_name
        if profile.model_file:
            return profile.model_file
    return service.name


def resolve_context(service: Service, profile: Optional[Profile], probe: bool = True) -> ResolvedContext:
    if probe and profile is not None and service.base_url and service.health == "ok":
        context, source = probe_live_context(service.base_url, profile.backend)
        if context is not None:
            return context, source
    if profile is not None:
        if profile.max_model_len > 0:
            return profile.max_model_len, "profile:MAX_MODEL_LEN"
        if profile.ctx_size > 0:
            return profile.ctx_size, "profile:CTX_SIZE"
    return None, "unknown"


def _apply_host(base_url: str, host: Optional[str]) -> str:
    if not host:
        return base_url
    parts = urllib.parse.urlsplit(base_url)
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def build_opencode_config(
    stack: Stack,
    probe: bool = True,
    warn: Optional[Callable[[str], None]] = None,
    host: Optional[str] = None,
) -> Dict[str, Any]:
    def note(message: str) -> None:
        if warn is not None:
            warn(message)

    providers: Dict[str, Any] = {}
    for name in sorted(stack.services):
        service = stack.services[name]
        if not service.enabled or not service.base_url:
            continue
        profile_id = service.live_profile_id or service.profile_id
        profile = stack.profiles.get(profile_id)
        if profile is None:
            note(f"[opencode] {name}: profile '{profile_id}' not found; skipping")
            continue

        key = service.public_name or resolve_model_id(service, profile)
        context, source = resolve_context(service, profile, probe=probe)
        if context is None:
            note(f"[opencode] {name}: no context size available; exported without limit.context")

        limit: Dict[str, int] = {}
        if context is not None:
            limit["context"] = context
        if profile.max_tokens > 0:
            limit["output"] = profile.max_tokens

        if key.startswith("eliza-"):
            display_name = f"Eliza {key[len('eliza-'):].title()}"
        else:
            display_name = key

        model_entry: Dict[str, Any] = {"name": display_name}
        if limit:
            model_entry["limit"] = limit

        providers[key] = {
            "npm": PROVIDER_NPM,
            "name": display_name,
            "options": {"baseURL": _apply_host(service.base_url, host)},
            "models": {key: model_entry},
        }
    return {"provider": providers}


def render_opencode_config(stack: Stack, probe: bool = True, host: Optional[str] = None) -> str:
    return json.dumps(
        build_opencode_config(
            stack, probe=probe, host=host, warn=lambda msg: print(msg, file=sys.stderr)
        ),
        indent=2,
    )
