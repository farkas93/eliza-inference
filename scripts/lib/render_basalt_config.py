#!/usr/bin/env python3
"""Render a Basalt serve config (version 2) from environment variables.

Used by services/*/start-basalt.sh. Unset variables are omitted so Basalt's
own defaults apply. BASALT_PACK and BASALT_CONFIG_OUT are required.
"""
from __future__ import annotations

import json
import os
import pathlib

ENTRY_KEYS = {
    "BASALT_KV": "kv",
    "BASALT_VISION": "vision",
    "BASALT_DRAFTER": "drafter",
    "BASALT_PLE_IO": "ple-io",
    "BASALT_GPU": "gpu",
    "BASALT_GPU_MODE": "gpu-mode",
}

INT_KEYS = {
    "BASALT_SPEC": "spec",
    "BASALT_MAX_RUNNING": "max-running",
    "BASALT_VRAM_RESERVE_MIB": "vram-reserve-mib",
    "BASALT_IDLE_SLEEP": "idle-sleep",
    "BASALT_IDLE_UNLOAD": "idle-unload",
}

BOOL_KEYS = {
    "BASALT_RESIDENT_EXPERTS": "resident-experts",
    "BASALT_MMAP_EXPERTS": "mmap-experts",
}

TRUE_VALUES = {"1", "true", "on", "yes"}
FALSE_VALUES = {"0", "false", "off", "no"}


def require_int(name: str, value: str) -> int:
    text = value.strip()
    try:
        parsed = int(text)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got: {value}")
    if str(parsed) != text:
        raise SystemExit(f"{name} must be a plain integer, got: {value}")
    return parsed


def build_config() -> dict[str, object]:
    pack = os.environ.get("BASALT_PACK", "").strip()
    if not pack:
        raise SystemExit("BASALT_PACK is required")

    entry: dict[str, object] = {"model": pack}

    alias = os.environ.get("BASALT_ALIAS", "").strip()
    if alias:
        entry["alias"] = alias

    for env_name, key in ENTRY_KEYS.items():
        value = os.environ.get(env_name, "").strip()
        if value:
            entry[key] = value

    for env_name, key in INT_KEYS.items():
        value = os.environ.get(env_name, "").strip()
        if value:
            entry[key] = require_int(env_name, value)

    for env_name, key in BOOL_KEYS.items():
        value = os.environ.get(env_name, "").strip().lower()
        if not value:
            continue
        if value in TRUE_VALUES:
            entry[key] = True
        elif value in FALSE_VALUES:
            entry[key] = False
        else:
            raise SystemExit(f"{env_name} must be a boolean, got: {value}")

    context = (os.environ.get("BASALT_MAX_CONTEXT") or os.environ.get("CTX_SIZE") or "").strip()
    if context:
        entry["max-context"] = require_int("BASALT_MAX_CONTEXT/CTX_SIZE", context)

    server: dict[str, object] = {}
    host = (os.environ.get("BASALT_HOST") or os.environ.get("HOST") or "").strip()
    if host:
        server["host"] = host
    port = (os.environ.get("BASALT_PORT") or os.environ.get("PORT") or "").strip()
    if port:
        server["port"] = require_int("BASALT_PORT/PORT", port)

    config: dict[str, object] = {"version": 2, "models": [entry]}
    if server:
        config["server"] = server
    return config


def main() -> int:
    out = os.environ.get("BASALT_CONFIG_OUT", "").strip()
    if not out:
        raise SystemExit("BASALT_CONFIG_OUT is required")
    config = build_config()
    out_path = pathlib.Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())