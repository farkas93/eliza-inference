#!/usr/bin/env python3
"""Resolve the active ELIZA_HOST id from hostname or GPU evidence.

Prints a single host id (the stem of configs/hosts/<id>.env) or nothing.
Ambiguous matches intentionally resolve to nothing so the caller keeps the
built-in defaults instead of guessing the wrong machine.
"""
from __future__ import annotations

import argparse
import fnmatch
import pathlib
import socket
import subprocess


def parse_env_file(path: pathlib.Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_hosts(hosts_dir: pathlib.Path) -> dict[str, dict[str, str]]:
    if not hosts_dir.is_dir():
        return {}
    return {path.stem: parse_env_file(path) for path in sorted(hosts_dir.glob("*.env"))}


def hostname_candidates() -> list[str]:
    try:
        name = socket.gethostname().strip().lower()
    except OSError:
        return []
    candidates = [name]
    if "." in name:
        candidates.append(name.split(".", 1)[0])
    return [candidate for candidate in candidates if candidate]


def hostname_matches(values: dict[str, str], candidates: list[str]) -> bool:
    patterns = str(values.get("ELIZA_HOST_MATCH", "")).lower().split()
    return any(
        fnmatch.fnmatch(host, pattern)
        for pattern in patterns
        for host in candidates
    )


def gpu_matches(values: dict[str, str]) -> bool:
    pattern = str(values.get("ELIZA_HOST_GPU_MATCH", "")).strip().lower()
    if not pattern:
        return False
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if probe.returncode != 0:
        return False
    return any(
        fnmatch.fnmatch(line.strip().lower(), pattern)
        for line in probe.stdout.splitlines()
        if line.strip()
    )


def detect(hosts_dir: pathlib.Path) -> str:
    available = load_hosts(hosts_dir)
    if not available:
        return ""
    hits = [host_id for host_id, values in available.items() if hostname_matches(values, hostname_candidates())]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return ""
    hits = [host_id for host_id, values in available.items() if gpu_matches(values)]
    return hits[0] if len(hits) == 1 else ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect the configured ELIZA host id.")
    parser.add_argument("hosts_dir", nargs="?", default="configs/hosts", type=pathlib.Path)
    args = parser.parse_args()
    host_id = detect(args.hosts_dir)
    if host_id:
        print(host_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
