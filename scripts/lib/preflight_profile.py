#!/usr/bin/env python3
"""Refuse to launch a llama.cpp profile that cannot fit on this host.

Exit 78 marks a configuration error so the service supervisor stops
recovering instead of restart-looping a profile the machine cannot hold.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "eliza-cli"))

from core.model_artifacts import gguf_shards  # noqa: E402

CONFIG_ERROR = 78


def weight_size_mib(model_path: pathlib.Path) -> int | None:
    total = 0
    for shard in gguf_shards(model_path):
        try:
            size = shard.stat().st_size
        except OSError:
            return None
        if size == 0:
            return None
        total += size
    return total // (1024 * 1024)


def free_vram_mib() -> int | None:
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if probe.returncode != 0:
        return None
    largest = None
    for line in probe.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            free = int(parts[0]) - int(parts[1])
        except ValueError:
            continue
        if largest is None or free > largest:
            largest = free
    return largest


def meminfo_kib(key: str) -> int | None:
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def main() -> int:
    backend = os.environ.get("BACKEND", "")
    if backend != "llamacpp":
        return 0

    model_path = os.environ.get("MODEL_PATH", "")
    if not model_path:
        model_dir = os.environ.get("MODEL_DIR", "")
        model_file = os.environ.get("MODEL_FILE", "")
        if not model_dir or not model_file:
            return 0
        model_path = str(pathlib.Path(model_dir) / model_file)
    resolved = pathlib.Path(model_path).expanduser()

    hardware = os.environ.get("HARDWARE", "").strip()
    host_class = os.environ.get("ELIZA_HOST_CLASS", "").strip()
    if hardware and host_class and hardware != "any" and hardware != host_class:
        print(
            f"Profile targets hardware class '{hardware}' but this host is '{host_class}'. "
            "Pick a profile for this host or set ELIZA_HOST.",
            flush=True,
        )
        return CONFIG_ERROR

    weights = weight_size_mib(resolved)
    if weights is None:
        print(f"Missing or empty model artifact: {resolved}", flush=True)
        return CONFIG_ERROR

    try:
        vram_weights = int(os.environ.get("PREFLIGHT_WEIGHTS_MIB", ""))
    except ValueError:
        vram_weights = weights

    free = free_vram_mib()
    if free is None:
        print(f"[preflight] weights {weights} MiB; nvidia-smi unavailable, skipping VRAM check", flush=True)
        return 0

    try:
        margin = int(os.environ.get("PREFLIGHT_MARGIN_MIB", "1024"))
    except ValueError:
        margin = 1024

    if vram_weights + margin > free:
        print(
            f"Model weights need {vram_weights} MiB plus a {margin} MiB margin, but only {free} MiB "
            f"of VRAM is free: {resolved}. Close GPU users, lower CTX_SIZE/N_GPU_LAYERS, or use a "
            "smaller profile (see configs/profiles/medium/qwen3.8-27b-ud-iq4-xs-24gb-*).",
            flush=True,
        )
        return CONFIG_ERROR

    available = meminfo_kib("MemAvailable")
    if available is not None and available // 1024 < weights:
        print(
            f"[preflight] warning: only {available // 1024} MiB of host RAM is available for the "
            f"{weights} MiB memory-mapped model; avoid --mlock-style pinning and heavy desktop load",
            file=sys.stderr,
            flush=True,
        )
    if meminfo_kib("SwapTotal") == 0:
        print("[preflight] warning: no swap configured; long loads may be killed by the OOM killer",
              file=sys.stderr, flush=True)

    if vram_weights != weights:
        print(
            f"[preflight] ok: weights {weights} MiB total ({vram_weights} MiB VRAM-resident), "
            f"free VRAM {free} MiB, margin {margin} MiB",
            flush=True,
        )
    else:
        print(f"[preflight] ok: weights {weights} MiB, free VRAM {free} MiB, margin {margin} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
