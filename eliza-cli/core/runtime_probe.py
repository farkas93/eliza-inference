from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import http.client
from dataclasses import replace
from typing import Dict
from urllib.request import Request, urlopen

from .models import Profile, Service


class RuntimeProbe:
    def __init__(self, root_dir: pathlib.Path):
        self.root_dir = root_dir
        self.state_path = root_dir / ".runtime" / "service_profiles.json"

    def merge_live_state(
        self,
        services: Dict[str, Service],
        profiles: Dict[str, Profile],
    ) -> Dict[str, Service]:
        runtime_profiles = self._load_runtime_profiles()
        merged: Dict[str, Service] = {}

        for name, service in services.items():
            live_model = "-"
            models_url = f"{service.base_url.rstrip('/')}/models" if service.base_url else ""
            if models_url and service.health_url.rstrip("/") == models_url:
                health_ok, live_model = self._probe_model_endpoint(models_url)
            else:
                health_ok = self._health_ok(service.health_url)
                if health_ok and service.base_url:
                    _, live_model = self._probe_model_endpoint(models_url)

            tmux_running = self._tmux_running(name)
            status = "running" if (tmux_running or health_ok) else "stopped"
            health = "ok" if health_ok else "-"

            live_profile = runtime_profiles.get(name)
            if live_profile is None and live_model not in ("", "-", "unavailable"):
                live_profile = self._infer_profile_from_model(name, live_model, profiles)

            recovery = self._load_supervisor_status(name)
            if tmux_running and not health_ok and recovery.get("profile") == live_profile:
                phase = recovery.get("status")
                if phase in {"backoff", "recovering"}:
                    status = "restarting"
                    health = "cleanup" if phase == "recovering" else f"retry #{recovery.get('restart_count', 0)}"
                elif phase == "starting":
                    status = "starting" if not recovery.get("restart_count") else "restarting"
                    health = "loading"
                elif phase in {"failed", "stopping"}:
                    status = phase

            drift = self._detect_drift(service, profiles, live_profile, live_model)

            merged[name] = replace(
                service,
                status=status,
                health=health,
                live_profile_id=live_profile,
                live_model=live_model,
                drift=drift,
            )

        return merged

    def _load_supervisor_status(self, service_name: str) -> dict:
        directory = pathlib.Path(os.environ.get("SERVICE_SUPERVISOR_DIR", str(self.root_dir / ".runtime")))
        path = directory / f"{service_name}.supervisor.json"
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return status if isinstance(status, dict) else {}

    def _load_runtime_profiles(self) -> Dict[str, str]:
        if not self.state_path.exists():
            return {}
        try:
            with open(self.state_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}

        if not isinstance(payload, dict):
            return {}
        return {str(service): str(profile) for service, profile in payload.items()}

    def _tmux_running(self, service_name: str) -> bool:
        session = service_name if service_name.startswith("eliza-") else f"eliza-{service_name}"
        if not self._command_exists("tmux"):
            return False
        result = subprocess.run(
            ["tmux", "has-session", "-t", session],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0

    def _command_exists(self, command_name: str) -> bool:
        return shutil.which(command_name) is not None

    def _health_ok(self, health_url: str) -> bool:
        if not health_url:
            return False
        request = Request(health_url, method="GET")
        try:
            with urlopen(request, timeout=1.5) as response:
                return 200 <= response.status < 300
        except (OSError, ValueError, http.client.HTTPException):
            return False

    def _probe_model_endpoint(self, models_url: str) -> tuple[bool, str]:
        request = Request(models_url, method="GET")
        try:
            with urlopen(request, timeout=2.0) as response:
                if not 200 <= response.status < 300:
                    return False, "unavailable"
                body = response.read().decode("utf-8", errors="replace")
        except (OSError, ValueError, http.client.HTTPException):
            return False, "unavailable"

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return True, "unavailable"

        if isinstance(data, dict):
            entries = data.get("data")
            if isinstance(entries, list) and entries:
                first = entries[0]
                if isinstance(first, dict) and "id" in first:
                    return True, str(first["id"])
            if "id" in data:
                return True, str(data["id"])

        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict) and "id" in first:
                return True, str(first["id"])

        return True, "unavailable"

    def _infer_profile_from_model(
        self,
        service_name: str,
        live_model: str,
        profiles: Dict[str, Profile],
    ) -> str | None:
        matches = [
            profile.name
            for profile in profiles.values()
            if profile.service_name == service_name and profile.model_file == live_model
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def _detect_drift(
        self,
        service: Service,
        profiles: Dict[str, Profile],
        live_profile: str | None,
        live_model: str,
    ) -> bool:
        if live_profile:
            return live_profile != service.profile_id

        configured_profile = profiles.get(service.profile_id)
        if configured_profile and live_model not in ("", "-", "unavailable"):
            return configured_profile.model_file != live_model

        return False
