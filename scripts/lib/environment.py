"""Host lifecycle only: no scheduler job supervisor or training dependencies."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pwd
import shlex
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

if __package__:
    from .runtime_state import save_state
    from .slurm_access import export_runtime_access, worker_export_access, worker_git_revision
else:
    from runtime_state import save_state
    from slurm_access import export_runtime_access, worker_export_access, worker_git_revision

SERVICES = ("stt", "tts", "eliza-small", "eliza-medium", "vocode-bridge", "voice-assistant")
# Reserve GPU memory for the larger model before starting smaller services,
# matching start-stack. A failed service must not prevent independent restores.
RESTORE_ORDER = ("eliza-medium", "eliza-small", "stt", "tts", "vocode-bridge", "voice-assistant")
LOCK_FD_ENV = "ELIZA_ENVIRONMENT_LOCK_FD"


class EnvironmentError(RuntimeError):
    pass


class EnvironmentBusy(EnvironmentError):
    pass


class EnvironmentManager:
    def __init__(self, root: Path, *, state_path: Path | None = None):
        self.root = root
        self.path = state_path or Path(os.environ.get(
            "ELIZA_ENVIRONMENT_STATE", str(root / ".runtime/environment.json")))
        self.lock_path = self.path.with_suffix(".lock")
        self.profile_path = Path(os.environ.get(
            "RUNTIME_STATE_FILE", str(root / ".runtime/service_profiles.json")))
        self.units = ("munge.service", "slurmctld.service", "slurmd.service", "slurmrestd.service")
        self.admin = shlex.split(os.environ.get("ELIZA_SLURM_ADMIN_PREFIX", "sudo -n"))
        self.partition = os.environ.get("ELIZA_SLURM_PARTITION", "training")
        self.node = os.environ.get("ELIZA_SLURM_NODE", socket.gethostname().split(".")[0])
        self.timeout = int(os.environ.get("CONTROL_START_TIMEOUT_SECONDS", "1200"))
        self.fd: int | None = None

    def state(self) -> dict:
        if not self.path.exists():
            return {"version": 1, "phase": "inference", "restore": []}
        data = json.loads(self.path.read_text())
        if data.get("version") != 1 or data.get("phase") not in {
            "inference", "training", "switching_to_training", "switching_to_inference", "failed"
        } or not isinstance(data.get("restore"), list):
            raise EnvironmentError("Invalid environment state; preserve it and investigate before switching")
        for entry in data["restore"]:
            if entry.get("service") not in SERVICES or not isinstance(entry.get("profile"), str):
                raise EnvironmentError("Invalid restore entry")
        return data

    def save(self, state: dict):
        save_state(self.path, state)

    @contextmanager
    def lock(self):
        if self.inherited_lock():
            previous = self.fd
            self.fd = int(os.environ[LOCK_FD_ENV])
            try:
                yield
            finally:
                self.fd = previous
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise EnvironmentBusy("Another host environment operation is running") from exc
            self.fd = handle.fileno()
            try:
                yield
            finally:
                self.fd = None
                fcntl.flock(handle, fcntl.LOCK_UN)

    def inherited_lock(self) -> bool:
        try:
            fd = int(os.environ[LOCK_FD_ENV])
            stat = os.fstat(fd)
            expected = self.lock_path.stat()
            if (stat.st_dev, stat.st_ino) != (expected.st_dev, expected.st_ino):
                return False
            # A matching descriptor alone is not enough: ensure it owns the
            # lock before allowing a nested lifecycle operation to reuse it.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except (KeyError, ValueError, OSError):
            return False

    def run(self, args: list[str], *, check: bool = True, admin: bool = False, timeout=None, capture: bool = True):
        env = os.environ.copy()
        fds = ()
        if self.fd is not None:
            env[LOCK_FD_ENV] = str(self.fd)
            fds = (self.fd,)
        result = subprocess.run(
            (self.admin if admin else []) + args, cwd=self.root,
            env=env, pass_fds=fds, capture_output=capture, text=True,
            timeout=self.timeout if timeout is None else timeout,
        )
        if check and result.returncode:
            detail = result.stderr.strip() if capture and result.stderr else "see output above"
            raise EnvironmentError(f"{shlex.join(args)} failed: {detail}")
        return result

    def unit_active(self, unit: str, *, user: bool = False) -> bool:
        result = self.run(["systemctl", *(["--user"] if user else []), "is-active", unit], check=False)
        if result.returncode not in (0, 3, 4):
            # A user bus is optional for CLI/tmux installations.
            if user and "Failed to connect to bus" in result.stderr:
                return False
            raise EnvironmentError(f"Cannot inspect {unit}: {result.stderr.strip()}")
        return result.returncode == 0

    @staticmethod
    def session(service: str) -> str:
        return service if service.startswith("eliza-") else "eliza-" + service

    def running(self, service: str) -> bool:
        result = self.run(["tmux", "has-session", "-t", "=" + self.session(service)], check=False)
        if result.returncode not in (0, 1):
            raise EnvironmentError("Cannot inspect inference tmux sessions")
        return result.returncode == 0

    def snapshot(self) -> list[dict]:
        profiles = json.loads(self.profile_path.read_text()) if self.profile_path.exists() else {}
        result = []
        for service in SERVICES:
            if self.running(service):
                profile = profiles.get(service)
                if not profile:
                    raise EnvironmentError(f"Running {service} has no recorded profile")
                result.append({"service": service, "profile": profile})
            elif self.unit_active(self.session(service) + ".service", user=True):
                raise EnvironmentError(f"Active {service} unit has no managed session to snapshot")
        return result

    def blocking_gpu_processes(self, services):
        result = self.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], timeout=5)
        remaining = set(result.stdout.split())
        if not remaining or not services:
            return remaining
        panes = set()
        for service in services:
            # All supported inference launchers run in the managed tmux session.
            result = self.run(["tmux", "list-panes", "-s", "-t", "=" + self.session(service),
                               "-F", "#{pane_pid}"], check=False, timeout=5)
            if result.returncode == 0:
                panes.update(result.stdout.split())
        parents = dict(line.split() for line in self.run(["ps", "-eo", "pid=,ppid="], timeout=5).stdout.splitlines())
        for pid in tuple(remaining):
            ancestor = pid
            seen = set()
            while ancestor and ancestor not in seen:
                if ancestor in panes:
                    remaining.remove(pid)
                    break
                seen.add(ancestor)
                ancestor = parents.get(ancestor)
        return remaining

    def wait_gpu_release(self, services=()):
        deadline = time.monotonic() + int(os.environ.get("ELIZA_GPU_RELEASE_TIMEOUT_SECONDS", "15"))
        while remaining := self.blocking_gpu_processes(services):
            if time.monotonic() >= deadline:
                raise EnvironmentError("GPU compute processes remain; environment switch is blocked: " +
                                       ", ".join(sorted(remaining)))
            time.sleep(0.5)

    def wait_inference_ready(self, service, profile):
        deadline = time.monotonic() + int(os.environ.get("ELIZA_INFERENCE_READY_TIMEOUT_SECONDS", "150"))
        command = [str(self.root / "scripts/smoke-test"), service, "--profile", profile]
        while True:
            if not self.running(service):
                raise EnvironmentError(f"{service} ({profile}) exited during restore; inspect ./scripts/logs {service}")
            try:
                result = self.run(command, check=False, timeout=min(30, max(1, deadline - time.monotonic())))
                if result.returncode == 0:
                    return
                detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
            except subprocess.TimeoutExpired:
                detail = "smoke test timed out"
            if time.monotonic() >= deadline:
                raise EnvironmentError(f"{service} ({profile}) did not become ready: {detail}")
            time.sleep(min(2, max(0, deadline - time.monotonic())))

    def partition_state(self, state: str):
        self.run(["scontrol", "update", f"PartitionName={self.partition}", f"State={state}"], admin=True)

    def guard_start(self, command: list[str]) -> int:
        with self.lock():
            if self.state()["phase"] != "inference":
                raise EnvironmentBusy("Inference starts are blocked outside inference mode")
            # Handles an out-of-band/manual scheduler start too.
            if os.environ.get("ELIZA_TRAINING_ENABLED", "false").lower() == "true":
                if any(self.unit_active(unit) for unit in self.units):
                    raise EnvironmentBusy("Slurm services must be stopped before inference starts")
            result = self.run(command, check=False)
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            return result.returncode

    def guard_stop(self, command: list[str]) -> int:
        with self.lock():
            result = self.run(command, check=False)
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            return result.returncode

    def switch(self, target: str) -> dict:
        with self.lock():
            state = self.state()
            if target == "training" and os.environ.get("ELIZA_TRAINING_ENABLED", "false").lower() != "true":
                raise EnvironmentError("Configure Slurm and set ELIZA_TRAINING_ENABLED=true before training")
            if state["phase"] == target:
                self.verify(target)
                return state
            if target == "training" and state["phase"] == "inference":
                # Preflight before touching a running inference stack.
                for unit in self.units:
                    loaded = self.run(["systemctl", "show", unit, "--property=LoadState", "--value"]).stdout.strip()
                    if loaded != "loaded":
                        raise EnvironmentError(f"Missing Slurm service: {unit}")
                    if self.unit_active(unit):
                        raise EnvironmentError("Scheduler already running outside training mode")
                state["restore"] = self.snapshot()
            state.update(phase="switching_to_" + target, target=target)
            state.pop("error", None)
            self.save(state)
            try:
                if target == "training":
                    self.enter_training(state)
                else:
                    self.enter_inference(state)
                state.update(phase=target)
                self.save(state)
                return state
            except EnvironmentBusy:
                # A busy scheduler remains in training mode with its submissions restored.
                state.update(phase="training", target="training")
                self.save(state)
                raise
            except Exception as exc:
                state.update(phase="failed", error=str(exc))
                self.save(state)
                raise

    def refresh_control(self) -> dict:
        """Reload the user daemon without touching scheduler or inference state."""
        with self.lock():
            state = self.state()
            if state["phase"] in {"switching_to_training", "switching_to_inference"}:
                raise EnvironmentBusy("Resolve the incomplete environment transition before restarting control")
            self.run(["systemctl", "--user", "restart", "eliza-control-daemon.service"])
            return state

    def refresh_control_runtime(self) -> dict:
        """Repair control's Python environment and reload it under the lifecycle lock."""
        with self.lock():
            state = self.state()
            if state["phase"] in {"switching_to_training", "switching_to_inference"}:
                raise EnvironmentBusy("Resolve the incomplete environment transition before updating control")
            unit = "eliza-control-daemon.service"
            self.run(["systemctl", "--user", "stop", unit])
            try:
                self.run([str(self.root / "scripts/installation-suite/install-control-daemon"), "--runtime-only"],
                         timeout=1800, capture=False)
            except Exception:
                # Keep the control endpoint available for diagnosis when possible.
                try:
                    self.run(["systemctl", "--user", "start", unit], check=False)
                except (OSError, subprocess.SubprocessError) as restart_error:
                    print(f"Control restart also failed: {restart_error}", file=sys.stderr)
                raise
            self.run(["systemctl", "--user", "start", unit])
            return state

    def rebuild_llamacpp(self, *, shared: bool = False) -> dict:
        """Rebuild under the lifecycle lock, preserving the exact restore snapshot."""
        with self.lock():
            state = self.state()
            if state["phase"] == "inference":
                self.verify("inference")
                state["restore"] = self.snapshot()
            elif state["phase"] == "failed" and state.get("target") == "inference":
                self.verify("inference")
                expected = {entry["service"]: entry["profile"] for entry in state["restore"]}
                for entry in self.snapshot():
                    if expected.get(entry["service"]) != entry["profile"]:
                        raise EnvironmentError(f"Unexpected running inference profile for {entry['service']}")
            else:
                raise EnvironmentBusy("llama.cpp reconciliation requires inference mode or an interrupted inference restore")
            state.update(phase="switching_to_inference", target="inference")
            state.pop("error", None)
            self.save(state)
            try:
                print("[reconcile] Pausing the saved inference services for llama.cpp setup", flush=True)
                self.stop_inference()
                args = [str(self.root / "scripts/setup"), "llamacpp", "--no-update"]
                if shared:
                    args.append("--shared")
                self.run(args, timeout=7200, capture=False)
                print("[reconcile] Restoring the saved inference services", flush=True)
                self.enter_inference(state)
                state.update(phase="inference")
                self.save(state)
                return state
            except Exception as exc:
                state.update(phase="failed", error=str(exc))
                self.save(state)
                raise

    def refresh_service(self, service: str, profile: str) -> dict:
        """Reload one managed service while preserving the running snapshot."""
        if service not in SERVICES or not profile:
            raise EnvironmentError("Invalid service or profile for reconciliation")
        with self.lock():
            state = self.state()
            if state["phase"] != "inference":
                raise EnvironmentBusy("Service reconciliation requires inference mode")
            self.verify("inference")
            live = self.snapshot()
            selected = next((entry for entry in live if entry["service"] == service), None)
            if not selected or selected["profile"] != profile:
                raise EnvironmentError(f"Running {service} does not match the requested profile {profile}")
            state.update(phase="switching_to_inference", target="inference", restore=live)
            state.pop("error", None)
            self.save(state)
            try:
                unit = self.session(service) + ".service"
                if self.unit_active(unit, user=True):
                    self.run(["systemctl", "--user", "stop", unit])
                self.run([str(self.root / "scripts/stop"), service, "--profile", profile])
                self.run([str(self.root / "scripts/start"), service, "--profile", profile])
                self.wait_inference_ready(service, profile)
                state.update(phase="inference")
                self.save(state)
                return state
            except Exception as exc:
                state.update(phase="failed", error=str(exc))
                self.save(state)
                raise

    def training_token(self) -> dict:
        with self.lock():
            if self.state()["phase"] != "training":
                raise EnvironmentBusy("Training credentials are available only in training mode")
            self.verify("training")
            user = os.environ.get("ELIZA_SLURM_USER", "eliza-slurm")
            lifespan = int(os.environ.get("ELIZA_SLURM_TOKEN_LIFESPAN", "3600"))
            if not user or not 300 <= lifespan <= 86400:
                raise EnvironmentError("Invalid configured training identity or token lifespan")
            if pwd.getpwnam(user).pw_uid == 0:
                raise EnvironmentError("Training credentials cannot delegate a root identity")
            output = self.run(["scontrol", "token", "username=" + user, "lifespan=" + str(lifespan)], admin=True).stdout.strip()
            if not output.startswith("SLURM_JWT=") or "\n" in output:
                raise EnvironmentError("Slurm did not return the expected credential format")
            return {"user_name": user, "token": output.removeprefix("SLURM_JWT="),
                    "expires_at": int(time.time()) + lifespan}

    def advertise(self):
        path = Path(os.environ.get("ELIZA_SLURM_HOST_CONFIG", "/etc/eliza-slurm/host.json"))
        host = json.loads(path.read_text())
        state = self.state()
        ready, error = False, None
        if state["phase"] == "training":
            try:
                self.verify("training")
                ready = True
            except Exception as exc:
                error = str(exc)
        model_export = self.model_export_advertisement(host.get("job_user"))
        return {"version": 1, "rest_url": host["rest_url"], "api_versions": host["api_versions"],
                "partitions": host["partitions"], "workspace": host["workspace"], "job_user": host["job_user"],
                "mode": state["phase"], "ready": ready, "error": error,
                "model_export": model_export}

    @staticmethod
    def model_export_advertisement(job_user: str | None = None) -> dict:
        """Expose non-secret export inputs from the inference host's one config source.

        Availability is evaluated for the Slurm job account, not for the daemon,
        because conversion and quantization happen on the worker.
        """
        bucket = (os.environ.get("MODELS_BUCKET") or "").strip()
        prefix = (os.environ.get("MODELS_PREFIX") or "").strip("/")
        llama_dir = Path(os.environ.get("LLAMA_CPP_DIR") or
                         str(Path.home() / "src" / "llama.cpp")).expanduser()
        build_dir = Path(os.environ.get("LLAMA_CPP_BUILD_DIR") or
                         str(llama_dir / "build")).expanduser()
        user = (job_user or os.environ.get("ELIZA_SLURM_USER") or "eliza-slurm").strip()
        result = {"models_bucket": bucket or None, "models_prefix": prefix,
                  "llama_cpp_dir": str(llama_dir.resolve()),
                  "llama_cpp_build_dir": str(build_dir.resolve()),
                  "llama_cpp_revision": None,
                  "llama_cpp_converter_available": False, "llama_cpp_quantizer_available": False}
        access = export_runtime_access(llama_dir, user)
        if llama_dir.is_dir():
            try:
                revision = subprocess.run(["git", "-C", str(llama_dir), "rev-parse", "HEAD"],
                                          capture_output=True, text=True, check=True, timeout=5).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                revision = ""
            result["llama_cpp_revision"] = revision if len(revision) == 40 else None
            result["llama_cpp_converter_available"] = (llama_dir / "convert_hf_to_gguf.py").is_file()
            quantizer = llama_dir / "build/bin/llama-quantize"
            result["llama_cpp_quantizer_available"] = quantizer.is_file() and os.access(quantizer, os.X_OK)
            actual_error = worker_export_access(llama_dir.resolve(), user)
            access = {"user": user, "ok": not actual_error,
                      "blockers": [actual_error] if actual_error else []}
        if build_dir != llama_dir / "build":
            access["blockers"].append(
                f"LLAMA_CPP_BUILD_DIR={build_dir} is ignored by the exporter, which uses {llama_dir / 'build'}")
            access["ok"] = False
        if access["ok"]:
            worker_revision, error = worker_git_revision(llama_dir.resolve(), user)
            if error:
                access["blockers"].append(error)
                access["ok"] = False
            elif worker_revision != result["llama_cpp_revision"]:
                access["blockers"].append("Slurm worker and control daemon see different llama.cpp revisions")
                access["ok"] = False
        result["llama_cpp_worker"] = access
        result["llama_cpp_worker_ready"] = bool(access["ok"])
        return result

    def stop_inference(self):
        for service in reversed(SERVICES):
            unit = self.session(service) + ".service"
            if self.unit_active(unit, user=True):
                self.run(["systemctl", "--user", "stop", unit])
            if self.running(service):
                self.run([str(self.root / "scripts/stop"), service])
        if any(self.running(service) for service in SERVICES):
            raise EnvironmentError("Inference sessions remain after shutdown")
        self.wait_gpu_release()

    def enter_training(self, state: dict):
        self.stop_inference()
        for unit in self.units[:-1]:
            self.run(["systemctl", "start", unit], admin=True)
        self.partition_state("UP")
        self.wait_training(rest=False)
        # Open submission only once the compute node is ready.
        self.run(["systemctl", "start", self.units[-1]], admin=True)
        self.wait_training()

    def wait_training(self, *, rest: bool = True):
        deadline = time.monotonic() + int(os.environ.get("ELIZA_SLURM_READY_TIMEOUT_SECONDS", "60"))
        while True:
            try:
                self.verify("training", rest=rest)
                return
            except EnvironmentError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def rest_ready(self):
        url = os.environ.get("ELIZA_SLURM_REST_URL", "http://127.0.0.1:6820").rstrip("/")
        try:
            with urlopen(url + "/openapi/v3", timeout=5) as response:
                if response.status != 200:
                    raise EnvironmentError("Slurm REST listener is not ready")
        except HTTPError as exc:
            # JWT is issued after activation; an authentication challenge is ready.
            if exc.code not in (401, 403):
                raise EnvironmentError("Slurm REST listener is not ready") from exc
        except (URLError, TimeoutError) as exc:
            raise EnvironmentError("Slurm REST listener is not ready") from exc

    def enter_inference(self, state: dict):
        controller = self.unit_active("slurmctld.service")
        if controller:
            # INACTIVE rejects submissions and stops scheduling, including local sbatch.
            self.partition_state("INACTIVE")
        self.run(["systemctl", "stop", "slurmrestd.service"], admin=True)
        if controller:
            jobs = self.run(["squeue", "--all", "--noheader", "--format=%i %T"]).stdout.strip()
            if jobs:
                self.partition_state("UP")
                self.run(["systemctl", "start", "slurmrestd.service"], admin=True)
                raise EnvironmentBusy("Training jobs remain; finish or explicitly cancel them first: " + jobs)
        for unit in reversed(self.units[:-1]):
            self.run(["systemctl", "stop", unit], admin=True)
        self.verify("inference")
        # A previous restore may have started a model before its smoke test passed.
        # Allow only GPU processes belonging to live sessions with saved profiles.
        profiles = {entry["service"]: entry["profile"] for entry in state["restore"]}
        live = self.snapshot()
        for entry in live:
            if profiles.get(entry["service"]) != entry["profile"]:
                raise EnvironmentError(f"Unexpected running inference profile for {entry['service']}: {entry['profile']}")
        running = {entry["service"] for entry in live}
        self.wait_gpu_release(running)
        failures = []
        ordered = sorted(state["restore"], key=lambda entry: RESTORE_ORDER.index(entry["service"]))
        for entry in ordered:
            service, profile = entry["service"], entry["profile"]
            try:
                was_running = service in running and self.running(service)
                if not was_running:
                    self.run([str(self.root / "scripts/start"), service, "--profile", profile])
                try:
                    self.wait_inference_ready(service, profile)
                except EnvironmentError:
                    if not was_running or not self.running(service):
                        raise
                    # A previous failed restore may have left a process using old
                    # packages or model files. Restart that saved service once.
                    self.run([str(self.root / "scripts/stop"), service, "--profile", profile])
                    self.run([str(self.root / "scripts/start"), service, "--profile", profile])
                    self.wait_inference_ready(service, profile)
            except (EnvironmentError, OSError, subprocess.SubprocessError) as exc:
                failures.append(f"{service} ({profile}): {exc}")
        if failures:
            raise EnvironmentError("Inference restoration incomplete: " + "; ".join(failures))

    def verify(self, mode: str, *, rest: bool = True):
        if mode == "inference":
            if any(self.unit_active(unit) for unit in self.units):
                raise EnvironmentError("Training services remain active")
            return
        required = self.units if rest else self.units[:-1]
        if not all(self.unit_active(unit) for unit in required):
            raise EnvironmentError("Training services are not all active")
        if rest:
            self.rest_ready()
        ping = self.run(["scontrol", "ping"]).stdout
        if "is UP" not in ping:
            raise EnvironmentError("Slurm controller is not ready: " + ping.strip())
        # Slurm rejects --all together with --partition. Include the partition
        # name (%R, without the default-partition asterisk) and filter locally.
        rows = self.run(["sinfo", "--all", "--noheader", "--nodes=" + self.node,
                         "--format=%R|%a|%T|%E"]).stdout.splitlines()
        matching = []
        for row in rows:
            partition, _, detail = row.partition("|")
            if partition.strip() == self.partition:
                matching.append(detail)
        if not matching:
            raise EnvironmentError(f"Slurm returned no matching node {self.node} in partition {self.partition}")
        for row in matching:
            fields = [field.strip().lower() for field in row.split("|", 2)]
            if len(fields) != 3 or fields[0] != "up" or fields[1] not in {"idle", "allocated", "mixed", "completing"}:
                raise EnvironmentError(f"Slurm node {self.node} is not ready in {self.partition} (availability|state|reason): {row}")
        if any(self.running(service) for service in SERVICES):
            raise EnvironmentError("Inference sessions are running in training mode")


def main() -> int:
    parser = argparse.ArgumentParser(description="Switch the DGX between inference and on-demand Slurm.")
    parser.add_argument("command", choices=("status", "advertise", "training", "inference", "token", "guard-start", "guard-stop", "lock-held", "lock-owned", "refresh-control", "refresh-control-runtime", "rebuild-llamacpp", "refresh-service"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    manager = EnvironmentManager(Path(__file__).resolve().parents[2])
    try:
        if args.command == "lock-owned":
            return 0 if manager.inherited_lock() else 1
        if args.command == "lock-held":
            if not manager.inherited_lock():
                return 1
            return 0 if manager.state()["phase"] in {"inference", "switching_to_inference"} else 1
        if args.command == "guard-start":
            return manager.guard_start(args.args[1:] if args.args[:1] == ["--"] else args.args)
        if args.command == "guard-stop":
            return manager.guard_stop(args.args[1:] if args.args[:1] == ["--"] else args.args)
        if args.command == "advertise":
            print(json.dumps(manager.advertise()))
        elif args.command == "token":
            print(json.dumps(manager.training_token()))
        elif args.command == "status":
            print(json.dumps(manager.state()))
        elif args.command == "refresh-control":
            print(json.dumps(manager.refresh_control()))
        elif args.command == "refresh-control-runtime":
            print(json.dumps(manager.refresh_control_runtime()))
        elif args.command == "rebuild-llamacpp":
            if args.args not in ([], ["--shared"]):
                parser.error("rebuild-llamacpp accepts only --shared")
            print(json.dumps(manager.rebuild_llamacpp(shared=bool(args.args))))
        elif args.command == "refresh-service":
            if len(args.args) != 3 or args.args[1] != "--profile":
                parser.error("refresh-service requires SERVICE --profile PROFILE")
            print(json.dumps(manager.refresh_service(args.args[0], args.args[2])))
        else:
            print(json.dumps(manager.switch(args.command)))
        return 0
    except EnvironmentBusy as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
