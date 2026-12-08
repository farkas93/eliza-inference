"""Reconcile the selected host's checked-in stack recipe with the local machine.

Model data and virtual environments live outside Git. The recipe selects profiles;
the existing installers remain responsible for provisioning each runtime.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from urllib.parse import urlsplit

if __package__:
    from .control_install import PLUGINS, SLURM_SHA, VERSION
    from .service_recipe_state import fingerprint as service_fingerprint, load as load_service_recipes
    from .slurm_access import worker_export_access, worker_git_revision
else:
    from control_install import PLUGINS, SLURM_SHA, VERSION
    from service_recipe_state import fingerprint as service_fingerprint, load as load_service_recipes
    from slurm_access import worker_export_access, worker_git_revision

SERVICES = {"eliza-small", "eliza-medium", "stt", "tts", "vocode-bridge"}
START_ORDER = {name: rank for rank, name in enumerate(
    ("eliza-medium", "eliza-small", "stt", "tts", "vocode-bridge"))}
PROFILE_FIELDS = ("SERVICE_NAME", "BACKEND", "MODEL_DIR", "MODEL_FILE", "MMPROJ_FILE",
                  "MMPROJ_PATH", "PIPER_VOICE_PATH", "PIPER_CONFIG_PATH", "LLAMA_RUNTIME", "PORT")
SERVICE_SOURCES = {"stt": "services/stt/app.py", "tts": "services/tts/app.py",
                   "vocode-bridge": "services/vocode_bridge/app.py"}


@dataclass(frozen=True)
class Issue:
    component: str
    detail: str
    action: str = ""


def safe_endpoint(value: str) -> str:
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.hostname:
            return "invalid"
        host = parsed.hostname
        if ":" in host:
            host = "[" + host + "]"
        return parsed.scheme + "://" + host + (f":{parsed.port}" if parsed.port else "")
    except (TypeError, ValueError):
        return "invalid"


def load_recipe(root: Path, config_path: Path) -> list[dict]:
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    services = []
    seen = set()
    for entry in data.get("services", []):
        if not isinstance(entry, dict):
            raise ValueError("Stack recipe services must be objects")
        enabled = entry.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("Stack recipe enabled values must be booleans")
        if not enabled:
            continue
        name, profile = entry.get("name"), entry.get("profile")
        if name not in SERVICES or name in seen:
            raise ValueError(f"Unsupported or duplicate recipe service: {name!r}")
        if not isinstance(profile, str) or not profile or Path(profile).is_absolute() or ".." in Path(profile).parts:
            raise ValueError(f"Invalid recipe profile for {name}: {profile!r}")
        profile_path = (root / "configs/profiles" / (profile + ".env")).resolve()
        if not profile_path.is_relative_to((root / "configs/profiles").resolve()) or not profile_path.is_file():
            raise ValueError(f"Recipe profile does not exist: {profile}")
        seen.add(name)
        services.append({"name": name, "profile": profile, "profile_path": profile_path})
    if not services:
        raise ValueError("The selected stack recipe contains no enabled services")
    return sorted(services, key=lambda entry: START_ORDER[entry["name"]])


class HostRecipe:
    def __init__(self, root: Path, env: dict[str, str], *, host_path: Path | None = None,
                 helper_path: Path | None = None, slurm_config_path: Path | None = None,
                 slurm_link_dir: Path | None = None):
        self.root = root.resolve()
        self.env = dict(env)
        raw_config = self.env.get("ELIZA_STACK_CONFIG") or "configs/eliza-stack.toml"
        self.config = Path(raw_config)
        if not self.config.is_absolute():
            self.config = self.root / self.config
        self.services = load_recipe(self.root, self.config)
        self.host_path = host_path or Path(self.env.get("ELIZA_SLURM_HOST_CONFIG") or "/etc/eliza-slurm/host.json")
        self.helper_path = helper_path or Path("/usr/local/sbin/eliza-slurm-admin")
        self.slurm_config_path = slurm_config_path or Path("/etc/slurm/slurm.conf")
        self.slurm_link_dir = slurm_link_dir or Path("/usr/local/bin")
        self.training_required = (self.env.get("ELIZA_HOST_CLASS") == "spark-128gb"
                                  or self.env.get("ELIZA_TRAINING_ENABLED", "").lower() == "true"
                                  or self.host_path.exists())
        self.state_path = Path(self.env.get("ELIZA_ENVIRONMENT_STATE") or self.root / ".runtime/environment.json")
        runtime_state = Path(self.env.get("RUNTIME_STATE_FILE") or self.root / ".runtime/service_profiles.json")
        self.recipe_state_path = Path(self.env.get("SERVICE_RECIPE_STATE") or runtime_state.parent / "service_recipes.json")
        self.lock_fd: int | None = None

    def command(self, args: list[str], *, capture=True, timeout=180) -> subprocess.CompletedProcess:
        try:
            env = self.env.copy()
            fds = ()
            if self.lock_fd is not None:
                env["ELIZA_ENVIRONMENT_LOCK_FD"] = str(self.lock_fd)
                fds = (self.lock_fd,)
            return subprocess.run(args, cwd=self.root, env=env, pass_fds=fds, capture_output=capture,
                                  text=True, check=False, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(args, 1, "", str(exc))

    @contextmanager
    def lock(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.with_suffix(".lock").open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another host environment operation is running") from exc
            self.lock_fd = handle.fileno()
            try:
                yield
            finally:
                self.lock_fd = None
                fcntl.flock(handle, fcntl.LOCK_UN)

    def profile(self, entry: dict) -> dict[str, str]:
        # Profile files are the same checked-in shell recipes used by setup/start.
        code = "import json,os; print(json.dumps({k:os.environ.get(k,'') for k in " + repr(PROFILE_FIELDS) + "}))"
        result = self.command(["bash", "-c", 'set -a; source "$1"; exec "$2" -c "$3"',
                               "profile", str(entry["profile_path"]), sys.executable, code], timeout=15)
        if result.returncode:
            raise ValueError(f"Cannot load {entry['profile']}: {result.stderr.strip()}")
        values = json.loads(result.stdout)
        if values["SERVICE_NAME"] != entry["name"]:
            raise ValueError(f"Profile {entry['profile']} belongs to {values['SERVICE_NAME']!r}, not {entry['name']}")
        return values

    def state(self) -> dict:
        if not self.state_path.exists():
            return {"phase": "inference", "restore": []}
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("version") != 1 or state.get("phase") not in {
            "inference", "training", "switching_to_inference", "switching_to_training", "failed"
        } or not isinstance(state.get("restore"), list):
            raise ValueError(f"Invalid environment state: {self.state_path}")
        for entry in state["restore"]:
            if (not isinstance(entry, dict) or entry.get("service") not in SERVICES | {"voice-assistant"}
                    or not isinstance(entry.get("profile"), str)):
                raise ValueError(f"Invalid restore entry in {self.state_path}")
        return state

    def control_issue(self) -> Issue | None:
        if not self.training_required:
            return None
        if not self.host_path.is_file() and not self.helper_path.is_file():
            return Issue("control", "Slurm control is not fully installed", "control-install")
        if not self.host_path.is_file() or not self.helper_path.is_file():
            return Issue("control", "Slurm control is partially installed; preserve and inspect its existing files")
        if self.host_path.is_symlink() or self.helper_path.is_symlink():
            return Issue("control", "Installed control files are symlinks; preserve and inspect them")
        host = json.loads(self.host_path.read_text(encoding="utf-8"))
        if not isinstance(host, dict):
            return Issue("control", "Installed host configuration is invalid")
        raw_partitions = host.get("partitions")
        if not isinstance(raw_partitions, list) or any(not isinstance(part, dict) for part in raw_partitions):
            return Issue("control", "Installed host configuration has invalid partitions")
        partitions = [part for part in raw_partitions if part.get("name") == "training"]
        if (not isinstance(host.get("rest_url"), str) or not host["rest_url"]
                or not isinstance(host.get("job_user"), str) or not host["job_user"]
                or not isinstance(host.get("control_user"), str) or not host["control_user"]
                or not isinstance(host.get("state"), str) or not host["state"] or not Path(host["state"]).is_absolute()
                or not isinstance(host.get("node"), str) or not host["node"]
                or not isinstance(host.get("slurm_prefix"), str) or not Path(host["slurm_prefix"]).is_absolute()
                or len(partitions) != 1 or type(partitions[0].get("memory_mb")) is not int
                or partitions[0]["memory_mb"] < 1):
            return Issue("control", "Installed host configuration is incomplete")
        if host["control_user"] != pwd.getpwuid(os.getuid()).pw_name:
            return Issue("control", f"Run setup as the installed control account: {host['control_user']}")
        if Path(host["state"]).expanduser().resolve() != self.state_path.expanduser().resolve():
            return Issue("control", "Configured lifecycle state differs from the installed host state")
        desired = (self.root / "scripts/lib/slurm_admin.py").read_bytes()
        if hashlib.sha256(self.helper_path.read_bytes()).digest() != hashlib.sha256(desired).digest():
            return Issue("control", "Installed Slurm helper differs from the checked-in recipe", "control-refresh")
        prefix = Path(host["slurm_prefix"])
        marker = prefix / ".eliza-complete"
        if prefix.name != VERSION or not marker.is_file() or marker.read_text().strip() != SLURM_SHA:
            return Issue("control", f"Installed Slurm does not match the pinned {VERSION} build; preserve and inspect it")
        for name in ("slurmd", "slurmctld", "slurmrestd"):
            path = prefix / "sbin" / name
            if not path.is_file() or not os.access(path, os.X_OK):
                return Issue("control", f"Slurm executable is missing: {path}; preserve and inspect the build")
        for name in ("scontrol", "sinfo", "squeue", "sbatch", "srun", "scancel"):
            path = prefix / "bin" / name
            active = shutil.which(name, path=self.env.get("PATH"))
            if not path.is_file() or not os.access(path, os.X_OK):
                return Issue("control", f"Slurm executable is missing: {path}; preserve and inspect the build")
            if not active:
                link = self.slurm_link_dir / name
                if link.is_symlink() and link.resolve() == path.resolve():
                    return Issue("control", f"Slurm command is installed but not on PATH: {name}")
                if not link.exists() and not link.is_symlink():
                    return Issue("control", f"Managed Slurm command link is missing: {name}", "control-refresh")
                return Issue("control", f"Slurm command link conflicts with the installed build: {link}")
            if Path(active).resolve() != path.resolve():
                return Issue("control", f"Slurm command points to another installation: {name}")
        for name in PLUGINS:
            if not (prefix / "lib/slurm" / (name + ".so")).is_file():
                return Issue("control", f"Slurm plugin is missing: {name}; preserve and inspect the build")
        version = self.command([str(prefix / "sbin/slurmd"), "--version"], timeout=10)
        if version.returncode or version.stdout.strip() != "slurm " + VERSION:
            return Issue("control", "Installed Slurm reports an unexpected version; preserve and inspect the build")
        if not self.slurm_config_path.is_file() or self.slurm_config_path.is_symlink():
            return Issue("control", "Slurm configuration is missing or unmanaged")
        lines = self.slurm_config_path.read_text(encoding="utf-8").splitlines()
        node_lines = [line for line in lines if line.startswith("NodeName=" + host["node"] + " ")]
        if len(node_lines) != 1 or f"RealMemory={partitions[0]['memory_mb']}" not in node_lines[0].split():
            return Issue("control", "Slurm node memory differs from the installed host advertisement")
        return None

    def daemon_issue(self) -> Issue | None:
        if not self.training_required or not self.host_path.is_file():
            return None
        unit = self.command(["systemctl", "--user", "show", "eliza-control-daemon.service",
                             "--property=WorkingDirectory", "--value"], timeout=5)
        if unit.returncode or not unit.stdout.strip():
            return Issue("control-daemon", "Cannot inspect the installed control systemd unit")
        if Path(unit.stdout.strip()).resolve() != self.root:
            return Issue("control-daemon", f"The control service points to another checkout: {unit.stdout.strip()}")
        host = self.env.get("HOST") or "127.0.0.1"
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = "[" + host + "]"
        url = "http://" + host + ":" + self.env.get("PORT", "8030") + "/health"
        try:
            with urlopen(url, timeout=5) as response:
                health = json.load(response)
        except (OSError, URLError, ValueError) as exc:
            return Issue("control-daemon", f"Health check failed: {exc}", "daemon-refresh")
        if not isinstance(health, dict):
            return Issue("control-daemon", "The control health response is invalid")
        daemon_root = health.get("root_dir")
        if (health.get("service") != "control-daemon" or not isinstance(daemon_root, str)
                or not daemon_root or Path(daemon_root).resolve() != self.root):
            return Issue("control-daemon", "The running daemon belongs to a different checkout or service")
        source = self.root / "services/control_daemon/app.py"
        desired = hashlib.sha256(source.read_bytes()).hexdigest()
        if health.get("source_sha256") != desired:
            return Issue("control-daemon", "The running daemon has not loaded the current source", "daemon-refresh")
        return None

    def package_issue(self, component: str, venv: str, modules: tuple[str, ...], action: str) -> Issue | None:
        if component == "control":
            expected = self.root / ".venvs/control/bin/python"
            python = Path(self.env.get("CONTROL_DAEMON_PYTHON") or expected)
            if Path(os.path.abspath(python)) != expected:
                return Issue(component, f"Control runtime points to another environment: {python}")
        else:
            python = Path(self.env.get(venv) or self.root / (".venvs/" + component)) / "bin/python"
        if not python.is_file():
            return Issue(component, f"Runtime interpreter is missing: {python}", action)
        if component == "base":
            candidates = (python.parent / "hf", python.parent / "huggingface-cli")
            if not any(path.is_file() and os.access(path, os.X_OK)
                       and self.command([str(path), "--help"], timeout=30).returncode == 0 for path in candidates):
                return Issue(component, "Hugging Face download CLI is missing or unusable in the base runtime", action)
        result = self.command([str(python), "-c", "; ".join("import " + module for module in modules)], timeout=30)
        if result.returncode:
            return Issue(component, f"Runtime imports failed: {(result.stderr or result.stdout).strip()}", action)
        recipe = (self.root / "services/control_daemon/requirements.txt" if component == "control"
                  else self.root / "configs/runtime" / (component + ".requirements.txt"))
        if not recipe.is_file():
            return Issue(component, f"Runtime requirements are missing: {recipe}")
        requirements = [line.strip() for line in recipe.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.lstrip().startswith("#")]
        names = []
        for requirement in requirements:
            match = re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
            if not match:
                return Issue(component, f"Invalid runtime requirement: {requirement}")
            names.append(match.group())
        metadata_code = (
            "import importlib.metadata as m,json,sys\n"
            "result={}\n"
            "for name in json.loads(sys.argv[1]):\n"
            " try: result[name]=m.version(name)\n"
            " except m.PackageNotFoundError: result[name]=None\n"
            "print(json.dumps(result))\n"
        )
        versions = self.command([str(python), "-c", metadata_code, json.dumps(names)], timeout=30)
        if versions.returncode:
            return Issue(component, f"Cannot inspect installed package versions: {versions.stderr.strip()}", action)
        verifier = Path(self.env.get("BASE_VENV") or self.root / ".venvs/base") / "bin/python"
        if not verifier.is_file():
            return Issue("prerequisites", "The base runtime is needed to verify package versions", "prerequisites")
        verify_code = (
            "import json,sys\n"
            "from packaging.requirements import Requirement\n"
            "versions=json.loads(sys.argv[1]); failures=[]\n"
            "for raw in json.loads(sys.argv[2]):\n"
            " req=Requirement(raw); found=versions.get(req.name)\n"
            " if found is None or not req.specifier.contains(found, prereleases=True):\n"
            "  failures.append(raw+' (installed: '+str(found)+')')\n"
            "print('\\n'.join(failures)); sys.exit(bool(failures))\n"
        )
        verified = self.command([str(verifier), "-c", verify_code, versions.stdout, json.dumps(requirements)], timeout=30)
        if verified.returncode:
            detail = (verified.stdout or verified.stderr).strip()
            if "No module named 'packaging'" in detail:
                return Issue("prerequisites", "The base runtime cannot verify package versions", "prerequisites")
            return Issue(component, f"Installed packages do not satisfy {recipe}: {detail}", action)
        return None

    def file_issue(self, component: str, path: Path, action: str) -> Issue | None:
        if not path.is_file() or path.stat().st_size == 0:
            return Issue(component, f"Required model file is missing or empty: {path}", action)
        return None

    def refresh_user_tools_path(self) -> None:
        """Use a freshly bootstrapped uv in this reconciliation process."""
        if shutil.which("uv", path=self.env.get("PATH")):
            return
        home = Path(self.env.get("HOME") or str(Path.home()))
        candidates = (home / ".local/bin", home / ".cargo/bin")
        paths = [str(path) for path in candidates if (path / "uv").is_file() and os.access(path / "uv", os.X_OK)]
        if paths:
            self.env["PATH"] = os.pathsep.join([*paths, self.env.get("PATH", "")])

    def cli_issue(self) -> Issue | None:
        for path in (self.root / "eliza-cli/main.py", self.root / "eliza-cli/requirements.txt"):
            if not path.is_file():
                return Issue("cli", f"CLI recipe file is missing: {path}")
        home = Path(self.env.get("HOME") or str(Path.home()))
        directory = Path(self.env.get("ELIZA_CLI_BIN_DIR") or home / ".local/bin").expanduser()
        launcher = directory / "eliza-cli"
        if launcher.is_symlink():
            return Issue("cli", f"Preserving a symlinked CLI launcher: {launcher}")
        if not launcher.exists():
            return Issue("cli", f"CLI launcher is missing: {launcher}", "cli-install")
        if not launcher.is_file() or not os.access(launcher, os.X_OK):
            return Issue("cli", f"Preserving an invalid or non-executable CLI launcher: {launcher}")
        contents = launcher.read_text(encoding="utf-8")
        if str(self.root / "eliza-cli/main.py") not in contents or str(self.root / "eliza-cli/requirements.txt") not in contents:
            return Issue("cli", f"CLI launcher belongs to another checkout or is unmanaged: {launcher}")
        return None

    def model_files(self, values: dict[str, str]) -> list[Path]:
        directory, filename = values["MODEL_DIR"], values["MODEL_FILE"]
        if not directory or not filename:
            raise ValueError("Model profile does not identify MODEL_DIR and MODEL_FILE")
        match = re.fullmatch(r"(.*)-00001-of-([0-9]{5})\.gguf", filename)
        if match:
            count = int(match.group(2))
            if not 1 <= count <= 1000:
                raise ValueError("Invalid GGUF shard count")
            files = [Path(directory) / f"{match.group(1)}-{index:05d}-of-{count:05d}.gguf"
                     for index in range(1, count + 1)]
        else:
            files = [Path(directory) / filename]
        if values.get("MMPROJ_PATH"):
            files.append(Path(values["MMPROJ_PATH"]))
        elif values.get("MMPROJ_FILE"):
            files.append(Path(directory) / values["MMPROJ_FILE"])
        return files

    def llama_issue(self) -> Issue | None:
        directory = Path(self.env.get("LLAMA_CPP_DIR") or "").expanduser()
        build = Path(self.env.get("LLAMA_CPP_BUILD_DIR") or directory / "build").expanduser()
        raw_binary = self.env.get("LLAMA_SERVER_BIN") or str(build / "bin/llama-server")
        binary = Path(shutil.which(raw_binary, path=self.env.get("PATH")) or raw_binary).expanduser()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return Issue("llamacpp", f"llama-server is missing or not executable: {binary}", "llamacpp")
        if not directory.is_dir():
            return Issue("llamacpp", f"llama.cpp checkout is missing: {directory}", "llamacpp")
        if binary.resolve() != (build / "bin/llama-server").resolve():
            return Issue("llamacpp", f"Serving binary {binary} differs from recipe build {build / 'bin/llama-server'}")
        revision = self.command(["git", "-C", str(directory), "rev-parse", "HEAD"], timeout=5)
        if revision.returncode or not re.fullmatch(r"[0-9a-f]{40}", revision.stdout.strip()):
            return Issue("llamacpp", f"Cannot inspect source revision: {(revision.stderr or revision.stdout).strip()}")
        version = self.command([str(binary), "--version"], timeout=10)
        if version.returncode or revision.stdout.strip()[:7] not in (version.stdout + version.stderr):
            output = (version.stdout + version.stderr).strip() or "no version output"
            return Issue("llamacpp", f"llama-server does not match source revision {revision.stdout.strip()} "
                         f"(reported: {output})", "llamacpp")
        return None

    def static_issues(self) -> list[Issue]:
        issues = []
        print("[check] Host prerequisites and managed control", flush=True)
        if not self.env.get("ELIZA_HOST_CLASS") and not self.host_path.exists():
            issues.append(Issue("host", "No checked-in host recipe was detected; set ELIZA_HOST to spark or desktop"))
        for tool in ("git", "curl", "tmux", "uv"):
            if not shutil.which(tool, path=self.env.get("PATH")):
                issues.append(Issue("prerequisites", f"Missing command: {tool}", "prerequisites"))
        issue = self.package_issue("base", "BASE_VENV", ("huggingface_hub", "openai", "websockets"), "prerequisites")
        if issue:
            issues.append(issue)
        issue = self.cli_issue()
        if issue:
            issues.append(issue)
        for issue in (self.control_issue(), self.daemon_issue()):
            if issue:
                issues.append(issue)
        if self.training_required and self.host_path.is_file():
            issue = self.package_issue("control", "CONTROL_VENV", ("fastapi", "uvicorn", "psutil"), "control-runtime")
            if issue:
                issues.append(issue)
        checked_llama = False
        for entry in self.services:
            name, profile = entry["name"], entry["profile"]
            print(f"[check] {name} runtime and model files ({profile})", flush=True)
            try:
                values = self.profile(entry)
                backend = values["BACKEND"]
                if name == "stt":
                    if backend != "faster-whisper":
                        issues.append(Issue(name, f"Unsupported STT backend: {backend}"))
                        continue
                    issue = self.package_issue("stt", "STT_VENV", ("fastapi", "uvicorn", "multipart", "faster_whisper"),
                                               "install:" + name)
                    if issue:
                        issues.append(issue)
                    directory = values["MODEL_DIR"]
                    if not directory:
                        issues.append(Issue(name, "STT profile does not identify MODEL_DIR"))
                    else:
                        for filename in ("model.bin", "config.json", "tokenizer.json"):
                            issue = self.file_issue(name, Path(directory) / filename, "install:" + name)
                            if issue:
                                issues.append(issue)
                elif name == "tts":
                    if backend != "piper":
                        issues.append(Issue(name, f"Unsupported TTS backend: {backend}"))
                        continue
                    issue = self.package_issue("tts", "TTS_VENV", ("fastapi", "uvicorn", "piper"), "install:" + name)
                    if issue:
                        issues.append(issue)
                    for key in ("PIPER_VOICE_PATH", "PIPER_CONFIG_PATH"):
                        if not values[key]:
                            issues.append(Issue(name, f"TTS profile does not identify {key}"))
                        else:
                            issue = self.file_issue(name, Path(values[key]), "install:" + name)
                            if issue:
                                issues.append(issue)
                elif name == "vocode-bridge":
                    issue = self.package_issue("vocode", "VOCODE_VENV", ("fastapi", "uvicorn", "websockets", "vocode"),
                                               "install:" + name)
                    if issue:
                        issues.append(issue)
                else:
                    if backend != "llamacpp":
                        issues.append(Issue(name, f"Recipe reconciliation does not yet support backend {backend!r}"))
                        continue
                    if values["LLAMA_RUNTIME"]:
                        issues.append(Issue(name, f"Recipe reconciliation does not yet support the pinned runtime {values['LLAMA_RUNTIME']!r}"))
                        continue
                    if not checked_llama:
                        issue = self.llama_issue()
                        if issue:
                            issues.append(issue)
                        checked_llama = True
                    for path in self.model_files(values):
                        issue = self.file_issue(name, path, "download:" + name)
                        if issue:
                            issues.append(issue)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                issues.append(Issue(name, str(exc)))
        if self.training_required and self.host_path.is_file() and self.env.get("MODELS_BUCKET"):
            try:
                host = json.loads(self.host_path.read_text(encoding="utf-8"))
                user = host["job_user"]
                llama = Path(self.env.get("LLAMA_CPP_DIR") or "").expanduser().resolve()
                build = Path(self.env.get("LLAMA_CPP_BUILD_DIR") or llama / "build").expanduser().resolve()
                access_error = worker_export_access(llama, user)
                if build != llama / "build":
                    issues.append(Issue("model-export", f"Export requires {llama / 'build'}, not {build}"))
                elif access_error:
                    action = "llamacpp" if "EXPORT_ACCESS:" in access_error else ""
                    issues.append(Issue("model-export", access_error, action))
                else:
                    revision, error = worker_git_revision(llama, user)
                    if error:
                        action = "llamacpp" if "dubious ownership" in error else ""
                        issues.append(Issue("model-export", error, action))
                    else:
                        owner = self.command(["git", "-C", str(llama), "rev-parse", "HEAD"], timeout=5)
                        if owner.returncode or owner.stdout.strip() != revision:
                            issues.append(Issue("model-export", "Slurm worker and operator see different Git revisions"))
            except (OSError, ValueError, KeyError) as exc:
                issues.append(Issue("model-export", f"Cannot inspect export runtime: {exc}"))
        return issues

    def live_issues(self, state: dict) -> list[Issue]:
        phase = state["phase"]
        if phase == "training":
            result = self.command([str(self.root / "scripts/environment"), "advertise"], timeout=30)
            if result.returncode:
                return [Issue("training", f"Cannot inspect scheduler: {result.stderr.strip()}")]
            try:
                advertised = json.loads(result.stdout)
            except ValueError as exc:
                return [Issue("training", f"Invalid scheduler advertisement: {exc}")]
            issues = []
            if not advertised.get("ready"):
                issues.append(Issue("training", f"Scheduler is not ready: {advertised.get('error') or 'unknown'}"))
            export = advertised.get("model_export") or {}
            if export.get("models_bucket") and not export.get("llama_cpp_worker_ready"):
                issues.append(Issue("model-export", "; ".join((export.get("llama_cpp_worker") or {}).get("blockers")
                                                               or ["Worker readiness was not verified"])) )
            return issues
        if phase.startswith("switching_"):
            return [Issue("environment", f"Transition is incomplete: {phase}")]
        issues = []
        if phase == "failed":
            issues.append(Issue("environment", state.get("error") or "Previous mode transition failed",
                                "restore" if state.get("target") == "inference" else ""))
        runtime_path = Path(self.env.get("RUNTIME_STATE_FILE") or self.root / ".runtime/service_profiles.json")
        try:
            profiles = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {}
            if not isinstance(profiles, dict):
                raise ValueError("runtime profile state is not an object")
        except (OSError, ValueError) as exc:
            return issues + [Issue("runtime-state", f"Cannot inspect recorded profiles: {exc}")]
        for entry in self.services:
            name, profile = entry["name"], entry["profile"]
            session = name if name.startswith("eliza-") else "eliza-" + name
            live = self.command(["tmux", "has-session", "-t", "=" + session], timeout=5)
            if live.returncode:
                issues.append(Issue(name, f"Recipe service is not running: {profile}",
                                    "start" if phase == "inference" else ""))
                continue
            if profiles.get(name) != profile:
                issues.append(Issue(name, f"Running profile {profiles.get(name)!r} differs from recipe {profile!r}"))
                continue
            recipe_issue = self.service_recipe_issue(entry)
            if recipe_issue:
                issues.append(recipe_issue)
            source_issue = self.service_source_issue(entry)
            if source_issue:
                issues.append(source_issue)
            print(f"[check] {name} readiness ({profile})", flush=True)
            result = self.command([str(self.root / "scripts/smoke-test"), name, "--profile", profile], timeout=180)
            if result.returncode:
                issues.append(Issue(name, f"Readiness failed: {(result.stderr or result.stdout).strip()}"))
        return issues

    def service_recipe_issue(self, entry: dict) -> Issue | None:
        name, profile = entry["name"], entry["profile"]
        try:
            recorded = load_service_recipes(self.recipe_state_path).get(name)
            expected = service_fingerprint(self.root, name, profile, env=self.env)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return Issue(name, f"Cannot inspect the running service recipe: {exc}")
        if not recorded or recorded.get("profile") != profile or recorded.get("fingerprint") != expected:
            return Issue(name, "The running service was not started with the current recipe", "refresh:" + name)
        return None

    def service_source_issue(self, entry: dict) -> Issue | None:
        name = entry["name"]
        if name not in SERVICE_SOURCES:
            return None
        try:
            values = self.profile(entry)
            port = int(values["PORT"])
            if not 1 <= port <= 65535:
                raise ValueError("invalid service port")
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                health = json.load(response)
            if not isinstance(health, dict):
                raise ValueError("invalid service health response")
            desired = hashlib.sha256((self.root / SERVICE_SOURCES[name]).read_bytes()).hexdigest()
            if health.get("source_sha256") != desired:
                return Issue(name, "The running service has not loaded the current source", "refresh:" + name)
        except (OSError, URLError, ValueError, json.JSONDecodeError) as exc:
            return Issue(name, f"Cannot inspect service source: {exc}")
        return None

    def apply(self) -> int:
        state = self.state()
        phase = state["phase"]
        print(f"[reconcile] Inspecting {self.config} | mode: {phase}", flush=True)
        if phase.startswith("switching_"):
            print(f"Cannot reconcile during an incomplete transition: {phase}", file=sys.stderr)
            return 1
        issues = self.static_issues()
        for entry in self.services:
            print(f"[recipe] {entry['name']}: {entry['profile']}", flush=True)
        for issue in issues:
            suffix = f" | repair: {issue.action}" if issue.action else " | requires attention"
            print(f"[check] {issue.component}: {issue.detail}{suffix}", flush=True)
        blockers = [issue for issue in issues if not issue.action and issue.component in {
            "host", "control", "control-daemon"}]
        if blockers:
            for issue in blockers:
                print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
            return 1
        actions = {issue.action for issue in issues if issue.action}
        installed_control = False
        # The helper refresh is lock-protected and never rewrites Slurm capacity,
        # URL, scheduler state, or the inference restore snapshot.
        if "control-refresh" in actions:
            if not self.execute(["setup", "control", "--refresh"]):
                return 1
        elif "control-install" in actions or "control-upgrade" in actions:
            if phase != "inference":
                print("A fresh control installation requires inference mode; existing state was preserved.", file=sys.stderr)
                return 1
            if not self.execute(["setup", "control"]):
                return 1
            installed_control = True
        issues = self.static_issues()
        blockers = [issue for issue in issues if not issue.action and issue.component in {
            "host", "control", "control-daemon"}]
        if blockers:
            for issue in blockers:
                print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
            return 1
        actions = {issue.action for issue in issues if issue.action}
        if "control-upgrade" in actions and not installed_control:
            if phase != "inference":
                print("A Slurm upgrade requires inference mode; existing state was preserved.", file=sys.stderr)
                return 1
            if not self.execute(["setup", "control"]):
                return 1
            issues = self.static_issues()
            blockers = [issue for issue in issues if not issue.action and issue.component in {
                "host", "control", "control-daemon"}]
            if blockers:
                for issue in blockers:
                    print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
                return 1
            actions = {issue.action for issue in issues if issue.action}
        if "daemon-refresh" in actions and not {"control-runtime", "prerequisites"}.intersection(actions):
            if not self.execute(["environment", "refresh-control"]):
                return 1
            deadline = time.monotonic() + 30
            while True:
                issue = self.daemon_issue()
                if issue is None:
                    break
                if not issue.action or time.monotonic() >= deadline:
                    print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
                    return 1
                time.sleep(1)
        with self.lock():
            return self.apply_locked()

    def apply_locked(self) -> int:
        # Re-read state after taking the same lock as mode changes and starts;
        # nested lifecycle commands inherit this lock instead of racing it.
        state = self.state()
        phase = state["phase"]
        if phase.startswith("switching_"):
            print(f"Cannot reconcile during an incomplete transition: {phase}", file=sys.stderr)
            return 1
        issues = self.static_issues()
        unresolved = [issue for issue in issues if (not issue.action and issue.component != "cli") or issue.action in {
            "control-install", "control-upgrade", "control-refresh"}]
        if unresolved:
            for issue in unresolved:
                print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
            return 1
        actions = {issue.action for issue in issues if issue.action}
        if phase == "training":
            print("Training mode is active; inference packages and services are left untouched.")
            return self.report()
        if "prerequisites" in actions:
            if not self.execute(["setup", "prerequisites"]):
                return 1
            self.refresh_user_tools_path()
            issues = self.static_issues()
            blocked = [issue for issue in issues if (not issue.action and issue.component != "cli") or issue.action in {
                "prerequisites", "control-install", "control-upgrade", "control-refresh"}]
            if blocked:
                for issue in blocked:
                    print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
                return 1
            actions = {issue.action for issue in issues if issue.action}
        if "cli-install" in actions:
            command = [str(self.root / "install-cli"), "--no-completion"]
            print("[reconcile] " + shlex.join(command), flush=True)
            result = self.command(command, capture=False, timeout=7200)
            if result.returncode:
                print(f"[failed] CLI setup exited {result.returncode}: {result.stderr or ''}", file=sys.stderr)
                return 1
        control_command = ("refresh-control-runtime" if "control-runtime" in actions else
                           "refresh-control" if "daemon-refresh" in actions else None)
        if control_command:
            if not self.execute(["environment", control_command]):
                return 1
            deadline = time.monotonic() + 30
            while True:
                issue = self.daemon_issue()
                if issue is None:
                    break
                if not issue.action or time.monotonic() >= deadline:
                    print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
                    return 1
                time.sleep(1)
            issues = self.static_issues()
            blocked = [issue for issue in issues if (not issue.action and issue.component != "cli") or issue.action in {
                "prerequisites", "control-install", "control-upgrade", "control-refresh",
                "daemon-refresh", "control-runtime"}]
            if blocked:
                for issue in blocked:
                    print(f"[blocked] {issue.component}: {issue.detail}", file=sys.stderr)
                return 1
            actions = {issue.action for issue in issues if issue.action}
        repaired = set()
        for entry in self.services:
            name, profile = entry["name"], entry["profile"]
            if "install:" + name in actions:
                target = "vocode" if name == "vocode-bridge" else name
                args = ["setup", target] + ([] if target == "vocode" else ["--profile", profile])
                if not self.execute(args):
                    return 1
                repaired.add(name)
        # Restore can start saved models immediately after the rebuild; make
        # their recipe files available before entering that transition.
        for entry in self.services:
            name = entry["name"]
            if "download:" + name in actions:
                if not self.execute(["download-models", name, "--profile", entry["profile"]]):
                    return 1
        if "llamacpp" in actions:
            # The lifecycle controller locks the host, pauses its saved inference
            # services, rebuilds, and restores the exact snapshot afterward.
            args = ["environment", "rebuild-llamacpp"]
            if self.training_required:
                args.append("--shared")
            if not self.execute(args):
                return 1
            if self.training_required:
                shared = Path(self.env.get("ELIZA_SHARED_DIR") or "/opt/eliza") / "llama.cpp"
                self.env.update(LLAMA_CPP_DIR=str(shared), LLAMA_CPP_BUILD_DIR=str(shared / "build"),
                                LLAMA_SERVER_BIN=str(shared / "build/bin/llama-server"))
            state = self.state()
            phase = state["phase"]
        if phase == "failed" and state.get("target") == "inference":
            self.execute(["environment", "inference"])
        elif phase == "inference":
            self.execute(["start-stack", "--config", str(self.config)])
        if self.state()["phase"] == "inference":
            for entry in self.services:
                name = entry["name"]
                session = name if name.startswith("eliza-") else "eliza-" + name
                if self.command(["tmux", "has-session", "-t", "=" + session], timeout=5).returncode:
                    continue
                issue = self.service_source_issue(entry)
                recipe_issue = self.service_recipe_issue(entry)
                if (name in repaired or (issue and issue.action == "refresh:" + name)
                        or (recipe_issue and recipe_issue.action == "refresh:" + name)):
                    if not self.execute(["environment", "refresh-service", name, "--profile", entry["profile"]]):
                        break
        return self.report()

    def execute(self, args: list[str]) -> bool:
        command = [str(self.root / "scripts" / args[0]), *args[1:]]
        print("[reconcile] " + shlex.join(command), flush=True)
        result = self.command(command, capture=False, timeout=7200)
        if result.returncode:
            print(f"[failed] {args[0]} exited {result.returncode}: {result.stderr or ''}", file=sys.stderr)
            return False
        return True

    def report(self) -> int:
        state = self.state()
        print(f"Host recipe: {self.config} | mode: {state['phase']}", flush=True)
        revision = self.command(["git", "-C", str(self.root), "rev-parse", "HEAD"], timeout=5)
        changed = self.command(["git", "-C", str(self.root), "status", "--porcelain", "--untracked-files=no"], timeout=10)
        if not revision.returncode and revision.stdout.strip():
            suffix = " (tracked source changes present)" if not changed.returncode and changed.stdout.strip() else ""
            print(f"  Repository revision: {revision.stdout.strip()}{suffix}")
        for entry in self.services:
            print(f"  {entry['name']}: {entry['profile']}")
        if self.host_path.is_file():
            host = json.loads(self.host_path.read_text(encoding="utf-8"))
            if isinstance(host, dict) and isinstance(host.get("partitions"), list):
                training = next((part for part in host["partitions"]
                                 if isinstance(part, dict) and part.get("name") == "training"), {})
                print(f"  Slurm: {safe_endpoint(host.get('rest_url', ''))} | training memory: {training.get('memory_mb', 'unknown')} MiB")
        for name, variable, packages in (
            ("STT", "STT_VENV", ("faster-whisper", "ctranslate2", "av")),
            ("TTS", "TTS_VENV", ("piper-tts",)),
            ("Vocode", "VOCODE_VENV", ("vocode",)),
        ):
            python = Path(self.env.get(variable) or self.root / ".venvs" / name.lower()) / "bin/python"
            if python.is_file():
                code = ("import importlib.metadata as m; "
                        "print(', '.join(p+'='+m.version(p) for p in " + repr(packages) + "))")
                result = self.command([str(python), "-c", code], timeout=15)
                if result.returncode == 0:
                    print(f"  {name} installed: {result.stdout.strip()}")
        print("[info] Installer version ranges and unpinned model sources are not a byte-for-byte lockfile.")
        if not self.env.get("MODELS_BUCKET") and self.training_required:
            print("[info] Model export is not configured; inference and training do not require a models bucket.")
        cli_dir = Path(self.env.get("ELIZA_CLI_BIN_DIR") or
                       Path(self.env.get("HOME") or str(Path.home())) / ".local/bin").expanduser()
        if str(cli_dir) not in os.get_exec_path(self.env):
            print(f"[info] CLI launcher directory is not on this shell's PATH: {cli_dir}")
        print("[check] Verifying installed components and live services", flush=True)
        issues = self.static_issues() + self.live_issues(state)
        for issue in issues:
            print(f"[needs attention] {issue.component}: {issue.detail}")
        if not issues:
            print("[ok] The selected host recipe is ready for its current mode.")
        return 1 if issues else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./scripts/setup reconcile", description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help="Inspect the recipe and running mode without installing")
    args = parser.parse_args(argv)
    try:
        recipe = HostRecipe(args.root, dict(os.environ))
        return recipe.report() if args.check else recipe.apply()
    except (OSError, ValueError, TypeError, RuntimeError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        print(f"Host recipe error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
