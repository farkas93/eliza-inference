import hashlib
import io
import json
import os
import pwd
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import packaging

from scripts.lib.host_recipe import HostRecipe, Issue, PLUGINS, SLURM_SHA, VERSION, load_recipe, safe_endpoint
from scripts.lib.service_recipe_state import record as record_service_recipe


@pytest.fixture
def machine(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    profiles = root / "configs/profiles"
    (profiles / "stt").mkdir(parents=True)
    (profiles / "tts").mkdir()
    (root / "configs/runtime").mkdir()
    source = Path(__file__).resolve().parents[1]
    for requirement in (source / "configs/runtime").glob("*.requirements.txt"):
        shutil.copy2(requirement, root / "configs/runtime" / requirement.name)
    (root / "scripts/lib").mkdir(parents=True)
    (root / "services/control_daemon").mkdir(parents=True)
    shutil.copy2(source / "services/control_daemon/requirements.txt",
                 root / "services/control_daemon/requirements.txt")
    (root / "scripts/lib/slurm_admin.py").write_text("new helper")
    (root / "services/control_daemon/app.py").write_text("new daemon")
    (root / "eliza-cli").mkdir()
    (root / "eliza-cli/main.py").write_text("# CLI")
    (root / "eliza-cli/requirements.txt").write_text("# requirements")
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir()
    launcher = cli_dir / "eliza-cli"
    launcher.write_text(f'#!/bin/sh\n# {root / "eliza-cli/main.py"}\n# {root / "eliza-cli/requirements.txt"}\n')
    launcher.chmod(0o755)
    (root / "configs/stack.toml").write_text('''
[[services]]
name = "stt"
profile = "stt/test"
[[services]]
name = "tts"
profile = "tts/test"
''')
    (profiles / "stt/test.env").write_text(
        'SERVICE_NAME="stt"\nBACKEND="faster-whisper"\nMODEL_DIR="$MODEL_HOME/stt"\n')
    (profiles / "tts/test.env").write_text(
        'SERVICE_NAME="tts"\nBACKEND="piper"\nPIPER_VOICE_PATH="$MODEL_HOME/voice.onnx"\n'
        'PIPER_CONFIG_PATH="$MODEL_HOME/voice.json"\n')
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "packaging").symlink_to(Path(packaging.__file__).parent, target_is_directory=True)
    for name in ("huggingface_hub", "openai", "websockets", "fastapi", "uvicorn",
                 "multipart", "faster_whisper", "piper", "psutil"):
        (modules / f"{name}.py").write_text("")
    for name, version in {"huggingface_hub": "1.0.0", "openai": "2.0.0", "packaging": "24.0",
                          "websockets": "13.0", "fastapi": "0.120.0", "uvicorn": "0.35.0",
                          "python_multipart": "0.0.20", "faster_whisper": "1.1.1", "av": "18.1.0",
                          "piper_tts": "1.4.2", "psutil": "7.0.0"}.items():
        metadata = modules / f"{name}-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    env = dict(os.environ, ELIZA_STACK_CONFIG="configs/stack.toml", ELIZA_HOST_CLASS="desktop-24gb",
               MODEL_HOME=str(tmp_path / "models"), PYTHONPATH=str(modules),
               ELIZA_ENVIRONMENT_STATE=str(tmp_path / "environment.json"),
               RUNTIME_STATE_FILE=str(tmp_path / "profiles.json"), ELIZA_TRAINING_ENABLED="false",
               ELIZA_CLI_BIN_DIR=str(cli_dir))
    for name in ("BASE_VENV", "STT_VENV", "TTS_VENV"):
        venv = tmp_path / name
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/python").symlink_to(sys.executable)
        env[name] = str(venv)
    hf = Path(env["BASE_VENV"]) / "bin/hf"
    hf.write_text("#!/bin/sh\nexit 0\n")
    hf.chmod(0o755)
    control_python = root / ".venvs/control/bin/python"
    control_python.parent.mkdir(parents=True)
    control_python.symlink_to(sys.executable)
    env["CONTROL_DAEMON_PYTHON"] = str(control_python)
    models = Path(env["MODEL_HOME"])
    (models / "stt").mkdir(parents=True)
    for path in (models / "stt/model.bin", models / "stt/config.json", models / "stt/tokenizer.json",
                 models / "voice.onnx", models / "voice.json"):
        path.write_text("fixture")
    state = Path(env["ELIZA_ENVIRONMENT_STATE"])
    state.write_text(json.dumps({"version": 1, "phase": "inference", "restore": []}))
    runtime = Path(env["RUNTIME_STATE_FILE"])
    runtime.write_text(json.dumps({"stt": "stt/test", "tts": "tts/test"}))
    monkeypatch.setattr("scripts.lib.host_recipe.shutil.which",
                        lambda name, **kw: "/bin/tool" if name in {"git", "curl", "tmux", "uv"}
                        else name if Path(name).is_file() else None)
    recipe = HostRecipe(root, env, host_path=tmp_path / "host.json", helper_path=tmp_path / "helper")
    original_command = recipe.command

    def command(args, **kwargs):
        if args[0] == "tmux":
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0].endswith("scripts/smoke-test"):
            return subprocess.CompletedProcess(args, 0, "ok", "")
        if args[0].endswith("scripts/environment") and args[1] == "advertise":
            return subprocess.CompletedProcess(args, 0, '{"ready": true, "model_export": {}}', "")
        return original_command(args, **kwargs)

    monkeypatch.setattr(recipe, "command", command)
    monkeypatch.setattr(recipe, "service_source_issue", lambda entry: None)
    monkeypatch.setattr(recipe, "service_recipe_issue", lambda entry: None)
    return recipe, state, models


def test_recipe_uses_enabled_stack_profiles_and_rejects_duplicate_services(machine):
    recipe, _, _ = machine
    assert [(entry["name"], entry["profile"]) for entry in recipe.services] == [
        ("stt", "stt/test"), ("tts", "tts/test")]
    with recipe.config.open("a") as handle:
        handle.write('\n[[services]]\nname="stt"\nprofile="stt/test"\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_recipe(recipe.root, recipe.config)


def test_report_redacts_endpoint_credentials_and_query():
    assert safe_endpoint("https://user:secret@dgx.example:6820/api?token=secret") == "https://dgx.example:6820"


def test_cli_reconciliation_detects_missing_and_preserves_unmanaged_launcher(machine):
    recipe, _, _ = machine
    launcher = Path(recipe.env["ELIZA_CLI_BIN_DIR"]) / "eliza-cli"
    launcher.unlink()
    assert recipe.cli_issue().action == "cli-install"
    launcher.write_text("#!/bin/sh\n# user launcher\n")
    launcher.chmod(0o755)
    issue = recipe.cli_issue()
    assert issue.action == ""
    assert "unmanaged" in issue.detail
    assert launcher.read_text() == "#!/bin/sh\n# user launcher\n"


def test_unmanaged_cli_does_not_prevent_restoring_inference(machine, monkeypatch):
    recipe, state, _ = machine
    launcher = Path(recipe.env["ELIZA_CLI_BIN_DIR"]) / "eliza-cli"
    launcher.write_text("#!/bin/sh\n# user launcher\n")
    state.write_text(json.dumps({"version": 1, "phase": "failed", "target": "inference", "restore": []}))
    calls = []

    def execute(args):
        calls.append(args)
        if args == ["environment", "inference"]:
            state.write_text(json.dumps({"version": 1, "phase": "inference", "restore": []}))
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 1  # CLI drift is still reported, not hidden.
    assert calls == [["environment", "inference"]]
    assert launcher.read_text() == "#!/bin/sh\n# user launcher\n"


def test_ready_recipe_has_no_issues_and_does_not_reinstall(machine, monkeypatch):
    recipe, _, _ = machine
    calls = []
    monkeypatch.setattr(recipe, "execute", lambda args: calls.append(args) or True)
    assert recipe.report() == 0
    assert recipe.apply() == 0
    assert calls == [["start-stack", "--config", str(recipe.config)]]


def test_source_drift_reloads_only_the_outdated_service(machine, monkeypatch):
    recipe, _, _ = machine
    refreshed = []
    monkeypatch.setattr(recipe, "service_source_issue", lambda entry:
                        Issue("stt", "stale", "refresh:stt")
                        if entry["name"] == "stt" and not refreshed else None)
    calls = []

    def execute(args):
        calls.append(args)
        if args[:2] == ["environment", "refresh-service"]:
            refreshed.append(args[2])
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls == [["start-stack", "--config", str(recipe.config)],
                     ["environment", "refresh-service", "stt", "--profile", "stt/test"]]


def test_missing_model_is_repaired_then_failed_restore_resumes(machine, monkeypatch):
    recipe, state, models = machine
    (models / "stt/model.bin").unlink()
    state.write_text(json.dumps({"version": 1, "phase": "failed", "target": "inference", "restore": []}))
    calls = []

    def execute(args):
        calls.append(args)
        if args[:2] == ["setup", "stt"]:
            (models / "stt/model.bin").write_text("repaired")
        if args == ["environment", "inference"]:
            state.write_text(json.dumps({"version": 1, "phase": "inference", "restore": []}))
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls == [["setup", "stt", "--profile", "stt/test"], ["environment", "inference"],
                     ["environment", "refresh-service", "stt", "--profile", "stt/test"]]
    assert (models / "stt/model.bin").read_text() == "repaired"


def test_incompatible_stt_version_is_reported_against_recipe(machine):
    recipe, _, _ = machine
    metadata = Path(recipe.env["PYTHONPATH"]) / "faster_whisper-1.1.1.dist-info/METADATA"
    metadata.write_text("Metadata-Version: 2.1\nName: faster_whisper\nVersion: 1.0.0\n")
    issues = recipe.static_issues()
    assert any(issue.component == "stt" and issue.action == "install:stt"
               and "faster-whisper>=1.1.1" in issue.detail for issue in issues)


def test_pyav_19_is_detected_and_repaired_before_failed_restore(machine, monkeypatch):
    recipe, state, _ = machine
    metadata = Path(recipe.env["PYTHONPATH"]) / "av-18.1.0.dist-info/METADATA"
    metadata.write_text("Metadata-Version: 2.1\nName: av\nVersion: 19.0.0\n")
    state.write_text(json.dumps({"version": 1, "phase": "failed", "target": "inference", "restore": []}))
    issue = next(issue for issue in recipe.static_issues() if issue.component == "stt")
    assert issue.action == "install:stt"
    assert "av>=11,<19 (installed: 19.0.0)" in issue.detail
    calls = []

    def execute(args):
        calls.append(args)
        if args[:2] == ["setup", "stt"]:
            metadata.write_text("Metadata-Version: 2.1\nName: av\nVersion: 18.1.0\n")
        if args == ["environment", "inference"]:
            state.write_text(json.dumps({"version": 1, "phase": "inference", "restore": []}))
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls[:2] == [["setup", "stt", "--profile", "stt/test"], ["environment", "inference"]]


def test_broken_hugging_face_cli_is_not_treated_as_ready(machine):
    recipe, _, _ = machine
    hf = Path(recipe.env["BASE_VENV"]) / "bin/hf"
    hf.write_text("#!/bin/sh\nexit 1\n")
    issue = recipe.package_issue("base", "BASE_VENV", ("huggingface_hub", "openai", "websockets"), "prerequisites")
    assert issue.action == "prerequisites"
    assert "missing or unusable" in issue.detail


def test_reconcile_can_use_a_newly_bootstrapped_uv_without_a_new_shell(machine, tmp_path, monkeypatch):
    recipe, _, _ = machine
    home = tmp_path / "new-home"
    uv = home / ".local/bin/uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("#!/bin/sh\nexit 0\n")
    uv.chmod(0o755)
    recipe.env.update(HOME=str(home), PATH="/usr/bin:/bin")
    monkeypatch.setattr("scripts.lib.host_recipe.shutil.which", lambda name, **kwargs: None)
    recipe.refresh_user_tools_path()
    assert recipe.env["PATH"].split(os.pathsep)[0] == str(uv.parent)


def test_training_mode_does_not_install_or_start_inference(machine, monkeypatch, capsys):
    recipe, state, models = machine
    (models / "stt/model.bin").unlink()
    state.write_text(json.dumps({"version": 1, "phase": "training", "restore": []}))
    calls = []
    monkeypatch.setattr(recipe, "execute", lambda args: calls.append(args) or True)
    assert recipe.apply() == 1
    assert calls == []
    assert "Training mode is active" in capsys.readouterr().out


def test_reconciliation_holds_the_same_lock_as_mode_transitions(machine):
    recipe, state, _ = machine
    module = Path(__file__).resolve().parents[1] / "scripts/lib/environment.py"
    with recipe.lock():
        result = subprocess.run([sys.executable, str(module), "guard-start", "--", "never-run"],
                                env={**os.environ, "ELIZA_ENVIRONMENT_STATE": str(state)},
                                capture_output=True, text=True, timeout=10)
    assert result.returncode == 3
    assert "Another host environment operation" in result.stderr


def test_reconciler_passes_its_lock_through_environment_entrypoint(machine, tmp_path):
    recipe, state, _ = machine
    source = Path(__file__).resolve().parents[1]
    for relative in ("scripts/environment", "scripts/lib/common.sh", "scripts/lib/environment.py",
                     "scripts/lib/runtime_state.py", "scripts/lib/slurm_access.py", "scripts/lib/slurm_admin.py"):
        shutil.copy2(source / relative, recipe.root / relative)
    tools = tmp_path / "lock-tools"
    tools.mkdir()
    systemctl = tools / "systemctl"
    systemctl.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$SYSTEMCTL_LOG"\n')
    systemctl.chmod(0o755)
    recipe.env.update(PATH=str(tools) + os.pathsep + os.environ["PATH"],
                      SYSTEMCTL_LOG=str(tmp_path / "systemctl.log"), ELIZA_HOST="unit-test",
                      ELIZA_SLURM_HOST_CONFIG=str(recipe.host_path))
    with recipe.lock():
        result = recipe.command([str(recipe.root / "scripts/environment"), "refresh-control"], timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["phase"] == "inference"
    assert (tmp_path / "systemctl.log").read_text().strip() == "--user restart eliza-control-daemon.service"
    assert json.loads(state.read_text())["phase"] == "inference"


def test_reconciler_keeps_lock_through_control_runtime_refresh(machine, tmp_path):
    recipe, state, _ = machine
    source = Path(__file__).resolve().parents[1]
    for relative in ("scripts/environment", "scripts/lib/common.sh", "scripts/lib/environment.py",
                     "scripts/lib/runtime_state.py", "scripts/lib/slurm_access.py", "scripts/lib/slurm_admin.py"):
        shutil.copy2(source / relative, recipe.root / relative)
    suite = recipe.root / "scripts/installation-suite"
    suite.mkdir()
    installer = suite / "install-control-daemon"
    installer.write_text('''#!/bin/bash
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
"$BASE_VENV/bin/python" "$root/scripts/lib/environment.py" lock-owned
printf '%s\\n' "$*" > "$RUNTIME_LOG"
''')
    installer.chmod(0o755)
    tools = tmp_path / "runtime-tools"
    tools.mkdir()
    systemctl = tools / "systemctl"
    systemctl.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$SYSTEMCTL_LOG"\n')
    systemctl.chmod(0o755)
    recipe.env.update(PATH=str(tools) + os.pathsep + os.environ["PATH"], ELIZA_HOST="unit-test",
                      SYSTEMCTL_LOG=str(tmp_path / "systemctl.log"), RUNTIME_LOG=str(tmp_path / "runtime.log"),
                      ELIZA_SLURM_HOST_CONFIG=str(recipe.host_path))
    with recipe.lock():
        result = recipe.command([str(recipe.root / "scripts/environment"), "refresh-control-runtime"], timeout=10)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "runtime.log").read_text().strip() == "--runtime-only"
    assert (tmp_path / "systemctl.log").read_text().splitlines() == [
        "--user stop eliza-control-daemon.service", "--user start eliza-control-daemon.service"]
    assert json.loads(state.read_text())["phase"] == "inference"


def test_check_reports_real_stt_failure_and_profile_drift(machine, monkeypatch, capsys):
    recipe, _, _ = machine
    Path(recipe.env["RUNTIME_STATE_FILE"]).write_text(json.dumps({"stt": "stt/test", "tts": "tts/other"}))
    original = recipe.command

    def command(args, **kwargs):
        if args[0].endswith("scripts/smoke-test") and args[1] == "stt":
            return subprocess.CompletedProcess(args, 1, "", 'HTTP 500: {"detail":"model cannot load"}')
        return original(args, **kwargs)

    monkeypatch.setattr(recipe, "command", command)
    assert recipe.report() == 1
    output = capsys.readouterr().out
    assert "model cannot load" in output
    assert "differs from recipe" in output


def control_fixture(recipe, state, tmp_path, monkeypatch):
    host_path = tmp_path / "host.json"
    helper = tmp_path / "eliza-slurm-admin"
    slurm = tmp_path / VERSION
    (slurm / "sbin").mkdir(parents=True)
    (slurm / "bin").mkdir()
    (slurm / "lib/slurm").mkdir(parents=True)
    (slurm / ".eliza-complete").write_text(SLURM_SHA + "\n")
    for name in ("slurmd", "slurmctld", "slurmrestd"):
        executable = slurm / "sbin" / name
        executable.write_text(f"#!/bin/sh\nprintf 'slurm {VERSION}\\n'\n")
        executable.chmod(0o755)
    commands = ("scontrol", "sinfo", "squeue", "sbatch", "srun", "scancel")
    for name in commands:
        executable = slurm / "bin" / name
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    for name in PLUGINS:
        (slurm / "lib/slurm" / (name + ".so")).write_bytes(b"plugin")
    previous_which = shutil.which
    monkeypatch.setattr("scripts.lib.host_recipe.shutil.which", lambda name, **kw:
                        str(slurm / "bin" / name) if name in commands else previous_which(name, **kw))
    slurm_config = tmp_path / "slurm.conf"
    slurm_config.write_text("NodeName=dgx CPUs=20 RealMemory=112091 Gres=gpu:1\n")
    host_data = {"rest_url": "http://custom:6820", "job_user": "eliza-slurm",
                 "control_user": pwd.getpwuid(os.getuid()).pw_name,
                 "slurm_prefix": str(slurm), "state": str(state), "node": "dgx",
                 "partitions": [{"name": "training", "memory_mb": 112091}]}
    host_path.write_text(json.dumps(host_data))
    helper.write_text("old helper")
    recipe.host_path, recipe.helper_path, recipe.training_required = host_path, helper, True
    recipe.slurm_config_path = slurm_config
    return host_path, helper, host_data


def test_helper_drift_is_detected_without_changing_host_settings(machine, tmp_path, monkeypatch):
    recipe, state, _ = machine
    host_path, helper, host_data = control_fixture(recipe, state, tmp_path, monkeypatch)
    issue = recipe.control_issue()
    assert issue.action == "control-refresh"
    assert json.loads(host_path.read_text()) == host_data
    helper.write_bytes((recipe.root / "scripts/lib/slurm_admin.py").read_bytes())
    assert recipe.control_issue() is None


def test_slurm_plugin_and_advertised_capacity_drift_are_reported(machine, tmp_path, monkeypatch):
    recipe, state, _ = machine
    _, helper, host_data = control_fixture(recipe, state, tmp_path, monkeypatch)
    helper.write_bytes((recipe.root / "scripts/lib/slurm_admin.py").read_bytes())
    plugin = Path(host_data["slurm_prefix"]) / "lib/slurm/gpu_nvml.so"
    plugin.unlink()
    assert "plugin is missing" in recipe.control_issue().detail
    assert recipe.control_issue().action == ""
    plugin.write_bytes(b"plugin")
    recipe.slurm_config_path.write_text("NodeName=dgx CPUs=20 RealMemory=90000 Gres=gpu:1\n")
    issue = recipe.control_issue()
    assert "memory differs" in issue.detail
    assert issue.action == ""


def test_control_runtime_version_drift_is_reported(machine, tmp_path, monkeypatch):
    recipe, state, _ = machine
    _, helper, _ = control_fixture(recipe, state, tmp_path, monkeypatch)
    helper.write_bytes((recipe.root / "scripts/lib/slurm_admin.py").read_bytes())
    metadata = Path(recipe.env["PYTHONPATH"]) / "psutil-7.0.0.dist-info/METADATA"
    metadata.write_text("Metadata-Version: 2.1\nName: psutil\nVersion: 4.0.0\n")
    issue = recipe.package_issue("control", "CONTROL_VENV", ("fastapi", "uvicorn", "psutil"), "control-runtime")
    assert issue.action == "control-runtime"
    assert "psutil>=5.9.0" in issue.detail


def test_reconcile_repairs_control_runtime_without_reprovisioning_slurm(machine, tmp_path, monkeypatch):
    recipe, state, _ = machine
    host_path, helper, _ = control_fixture(recipe, state, tmp_path, monkeypatch)
    helper.write_bytes((recipe.root / "scripts/lib/slurm_admin.py").read_bytes())
    original_host = host_path.read_bytes()
    metadata = Path(recipe.env["PYTHONPATH"]) / "psutil-7.0.0.dist-info/METADATA"
    metadata.write_text("Metadata-Version: 2.1\nName: psutil\nVersion: 4.0.0\n")
    health = {"service": "control-daemon", "root_dir": str(recipe.root),
              "source_sha256": hashlib.sha256((recipe.root / "services/control_daemon/app.py").read_bytes()).hexdigest()}
    monkeypatch.setattr("scripts.lib.host_recipe.urlopen", lambda *a, **kw: io.BytesIO(json.dumps(health).encode()))
    original_command = recipe.command

    def command(args, **kwargs):
        if args[:3] == ["systemctl", "--user", "show"]:
            return subprocess.CompletedProcess(args, 0, str(recipe.root) + "\n", "")
        return original_command(args, **kwargs)

    monkeypatch.setattr(recipe, "command", command)
    calls = []

    def execute(args):
        calls.append(args)
        if args == ["environment", "refresh-control-runtime"]:
            metadata.write_text("Metadata-Version: 2.1\nName: psutil\nVersion: 7.0.0\n")
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls == [["environment", "refresh-control-runtime"],
                     ["start-stack", "--config", str(recipe.config)]]
    assert host_path.read_bytes() == original_host


def test_reconcile_refreshes_control_then_recovers_without_reprovisioning(machine, tmp_path, monkeypatch):
    recipe, state, _ = machine
    host_path, helper, host_data = control_fixture(recipe, state, tmp_path, monkeypatch)
    original_host = host_path.read_bytes()
    restore = [{"service": "stt", "profile": "stt/test"}, {"service": "tts", "profile": "tts/test"}]
    state.write_text(json.dumps({"version": 1, "phase": "failed", "target": "inference", "restore": restore}))
    health = {"service": "control-daemon", "root_dir": str(recipe.root), "source_sha256": "old"}
    monkeypatch.setattr("scripts.lib.host_recipe.urlopen", lambda *a, **kw: io.BytesIO(json.dumps(health).encode()))
    original_command = recipe.command

    def command(args, **kwargs):
        if args[:3] == ["systemctl", "--user", "show"]:
            return subprocess.CompletedProcess(args, 0, str(recipe.root) + "\n", "")
        return original_command(args, **kwargs)

    monkeypatch.setattr(recipe, "command", command)
    calls = []

    def execute(args):
        calls.append(args)
        if args == ["setup", "control", "--refresh"]:
            assert recipe.lock_fd is None  # root helper acquires the lifecycle lock itself
            helper.write_bytes((recipe.root / "scripts/lib/slurm_admin.py").read_bytes())
        elif args == ["environment", "refresh-control"]:
            assert recipe.lock_fd is None
            health["source_sha256"] = hashlib.sha256(
                (recipe.root / "services/control_daemon/app.py").read_bytes()).hexdigest()
        elif args == ["environment", "inference"]:
            assert recipe.lock_fd is not None
            state.write_text(json.dumps({"version": 1, "phase": "inference", "restore": restore}))
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls == [["setup", "control", "--refresh"], ["environment", "refresh-control"],
                     ["environment", "inference"]]
    assert host_path.read_bytes() == original_host


def test_llama_recipe_requires_every_shard(machine, tmp_path):
    recipe, _, _ = machine
    paths = recipe.model_files({"MODEL_DIR": str(tmp_path),
                                "MODEL_FILE": "quant/model-00001-of-00002.gguf"})
    assert paths == [tmp_path / "quant/model-00001-of-00002.gguf",
                     tmp_path / "quant/model-00002-of-00002.gguf"]


def test_llama_recipe_requires_the_configured_projector(machine, tmp_path):
    recipe, _, _ = machine
    paths = recipe.model_files({"MODEL_DIR": str(tmp_path), "MODEL_FILE": "model.gguf",
                                "MMPROJ_FILE": "mmproj.gguf"})
    assert paths == [tmp_path / "model.gguf", tmp_path / "mmproj.gguf"]


def test_llama_binary_must_match_selected_source_revision(machine, tmp_path, monkeypatch):
    recipe, _, _ = machine
    source = tmp_path / "llama.cpp"
    binary = source / "build/bin/llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("binary")
    binary.chmod(0o755)
    recipe.env.update(LLAMA_CPP_DIR=str(source), LLAMA_CPP_BUILD_DIR=str(source / "build"),
                      LLAMA_SERVER_BIN=str(binary))
    revision = "a" * 40

    def command(args, **kwargs):
        if args[0] == "git":
            return subprocess.CompletedProcess(args, 0, revision + "\n", "")
        return subprocess.CompletedProcess(args, 0, "version: 1 (aaaaaaa)\n", "")

    monkeypatch.setattr(recipe, "command", command)
    assert recipe.llama_issue() is None
    revision = "b" * 40
    assert recipe.llama_issue().action == "llamacpp"


def test_running_model_servers_are_rebuilt_through_lifecycle_controller(machine, monkeypatch):
    recipe, _, _ = machine
    fixed = []
    monkeypatch.setattr(recipe, "static_issues", lambda: [] if fixed else [Issue("llamacpp", "stale binary", "llamacpp")])
    calls = []

    def execute(args):
        calls.append(args)
        if args == ["environment", "rebuild-llamacpp"]:
            fixed.append(True)
        return True

    monkeypatch.setattr(recipe, "execute", execute)
    assert recipe.apply() == 0
    assert calls == [["environment", "rebuild-llamacpp"], ["start-stack", "--config", str(recipe.config)]]


def test_daemon_reports_the_revision_loaded_at_process_start(machine, tmp_path, monkeypatch):
    recipe, _, _ = machine
    recipe.training_required = True
    recipe.host_path = tmp_path / "host.json"
    recipe.host_path.write_text("{}")
    source = recipe.root / "services/control_daemon/app.py"
    desired = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(recipe, "command", lambda args, **kw: subprocess.CompletedProcess(
        args, 0, str(recipe.root) + "\n", ""))
    health = {"service": "control-daemon", "root_dir": str(recipe.root), "source_sha256": "old"}
    monkeypatch.setattr("scripts.lib.host_recipe.urlopen", lambda *a, **kw: io.BytesIO(json.dumps(health).encode()))
    assert recipe.daemon_issue().action == "daemon-refresh"
    health["source_sha256"] = desired
    assert recipe.daemon_issue() is None
    health["root_dir"] = str(tmp_path / "other")
    assert recipe.daemon_issue().action == ""


def test_service_health_exposes_loaded_source_drift(machine, monkeypatch):
    recipe, _, _ = machine
    app = recipe.root / "services/stt/app.py"
    app.parent.mkdir(parents=True)
    app.write_text("current source")
    desired = hashlib.sha256(app.read_bytes()).hexdigest()
    health = {"status": "ok", "source_sha256": "old"}
    monkeypatch.setattr(recipe, "profile", lambda entry: {"PORT": "8011"})
    monkeypatch.setattr("scripts.lib.host_recipe.urlopen", lambda *a, **kw: io.BytesIO(json.dumps(health).encode()))
    entry = next(entry for entry in recipe.services if entry["name"] == "stt")
    assert HostRecipe.service_source_issue(recipe, entry).action == "refresh:stt"
    health["source_sha256"] = desired
    assert HostRecipe.service_source_issue(recipe, entry) is None


def test_running_service_receipt_detects_changed_model_directory(machine, monkeypatch):
    recipe, _, _ = machine
    source = Path(__file__).resolve().parents[1]
    for relative in ("scripts/start", "scripts/lib/common.sh"):
        shutil.copy2(source / relative, recipe.root / relative)
    directory = recipe.root / "services/stt"
    directory.mkdir(parents=True)
    (directory / "start.sh").write_text("start")
    (directory / "app.py").write_text("application")
    entry = next(entry for entry in recipe.services if entry["name"] == "stt")
    with monkeypatch.context() as context:
        context.setattr(os, "environ", dict(recipe.env))
        record_service_recipe(recipe.recipe_state_path, recipe.root, "stt", "stt/test")
    assert HostRecipe.service_recipe_issue(recipe, entry) is None
    recipe.env["MODEL_HOME"] = "/different/model/path"
    assert HostRecipe.service_recipe_issue(recipe, entry).action == "refresh:stt"


def test_check_command_reports_live_failure_without_running_setup(machine, tmp_path):
    recipe, _, _ = machine
    source = Path(__file__).resolve().parents[1]
    (recipe.root / "scripts/installation-suite").mkdir()
    for relative in ("scripts/setup", "scripts/lib/common.sh", "scripts/lib/host_recipe.py", "scripts/lib/control_install.py",
                     "scripts/lib/slurm_access.py", "scripts/lib/slurm_admin.py", "scripts/lib/runtime_state.py", "scripts/lib/service_recipe_state.py",
                     "scripts/installation-suite/reconcile-host"):
        shutil.copy2(source / relative, recipe.root / relative)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("git", "curl", "tmux", "uv"):
        tool = tools / name
        tool.write_text("#!/bin/sh\nexit 0\n")
        tool.chmod(0o755)
    smoke = recipe.root / "scripts/smoke-test"
    smoke.write_text('#!/bin/sh\nif [ "$1" = stt ]; then echo "HTTP 500: model cannot load" >&2; exit 1; fi\n')
    smoke.chmod(0o755)
    installer = recipe.root / "scripts/installation-suite/install-stt"
    installer.write_text('#!/bin/sh\ntouch "$SETUP_CALLED"\n')
    installer.chmod(0o755)
    env = dict(recipe.env, PATH=str(tools) + os.pathsep + os.environ["PATH"],
               ELIZA_HOST="unit-test", ELIZA_SLURM_HOST_CONFIG=str(recipe.host_path),
               SETUP_CALLED=str(tmp_path / "setup-called"))
    result = subprocess.run([str(recipe.root / "scripts/setup"), "reconcile", "--check"],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert "HTTP 500: model cannot load" in result.stdout
    assert not (tmp_path / "setup-called").exists()
