#!/usr/bin/python3
"""Root-owned, allowlisted adapter for the host-control account's sudo access."""
import json
import os
import subprocess
import sys
from pathlib import Path

UNITS = {"munge.service", "slurmctld.service", "slurmd.service", "slurmrestd.service"}

# Executed only after dropping to the configured non-root job account. Opening
# the files exercises actual filesystem permissions, including POSIX ACLs.
EXPORT_CHECK_CODE = """import os,stat,sys
from pathlib import Path
root=Path(sys.argv[1])
for relative, executable in (("convert_hf_to_gguf.py",False),("gguf-py/gguf/scripts/gguf_dump.py",False),("build/bin/llama-quantize",True)):
 path=root/relative
 try:
  if not stat.S_ISREG(path.stat().st_mode): raise OSError("not a regular file")
  if executable:
   if not os.access(path,os.X_OK): raise PermissionError("not executable")
  else:
   with path.open("rb") as handle: handle.read(1)
 except OSError as exc:
  print("EXPORT_ACCESS: "+str(path)+": "+str(exc),file=sys.stderr)
  sys.exit(1)
"""


def command(args, config):
    prefix = Path(config["slurm_prefix"])
    if len(args) == 2 and args[0] == "git-revision" and Path(args[1]).is_absolute():
        # Drop root privileges before consulting any repository-controlled data.
        return ["/usr/sbin/runuser", "-u", config["job_user"], "--",
                "/usr/bin/git", "-C", args[1], "rev-parse", "HEAD"]
    if len(args) == 2 and args[0] == "export-check" and Path(args[1]).is_absolute():
        return ["/usr/sbin/runuser", "-u", config["job_user"], "--",
                "/usr/bin/python3", "-c", EXPORT_CHECK_CODE, args[1]]
    if len(args) == 3 and args[0] == "systemctl" and args[1] in {"start", "stop"} and args[2] in UNITS:
        return ["/usr/bin/systemctl", *args[1:]]
    if args in (["scontrol", "update", "PartitionName=training", "State=UP"],
                ["scontrol", "update", "PartitionName=training", "State=INACTIVE"]):
        return [str(prefix / "bin/scontrol"), *args[1:]]
    expected = ["scontrol", "token", "username=" + config["job_user"],
                "lifespan=" + str(config["token_lifespan"])]
    if args == expected:
        return [str(prefix / "bin/scontrol"), *args[1:]]
    raise ValueError("Operation is outside the installed Slurm allowlist")


def main():
    if os.getuid() != 0:
        raise PermissionError("This helper requires sudo")
    config = json.loads(Path("/etc/eliza-slurm/host.json").read_text())
    if os.environ.get("SUDO_USER") != config["control_user"]:
        raise PermissionError("Caller is not the configured control account")
    args = sys.argv[1:]
    cmd = command(args, config)
    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"}
    if args[0] in {"git-revision", "export-check"}:
        return subprocess.run(cmd, env=env, cwd="/", check=False).returncode
    state = json.loads(Path(config["state"]).read_text())
    phase = state["phase"]
    if args[0] == "systemctl" and args[1] == "start" and phase not in {"training", "switching_to_training", "switching_to_inference"}:
        raise PermissionError("Slurm activation is outside a managed environment transition")
    if args[:2] == ["scontrol", "token"] and phase != "training":
        raise PermissionError("Training credentials require training mode")
    return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
