"""Check what the Slurm job account can reach in a llama.cpp checkout.

Mode bits provide an unprivileged setup preflight. Authoritative readiness uses
the allowlisted helper to test actual worker access, including ACLs, and Git.
"""
from __future__ import annotations

import argparse
import grp
import json
import os
import pwd
import re
import shlex
import stat
import subprocess
import sys
from pathlib import Path

if __package__:
    from .slurm_admin import EXPORT_CHECK_CODE
else:
    from slurm_admin import EXPORT_CHECK_CODE

NEED_READ = "r"
NEED_TRAVERSE = "x"


def account_identity(user: str) -> tuple[int, set[int]] | None:
    """Return the account's uid and every gid it gains access through."""
    try:
        account = pwd.getpwnam(user)
    except KeyError:
        return None
    groups = {account.pw_gid}
    for group in grp.getgrall():
        if user in group.gr_mem:
            groups.add(group.gr_gid)
    return account.pw_uid, groups


def _evaluate(path: Path, need: str, uid: int, groups: set[int], user: str) -> str | None:
    try:
        info = os.stat(path)
    except OSError:
        return f"{path}: does not exist"
    if stat.S_ISDIR(info.st_mode) and NEED_TRAVERSE not in need:
        need = need + NEED_TRAVERSE
    if info.st_uid == uid:
        mask = stat.S_IMODE(info.st_mode) >> 6
    elif info.st_gid in groups:
        mask = stat.S_IMODE(info.st_mode) >> 3
    else:
        mask = stat.S_IMODE(info.st_mode) & 0o7
    missing = "".join(char for char in need if not mask & {"r": 4, "w": 2, "x": 1}[char])
    if not missing:
        return None
    return (
        f"{path}: {user} lacks '{missing}' "
        f"(mode {stat.S_IMODE(info.st_mode):04o}, owner {info.st_uid}:{info.st_gid})"
    )


def ancestors(path: Path) -> list[Path]:
    """Return the path and every directory above it, outermost first."""
    chain = [path]
    while chain[0].parent != chain[0]:
        chain.insert(0, chain[0].parent)
    return chain


def _check(requirements: list[tuple[Path, str]], user: str, uid: int, groups: set[int]) -> list[str]:
    blockers: list[str] = []
    seen: set[tuple[str, str]] = set()
    for target, need in requirements:
        for path in ancestors(target):
            required = need if path == target else NEED_TRAVERSE
            key = (str(path), required)
            if key in seen:
                continue
            seen.add(key)
            blocker = _evaluate(path, required, uid, groups, user)
            if blocker:
                blockers.append(blocker)
                break
    return blockers


def check_paths(requirements: list[tuple[Path, str]], user: str) -> list[str]:
    """Return the first path, per requirement, that ``user`` cannot use."""
    identity = account_identity(user)
    if identity is None:
        return [f"{user}: account does not exist on this host"]
    return _check(requirements, user, *identity)


def export_runtime_access(llama_dir: Path, user: str) -> dict:
    """Report whether ``user`` can convert and quantize from ``llama_dir``."""
    identity = account_identity(user)
    if identity is None:
        return {"user": user, "ok": False,
                "blockers": [f"{user}: account does not exist on this host"]}
    uid, groups = identity
    unreachable = _check([(llama_dir, NEED_TRAVERSE)], user, uid, groups)
    if unreachable:
        return {"user": user, "ok": False, "blockers": unreachable}
    requirements = [
        (llama_dir / "convert_hf_to_gguf.py", NEED_READ),
        (llama_dir / "gguf-py" / "gguf" / "scripts" / "gguf_dump.py", NEED_READ),
        (llama_dir / "build" / "bin" / "llama-quantize", NEED_TRAVERSE),
    ]
    blockers = _check(requirements, user, uid, groups)
    return {"user": user, "ok": not blockers, "blockers": blockers}


def worker_git_revision(llama_dir: Path, user: str) -> tuple[str | None, str | None]:
    """Run the actual revision check as the job account, failing closed on error."""
    try:
        account = pwd.getpwnam(user)
        if account.pw_uid == os.geteuid():
            command = ["git", "-C", str(llama_dir), "rev-parse", "HEAD"]
        else:
            prefix = shlex.split(os.environ.get(
                "ELIZA_SLURM_ADMIN_PREFIX", "sudo -n /usr/local/sbin/eliza-slurm-admin"))
            command = [*prefix, "git-revision", str(llama_dir)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (KeyError, OSError, subprocess.SubprocessError, ValueError) as exc:
        return None, f"Cannot check Git revision as {user}: {exc}"
    revision = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"[0-9a-f]{40}", revision):
        detail = result.stderr.strip() or f"Git returned status {result.returncode} or an invalid revision"
        return None, f"Cannot check Git revision as {user}: {detail}"
    return revision, None


def worker_export_access(llama_dir: Path, user: str) -> str | None:
    """Check actual file access as the worker, including ACLs, not mode bits."""
    try:
        account = pwd.getpwnam(user)
        if account.pw_uid == os.geteuid():
            command = [sys.executable, "-c", EXPORT_CHECK_CODE, str(llama_dir)]
        else:
            prefix = shlex.split(os.environ.get(
                "ELIZA_SLURM_ADMIN_PREFIX", "sudo -n /usr/local/sbin/eliza-slurm-admin"))
            command = [*prefix, "export-check", str(llama_dir)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (KeyError, OSError, subprocess.SubprocessError, ValueError) as exc:
        return f"Cannot check export files as {user}: {exc}"
    if result.returncode:
        return f"Cannot check export files as {user}: {result.stderr.strip() or 'check failed'}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-dir", required=True, type=Path)
    parser.add_argument("--user", default=os.environ.get("ELIZA_SLURM_USER", "eliza-slurm"))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check-git", action="store_true")
    args = parser.parse_args(argv)
    report = export_runtime_access(args.llama_dir.expanduser(), args.user)
    if args.check_git:
        actual_error = worker_export_access(args.llama_dir.expanduser().resolve(), args.user)
        report = {"user": args.user, "ok": not actual_error,
                  "blockers": [actual_error] if actual_error else []}
    if args.check_git and report["ok"]:
        revision, error = worker_git_revision(args.llama_dir.expanduser().resolve(), args.user)
        if error:
            report["ok"] = False
            report["blockers"].append(error)
        else:
            report["git_revision"] = revision
    if args.json:
        print(json.dumps(report))
    elif report["ok"]:
        print(f"[ok] {args.user} can read and execute the export runtime in {args.llama_dir}")
    else:
        for blocker in report["blockers"]:
            print(blocker, file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
