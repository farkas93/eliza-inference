"""Acquire model releases whose publication marker was written after Polaris commit."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


class ModelReleaseError(RuntimeError):
    pass


MARKER_CATALOG = "polaris.eliza_releases.model_releases"
SUPPORTED_MARKER_VERSIONS = {1, 2}
ATTEMPT_SUBPREFIX = "attempts/"


def _marker_version(marker: dict) -> int:
    """Markers written before versioning are treated as version 1."""
    version = marker.get("marker_version", 1)
    if version not in SUPPORTED_MARKER_VERSIONS:
        raise ModelReleaseError(f"Catalog marker version {version!r} is not supported by this runtime")
    return int(version)


def _secret(env: dict[str, str], name: str) -> str | None:
    value = env.get(name)
    if value:
        return value
    path = env.get(name + "_FILE")
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    return None


def _s3_client(env: dict[str, str]):
    import boto3
    from botocore.config import Config

    url = env.get("STORAGE_URL") or env.get("MODEL_STORAGE_URL")
    account = _secret(env, "STORAGE_ACCOUNT") or _secret(env, "MODEL_STORAGE_ACCOUNT")
    key = _secret(env, "STORAGE_KEY") or _secret(env, "MODEL_STORAGE_KEY")
    if not url or not account or not key:
        raise ModelReleaseError("Configure STORAGE_URL and STORAGE_ACCOUNT/KEY (or *_FILE) in the inference .env")
    return boto3.client("s3", endpoint_url=url,
                        aws_access_key_id=account, aws_secret_access_key=key,
                        region_name=env.get("AWS_REGION", "us-east-1"),
                        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(s3, bucket: str, key: str) -> dict:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    try:
        return json.loads(body.read())
    finally:
        body.close()


def list_published_releases(*, root: Path, models_bucket: str | None = None) -> list[dict]:
    from .model_manager import ModelManager

    manager = ModelManager(root)
    env = manager.env
    bucket = models_bucket or env.get("MODELS_BUCKET", "eliza-models")
    prefix = env.get("MODELS_PREFIX", "home-assistant").strip("/")
    s3 = _s3_client(env)
    marker_prefix = f"{prefix}/cataloged/" if prefix else "cataloged/"
    paginator = s3.get_paginator("list_objects_v2")
    releases = []
    for page in paginator.paginate(Bucket=bucket, Prefix=marker_prefix):
        for item in page.get("Contents", []):
            key = item.get("Key", "")
            if key[len(marker_prefix):].startswith(ATTEMPT_SUBPREFIX):
                continue  # registration attempt receipts are not releases
            marker = _read_json(s3, bucket, key)
            if marker.get("catalog_status") != "published" \
                    or marker.get("catalog") != MARKER_CATALOG:
                continue
            try:
                _marker_version(marker)
            except ModelReleaseError:
                continue  # a newer runtime writes it; this one must not pretend to read it
            releases.append(marker)
    return sorted(releases, key=lambda entry: (entry.get("model_name", ""), entry.get("release_id", "")))


def acquire_model_release(*, root: Path, release_id: str, models_bucket: str | None = None,
                          activate: bool = False) -> dict:
    from .model_manager import ModelManager

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,160}", release_id):
        raise ValueError("Invalid release id")
    manager = ModelManager(root)
    env = manager.env
    bucket = models_bucket or env.get("MODELS_BUCKET", "eliza-models")
    prefix = env.get("MODELS_PREFIX", "home-assistant").strip("/")
    s3 = _s3_client(env)
    marker_key = f"{prefix}/cataloged/{release_id}.json" if prefix else f"cataloged/{release_id}.json"
    marker = _read_json(s3, bucket, marker_key)
    if marker.get("catalog_status") != "published" or marker.get("catalog") != MARKER_CATALOG:
        raise ModelReleaseError("Release has no successful Polaris publication marker")
    marker_version = _marker_version(marker)
    if marker.get("release_id") != release_id or marker.get("models_bucket") != bucket:
        raise ModelReleaseError("Catalog marker identity or bucket does not match the requested release")
    model_uri = marker.get("model_uri")
    if not isinstance(model_uri, str) or not model_uri.startswith(f"s3://{bucket}/"):
        raise ModelReleaseError("Catalog marker has an invalid model URI")
    key = model_uri.removeprefix(f"s3://{bucket}/")
    if any(part in {"", ".", ".."} for part in key.split("/")) or "\\" in key:
        raise ModelReleaseError("Cataloged model object key contains an unsafe path")
    artifact_sha = marker.get("model_sha256")
    size = marker.get("model_size_bytes")
    if not isinstance(artifact_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", artifact_sha):
        raise ModelReleaseError("Catalog marker has an invalid model checksum")
    if type(size) is not int or size <= 0:
        raise ModelReleaseError("Catalog marker has an invalid model size")
    expected_prefix = f"{prefix}/blobs/sha256/{artifact_sha}/" if prefix else f"blobs/sha256/{artifact_sha}/"
    if not key.startswith(expected_prefix):
        raise ModelReleaseError("Model object is not content-addressed by the cataloged checksum")

    architecture = marker.get("architecture")
    family = {"qwen3_5_conditional_generation": "qwen3.5",
              "gemma4_conditional_generation": "gemma4"}.get(architecture)
    if not family:
        raise ModelReleaseError(f"No eliza-small profile family for architecture {architecture!r}")
    model_name = marker["model_name"]
    if not isinstance(model_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model_name):
        raise ModelReleaseError("Catalog marker has an unsafe model_name")
    quantization = marker.get("quantization") or marker.get("quant")
    quant_slug = str(quantization or "").lower().replace("_", "-")
    if quant_slug not in {"q4-k-m", "q5-k-m", "q8-0", "f16"}:
        raise ModelReleaseError(f"Unsupported llama.cpp quantization: {quantization!r}")
    model_file = Path(key).name
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.gguf", model_file):
        raise ModelReleaseError("Cataloged model filename is not a safe GGUF filename")
    profile_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{model_name}-{artifact_sha[:12]}-llamacpp-8k")
    profile_id = f"small/{profile_slug}"
    model_dir = manager.model_home / "releases" / release_id
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / model_file
    if target.is_file():
        if target.stat().st_size != size or _sha256(target) != artifact_sha:
            raise ModelReleaseError(f"Existing model file differs from the cataloged release: {target}")
    else:
        with tempfile.NamedTemporaryFile(prefix=".gguf-", suffix=".partial", dir=model_dir, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            s3.download_file(bucket, key, str(temporary))
            if temporary.stat().st_size != size or _sha256(temporary) != artifact_sha:
                raise ModelReleaseError("Downloaded GGUF failed size/SHA-256 verification")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    profile_path = root / "configs/profiles" / f"{profile_id}.env"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    reasoning = 'REASONING="off"\nREASONING_BUDGET="0"\n' if family == "gemma4" else ""
    profile_text = (
        'SERVICE_NAME="eliza-small"\nBACKEND="llamacpp"\nVOICE_MODE="text"\n'
        f'MODEL_FAMILY="{family}"\nMODEL_DIR="$MODEL_HOME/releases/{release_id}"\nMODEL_FILE="{model_file}"\n'
        f'MODEL_NAME="{model_name}-{quant_slug}"\n'
        'HOST="${DEFAULT_HOST:-0.0.0.0}"\nPORT="${ELIZA_SMALL_PORT:-8002}"\n'
        'CTX_SIZE="8192"\nBATCH_SIZE="1024"\nUBATCH_SIZE="1024"\n'
        'N_GPU_LAYERS="999"\nJINJA="true"\nFLASH_ATTN="auto"\n' + reasoning
    )
    if profile_path.exists() and profile_path.read_text(encoding="utf-8") != profile_text:
        raise ModelReleaseError(f"Generated profile already exists with different contents: {profile_path}")
    if not profile_path.exists():
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=profile_path.parent,
                                         prefix=".profile-", delete=False) as handle:
            handle.write(profile_text)
            temporary_profile = Path(handle.name)
        temporary_profile.replace(profile_path)

    result = {"release_id": release_id, "model_path": str(target), "profile_id": profile_id,
              "profile_path": str(profile_path), "sha256": artifact_sha,
              "quantization": quantization, "marker_version": marker_version,
              "validation_status": marker.get("validation_status", "candidate")}
    if activate:
        subprocess.run([str(root / "scripts/start"), "eliza-small", "--profile", profile_id],
                       cwd=root, check=True)
        result["activated"] = True
    return result
