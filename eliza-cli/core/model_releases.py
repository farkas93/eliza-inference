"""Acquire model releases whose publication marker was written after Polaris commit."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .package_identity import package_identity as _package_identity


class ModelReleaseError(RuntimeError):
    pass


MARKER_CATALOG = "polaris.eliza_releases.model_releases"
SUPPORTED_MARKER_VERSIONS = {1, 2, 3}
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
LOCAL_METADATA_DIR = ".eliza-release"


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


def resolve_activation_spec(manifest, artifacts):
    """Return an explicit supported profile, or explain why activation is unavailable."""
    if manifest.get("schema_version") == 2:
        if manifest.get("package_kind") != "full_weights":
            raise ModelReleaseError("Activation requires a full_weights package")
        if manifest.get("dependencies"):
            raise ModelReleaseError("Activation requires all external dependencies to be resolved")
        architecture = manifest.get("model", {}).get("architecture")
    else:
        architecture = manifest.get("architecture")
    ggufs = [item for item in artifacts if item.get("format") == "gguf" and item.get("role") == "weights"]
    if len(ggufs) != 1:
        raise ModelReleaseError("Activation requires exactly one GGUF weights artifact")
    artifact = ggufs[0]
    if any(item is not artifact and item.get("metadata", {}).get("required", True) is not False for item in artifacts):
        raise ModelReleaseError("Activation does not support additional required package components")
    family = {"qwen3_5_conditional_generation": "qwen3.5", "gemma4_conditional_generation": "gemma4"}.get(architecture)
    quantization = artifact.get("metadata", {}).get("quantization")
    if not family or str(quantization or "").lower().replace("_", "-") not in {"q4-k-m", "q5-k-m", "q8-0", "f16"}:
        raise ModelReleaseError("Activation is unsupported for this architecture or quantization")
    model_file = artifact["path"]
    if "/" in model_file or not re.fullmatch(r"[A-Za-z0-9._-]+\.gguf", model_file):
        raise ModelReleaseError("GGUF activation requires a safe root-level filename")
    return artifact, family, quantization


def _verify_existing_package(target, artifacts, payload, *, release_id, version):
    if target.is_symlink() or not target.is_dir():
        raise ModelReleaseError("Existing package directory is not a regular directory")
    for artifact in artifacts:
        file = target / artifact["path"]
        if (not file.resolve().is_relative_to(target.resolve()) or not file.is_file() or file.is_symlink()
                or file.stat().st_size != artifact["size_bytes"] or _sha256(file) != artifact["sha256"]):
            raise ModelReleaseError("Existing package does not match its manifest")
    metadata = target / LOCAL_METADATA_DIR
    if metadata.is_symlink():
        raise ModelReleaseError("Existing package metadata cannot be a symlink")
    if metadata.exists():
        manifest_file, receipt_file = metadata / "manifest.json", metadata / "acquisition.json"
        if (not metadata.is_dir() or manifest_file.is_symlink() or receipt_file.is_symlink()
                or not manifest_file.is_file() or not receipt_file.is_file()
                or manifest_file.stat().st_size != len(payload) or receipt_file.stat().st_size > 65536
                or manifest_file.read_bytes() != payload):
            raise ModelReleaseError("Existing package manifest or receipt is missing or differs")
        try:
            receipt = json.loads(receipt_file.read_bytes())
        except (ValueError, OSError) as exc:
            raise ModelReleaseError("Existing package acquisition receipt is invalid") from exc
        expected = {"release_id": release_id, "manifest_sha256": hashlib.sha256(payload).hexdigest(),
                    "manifest_version": version, "marker_version": 3, "artifact_count": len(artifacts)}
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise ModelReleaseError("Existing package acquisition receipt differs from manifest")
    return metadata.exists()


def _write_local_metadata(directory, payload, *, release_id, version, marker_version, artifact_count):
    metadata = directory / LOCAL_METADATA_DIR
    metadata.mkdir()
    (metadata / "manifest.json").write_bytes(payload)
    receipt = {"release_id": release_id, "manifest_sha256": hashlib.sha256(payload).hexdigest(),
               "manifest_version": version, "marker_version": marker_version,
               "artifact_count": artifact_count, "acquired_at": datetime.now(timezone.utc).isoformat()}
    (metadata / "acquisition.json").write_text(json.dumps(receipt, sort_keys=True, indent=2), encoding="utf-8")


def _acquire_package_v3(*, root, manager, s3, bucket, prefix, marker, release_id, activate):
    uri, expected = marker.get("manifest_uri"), marker.get("manifest_sha256")
    expected_key = "/".join(part for part in (prefix, "releases", release_id, "manifest.json") if part)
    if uri != f"s3://{bucket}/{expected_key}" or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ModelReleaseError("Invalid cataloged manifest URI or checksum")
    body = s3.get_object(Bucket=bucket, Key=expected_key)["Body"]
    try:
        payload = body.read(MAX_MANIFEST_BYTES + 1)
    finally:
        body.close()
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ModelReleaseError("Release manifest exceeds size limit")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ModelReleaseError("Release manifest failed SHA-256 verification")
    manifest = json.loads(payload)
    version = manifest.get("schema_version")
    if manifest.get("release_id") != release_id or manifest.get("manifest_uri") != uri:
        raise ModelReleaseError("Manifest identity does not match its marker")
    if version == 1:
        artifacts = [{"path": item["name"], "uri": item["uri"], "sha256": item["sha256"],
                      "size_bytes": item["size"], "format": "gguf", "role": "weights",
                      "metadata": {"quantization": manifest.get("quant")}}
                     for item in manifest.get("artifacts", [])]
    elif version == 2:
        try:
            if _package_identity(manifest) != release_id:
                raise ModelReleaseError("Package identity does not match release ID")
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelReleaseError("Invalid package identity") from exc
        artifacts = manifest.get("artifacts", [])
    else:
        raise ModelReleaseError(f"Unsupported manifest version: {version!r}")
    if not isinstance(artifacts, list) or not artifacts:
        raise ModelReleaseError("Release package has no artifacts")
    package_root = manager.model_home / "releases"
    package_root.mkdir(parents=True, exist_ok=True)
    target = package_root / release_id
    seen = set()
    for artifact in artifacts:
        path = artifact.get("path")
        if (not isinstance(path, str) or not path or path.startswith("/") or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/")) or path in seen
                or path.split("/")[0] == LOCAL_METADATA_DIR):
            raise ModelReleaseError("Invalid, reserved or duplicate package artifact path")
        seen.add(path)
    if any(path.startswith(other + "/") for path in seen for other in seen if path != other):
        raise ModelReleaseError("Colliding package artifact paths")
    if target.exists() or target.is_symlink():
        has_metadata = _verify_existing_package(target, artifacts, payload, release_id=release_id, version=version)
        if not has_metadata:
            # Older v3 clients installed verified artifacts without local metadata.
            with tempfile.TemporaryDirectory(prefix=".metadata-", dir=target) as tmp:
                temporary = Path(tmp)
                _write_local_metadata(temporary, payload, release_id=release_id, version=version,
                                      marker_version=3, artifact_count=len(artifacts))
                os.rename(temporary / LOCAL_METADATA_DIR, target / LOCAL_METADATA_DIR)
    else:
        _download_new_package(package_root, target, artifacts, payload, s3=s3, bucket=bucket,
                              prefix=prefix, release_id=release_id, version=version)
    result = {"release_id": release_id, "package_path": str(target), "artifact_count": len(artifacts),
              "marker_version": 3, "manifest_sha256": expected,
              "manifest_path": str(target / LOCAL_METADATA_DIR / "manifest.json")}
    try:
        artifact, family, quantization = resolve_activation_spec(manifest, artifacts)
    except ModelReleaseError as exc:
        result.update(activation_eligible=False, activation_reason=str(exc))
        if activate:
            raise ModelReleaseError(str(exc) + "; package is acquired") from exc
        return result
    result["activation_eligible"] = True
    model_file = artifact["path"]
    digest = artifact["sha256"]
    name = manifest["model_name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name):
        raise ModelReleaseError("Manifest model name is unsafe for profile creation")
    profile_id = f"small/{name}-{digest[:12]}-llamacpp-8k"
    profile_path = root / "configs/profiles" / f"{profile_id}.env"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    reasoning = 'REASONING="off"\nREASONING_BUDGET="0"\n' if family == "gemma4" else ""
    profile = ('SERVICE_NAME="eliza-small"\nBACKEND="llamacpp"\nVOICE_MODE="text"\n'
               f'MODEL_FAMILY="{family}"\nMODEL_DIR="$MODEL_HOME/releases/{release_id}"\nMODEL_FILE="{model_file}"\n'
               f'MODEL_NAME="{name}-{str(quantization).lower().replace("_", "-")}"\n'
               'HOST="${DEFAULT_HOST:-0.0.0.0}"\nPORT="${ELIZA_SMALL_PORT:-8002}"\n'
               'CTX_SIZE="8192"\nBATCH_SIZE="1024"\nUBATCH_SIZE="1024"\n'
               'N_GPU_LAYERS="999"\nJINJA="true"\nFLASH_ATTN="auto"\n' + reasoning)
    if profile_path.exists() and profile_path.read_text(encoding="utf-8") != profile:
        raise ModelReleaseError("Generated profile already exists with different contents")
    if not profile_path.exists():
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=profile_path.parent,
                                         prefix=".profile-", delete=False) as handle:
            handle.write(profile)
            temporary_profile = Path(handle.name)
        temporary_profile.replace(profile_path)
    result.update(model_path=str(target / model_file), profile_id=profile_id,
                  profile_path=str(profile_path), sha256=digest, quantization=quantization)
    if activate:
        subprocess.run([str(root / "scripts/start"), "eliza-small", "--profile", profile_id], cwd=root, check=True)
        result["activated"] = True
    return result


def _download_new_package(package_root, target, artifacts, payload, *, s3, bucket, prefix, release_id, version):
    with tempfile.TemporaryDirectory(prefix=".package-", dir=package_root) as tmp:
        staging = Path(tmp)
        for artifact in artifacts:
            path = artifact.get("path")
            digest, size, object_uri = artifact.get("sha256"), artifact.get("size_bytes"), artifact.get("uri")
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) or type(size) is not int or size <= 0:
                raise ModelReleaseError("Invalid package artifact checksum or size")
            parsed = urlsplit(object_uri if isinstance(object_uri, str) else "")
            key = parsed.path.lstrip("/")
            expected_prefix = "/".join(part for part in (prefix, "blobs", "sha256", digest) if part) + "/"
            if (parsed.scheme != "s3" or parsed.netloc != bucket or parsed.query or parsed.fragment
                    or not key.startswith(expected_prefix) or any(part in {"", ".", ".."} for part in key.split("/"))):
                raise ModelReleaseError("Invalid content-addressed artifact URI")
            file = staging / path
            file.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(file))
            if file.stat().st_size != size or _sha256(file) != digest:
                raise ModelReleaseError("Downloaded package artifact failed size/SHA-256 verification")
        _write_local_metadata(staging, payload, release_id=release_id, version=version,
                              marker_version=3, artifact_count=len(artifacts))
        os.rename(staging, target)


def _marker_locations(s3, bucket: str, *, release_id: str | None = None):
    """Find catalog markers across root and historical release layouts."""
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=""):
        for item in page.get("Contents", []):
            key = item.get("Key", "")
            parts = key.split("/")
            if (len(parts) < 2 or parts[-2] != "cataloged" or not parts[-1].endswith(".json")
                    or "\\" in key or any(part in {"", ".", ".."} for part in parts)):
                continue
            marker_id = parts[-1][:-5]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,160}", marker_id):
                continue
            if release_id is None or marker_id == release_id:
                yield key, "/".join(parts[:-2]), marker_id


def list_published_releases(*, root: Path, models_bucket: str | None = None) -> list[dict]:
    from .model_manager import ModelManager

    manager = ModelManager(root)
    env = manager.env
    bucket = models_bucket or env.get("MODELS_BUCKET", "eliza-models")
    s3 = _s3_client(env)
    releases = []
    seen = set()
    for key, _, marker_id in _marker_locations(s3, bucket):
        marker = _read_json(s3, bucket, key)
        if (marker.get("catalog_status") != "published" or marker.get("catalog") != MARKER_CATALOG
                or marker.get("release_id") != marker_id or marker.get("models_bucket") != bucket):
            continue
        try:
            _marker_version(marker)
        except ModelReleaseError:
            continue  # a newer runtime writes it; this one must not pretend to read it
        if marker_id in seen:
            raise ModelReleaseError(f"Multiple catalog markers found for release {marker_id}")
        seen.add(marker_id)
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
    s3 = _s3_client(env)
    locations = list(_marker_locations(s3, bucket, release_id=release_id))
    if not locations:
        raise ModelReleaseError("Release has no successful Polaris publication marker")
    if len(locations) > 1:
        raise ModelReleaseError(f"Multiple catalog markers found for release {release_id}")
    marker_key, prefix, _ = locations[0]
    marker = _read_json(s3, bucket, marker_key)
    if marker.get("catalog_status") != "published" or marker.get("catalog") != MARKER_CATALOG:
        raise ModelReleaseError("Release has no successful Polaris publication marker")
    marker_version = _marker_version(marker)
    if marker.get("release_id") != release_id or marker.get("models_bucket") != bucket:
        raise ModelReleaseError("Catalog marker identity or bucket does not match the requested release")
    if marker_version == 3:
        return _acquire_package_v3(root=root, manager=manager, s3=s3, bucket=bucket, prefix=prefix,
                                   marker=marker, release_id=release_id, activate=activate)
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
