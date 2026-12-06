"""Canonical validation and identity for version-2 model packages."""
import hashlib
import json
import re


def package_identity(manifest):
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2:
        raise ValueError("Unsupported package manifest version")
    name = manifest.get("model_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,94}", name):
        raise ValueError("Invalid model_name")
    kind = manifest.get("package_kind")
    if not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", kind):
        raise ValueError("Invalid package_kind")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Release package needs at least one artifact")
    entries, seen = [], set()
    for item in artifacts:
        if not isinstance(item, dict):
            raise ValueError("Artifact must be an object")
        path = item.get("path")
        if (not isinstance(path, str) or not path or path.startswith("/") or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))):
            raise ValueError("Invalid package-relative artifact path")
        if path.split("/")[0] == ".eliza-release":
            raise ValueError("Reserved package metadata path")
        if path in seen:
            raise ValueError("Duplicate package artifact path: " + path)
        seen.add(path)
        role, fmt, sha, size = item.get("role"), item.get("format"), item.get("sha256"), item.get("size_bytes")
        if not isinstance(role, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", role):
            raise ValueError("Invalid artifact role")
        if not isinstance(fmt, str) or not re.fullmatch(r"[a-z][a-z0-9._-]{0,63}", fmt):
            raise ValueError("Invalid artifact format")
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) or type(size) is not int or size <= 0:
            raise ValueError("Invalid artifact size or SHA-256")
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Artifact metadata must be an object")
        entries.append(dict(path=path, role=role, format=fmt, sha256=sha, size_bytes=size, metadata=metadata))
    for path in seen:
        if any(path.startswith(other + "/") for other in seen if other != path):
            raise ValueError("Colliding package artifact paths")
    lineage, model, dependencies = manifest.get("lineage", {}), manifest.get("model", {}), manifest.get("dependencies", [])
    if not isinstance(lineage, dict) or not isinstance(model, dict) or not isinstance(dependencies, list):
        raise ValueError("Invalid model, lineage or dependencies")
    if model.get("architecture") is not None and not isinstance(model["architecture"], str):
        raise ValueError("Invalid model architecture")
    for field in ("source_mlflow_run_id", "tokenizer_revision"):
        if lineage.get(field) is not None and not isinstance(lineage[field], str):
            raise ValueError("Invalid lineage field: " + field)
    dataset_sha = lineage.get("dataset_manifest_sha256")
    if dataset_sha is not None and (not isinstance(dataset_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", dataset_sha)):
        raise ValueError("Invalid dataset manifest SHA-256")
    dataset_release = lineage.get("dataset_release_id")
    if dataset_release is not None and (not isinstance(dataset_release, str)
                                        or not re.fullmatch(r"[a-f0-9]{64}", dataset_release)):
        raise ValueError("Invalid dataset release id")
    base = lineage.get("base_model")
    if base is not None and (not isinstance(base, dict) or any(
            base.get(field) is not None and not isinstance(base[field], str) for field in ("id", "revision", "provider"))):
        raise ValueError("Invalid base model lineage")
    for dependency in dependencies:
        if not isinstance(dependency, dict):
            raise ValueError("Dependency must be an object")
        dep_kind = dependency.get("kind")
        if dep_kind not in (None, "model_release", "external_model"):
            raise ValueError("Unsupported dependency kind")
        if dependency.get("release_id"):
            if dep_kind not in (None, "model_release") or not isinstance(dependency["release_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,160}", dependency["release_id"]):
                raise ValueError("Invalid dependency release_id")
            if not isinstance(dependency.get("manifest_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", dependency["manifest_sha256"]):
                raise ValueError("Catalog dependency requires a manifest SHA-256")
        elif not all(isinstance(dependency.get(key), str) and dependency[key].strip() for key in ("provider", "id", "revision")):
            raise ValueError("External dependencies require provider, id and pinned revision")
        elif dep_kind not in (None, "external_model"):
            raise ValueError("Invalid external dependency kind")
        elif dependency["provider"].lower() == "huggingface":
            if not re.fullmatch(r"[a-f0-9]{40}", dependency["revision"]):
                raise ValueError("Hugging Face dependency requires a resolved 40-character commit")
        elif not isinstance(dependency.get("content_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", dependency["content_sha256"]):
            raise ValueError("External provider requires a content SHA-256")
    identity = {"model_name": name, "package_kind": kind, "model": model, "lineage": lineage,
                "artifacts": sorted(entries, key=lambda item: item["path"]),
                "dependencies": sorted(dependencies, key=lambda item: json.dumps(item, sort_keys=True))}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False).encode()
    return name + "-" + hashlib.sha256(encoded).hexdigest()
