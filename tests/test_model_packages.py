import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eliza-cli"))
from core.model_releases import _package_identity, acquire_model_release


def test_shared_package_identity_fixture():
    fixture = json.loads((Path(__file__).parent / "fixtures/model_package_v2.json").read_text())
    assert _package_identity(fixture["manifest"]) == fixture["expected_release_id"]


def test_v3_marker_can_acquire_legacy_v1_gguf_manifest(tmp_path):
    (tmp_path / ".env").write_text(f"MODEL_HOME={tmp_path / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n")
    data = b"legacy gguf"
    digest = hashlib.sha256(data).hexdigest()
    release_id = "legacy-release"
    key = f"home-assistant/blobs/sha256/{digest}/model.gguf"
    manifest_key = f"home-assistant/releases/{release_id}/manifest.json"
    manifest = {"schema_version": 1, "release_id": release_id, "model_name": "legacy",
                "manifest_uri": f"s3://models/{manifest_key}", "quant": "F16",
                "architecture": "gemma4_conditional_generation", "artifacts": [
                    {"name": "model.gguf", "size": len(data), "sha256": digest, "uri": f"s3://models/{key}"}]}
    payload = json.dumps(manifest).encode()
    marker = {"marker_version": 3, "catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
              "release_id": release_id, "models_bucket": "models", "manifest_uri": manifest["manifest_uri"],
              "manifest_sha256": hashlib.sha256(payload).hexdigest()}
    storage = Storage({key: data, manifest_key: payload,
                       f"home-assistant/cataloged/{release_id}.json": json.dumps(marker).encode()})
    with patch("core.model_releases._s3_client", return_value=storage):
        installed = acquire_model_release(root=tmp_path, release_id=release_id)
    assert Path(installed["model_path"]).read_bytes() == data


class Storage:
    def __init__(self, objects):
        self.objects = objects

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def download_file(self, bucket, key, filename):
        Path(filename).write_bytes(self.objects[key])


def test_multi_artifact_package_is_verified_and_installed_atomically(tmp_path):
    (tmp_path / ".env").write_text(f"MODEL_HOME={tmp_path / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n")
    artifacts, objects = [], {}
    for path, data, role, fmt in (("weights/part.safetensors", b"weights", "weights", "safetensors"),
                                  ("tokenizer/tokenizer.json", b"tokenizer", "tokenizer", "json")):
        digest = hashlib.sha256(data).hexdigest()
        key = f"home-assistant/blobs/sha256/{digest}/{Path(path).name}"
        objects[key] = data
        artifacts.append({"path": path, "role": role, "format": fmt, "size_bytes": len(data),
                          "sha256": digest, "uri": f"s3://models/{key}"})
    manifest = {"schema_version": 2, "model_name": "example", "package_kind": "adapter",
                "model": {}, "lineage": {}, "dependencies": [], "artifacts": artifacts}
    release_id = _package_identity(manifest)
    key = f"home-assistant/releases/{release_id}/manifest.json"
    manifest.update(release_id=release_id, manifest_uri=f"s3://models/{key}")
    body = json.dumps(manifest, sort_keys=True).encode()
    objects[key] = body
    objects[f"home-assistant/cataloged/{release_id}.json"] = json.dumps({
        "marker_version": 3, "catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
        "release_id": release_id, "models_bucket": "models", "manifest_uri": manifest["manifest_uri"],
        "manifest_sha256": hashlib.sha256(body).hexdigest()}).encode()
    storage = Storage(objects)
    with patch("core.model_releases._s3_client", return_value=storage):
        installed = acquire_model_release(root=tmp_path, release_id=release_id)
        assert (Path(installed["package_path"]) / "weights/part.safetensors").read_bytes() == b"weights"
        assert (Path(installed["package_path"]) / "tokenizer/tokenizer.json").read_bytes() == b"tokenizer"
        assert installed["artifact_count"] == 2
        with pytest.raises(RuntimeError, match="Activation requires"):
            acquire_model_release(root=tmp_path, release_id=release_id, activate=True)


def test_failed_artifact_download_does_not_finalize_package(tmp_path):
    (tmp_path / ".env").write_text(f"MODEL_HOME={tmp_path / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n")
    digest = hashlib.sha256(b"expected").hexdigest()
    key = f"home-assistant/blobs/sha256/{digest}/model.gguf"
    manifest = {"schema_version": 2, "model_name": "example", "package_kind": "full_weights",
                "model": {}, "lineage": {}, "dependencies": [], "artifacts": [
                    {"path": "model.gguf", "role": "weights", "format": "gguf", "size_bytes": 8,
                     "sha256": digest, "uri": f"s3://models/{key}"}]}
    release_id = _package_identity(manifest)
    manifest_key = f"home-assistant/releases/{release_id}/manifest.json"
    manifest.update(release_id=release_id, manifest_uri=f"s3://models/{manifest_key}")
    payload = json.dumps(manifest).encode()
    marker = {"marker_version": 3, "catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
              "release_id": release_id, "models_bucket": "models", "manifest_uri": manifest["manifest_uri"],
              "manifest_sha256": hashlib.sha256(payload).hexdigest()}
    storage = Storage({key: b"corrupt", manifest_key: payload,
                       f"home-assistant/cataloged/{release_id}.json": json.dumps(marker).encode()})
    with patch("core.model_releases._s3_client", return_value=storage):
        with pytest.raises(RuntimeError, match="SHA-256"):
            acquire_model_release(root=tmp_path, release_id=release_id)
    assert not (tmp_path / "models/releases" / release_id).exists()


def test_v3_gguf_package_creates_profile_and_activates_when_requested(tmp_path):
    (tmp_path / ".env").write_text(f"MODEL_HOME={tmp_path / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n")
    data = b"gguf bytes"
    digest = hashlib.sha256(data).hexdigest()
    key = f"home-assistant/blobs/sha256/{digest}/model.gguf"
    manifest = {"schema_version": 2, "model_name": "example", "package_kind": "full_weights",
                "model": {"architecture": "gemma4_conditional_generation"}, "lineage": {}, "dependencies": [],
                "artifacts": [{"path": "model.gguf", "role": "weights", "format": "gguf",
                               "size_bytes": len(data), "sha256": digest, "uri": f"s3://models/{key}",
                               "metadata": {"quantization": "Q4_K_M"}}]}
    release_id = _package_identity(manifest)
    manifest_key = f"home-assistant/releases/{release_id}/manifest.json"
    manifest.update(release_id=release_id, manifest_uri=f"s3://models/{manifest_key}")
    payload = json.dumps(manifest).encode()
    marker = {"marker_version": 3, "catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
              "release_id": release_id, "models_bucket": "models", "manifest_uri": manifest["manifest_uri"],
              "manifest_sha256": hashlib.sha256(payload).hexdigest()}
    storage = Storage({key: data, manifest_key: payload,
                       f"home-assistant/cataloged/{release_id}.json": json.dumps(marker).encode()})
    with patch("core.model_releases._s3_client", return_value=storage), \
            patch("core.model_releases.subprocess.run") as start:
        installed = acquire_model_release(root=tmp_path, release_id=release_id)
        assert Path(installed["profile_path"]).is_file()
        start.assert_not_called()
        active = acquire_model_release(root=tmp_path, release_id=release_id, activate=True)
        assert active["activated"] is True
        start.assert_called_once()
