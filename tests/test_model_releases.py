import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "eliza-cli"))

from core.model_releases import acquire_model_release, list_published_releases


class FakePaginator:
    def __init__(self, keys):
        self.keys = [keys] if isinstance(keys, str) else list(keys)

    def paginate(self, *, Bucket, Prefix, **kwargs):
        return [{"Contents": [{"Key": key} for key in self.keys if key.startswith(Prefix)]}]


class FakeS3:
    def __init__(self, marker, marker_key, model_uri, model_bytes, objects=None):
        self.marker = marker
        self.marker_key = marker_key
        self.model_key = model_uri.split("/", 3)[3]
        self.model_bytes = model_bytes
        self.objects = dict(objects or {})

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator([self.marker_key, *self.objects])

    def get_object(self, *, Bucket, Key):
        assert Bucket == "models"
        if Key in self.objects:
            body = self.objects[Key]
            return {"Body": io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())}
        assert Key == self.marker_key
        return {"Body": io.BytesIO(json.dumps(self.marker).encode())}

    def download_file(self, bucket, key, filename):
        assert bucket == "models" and key == self.model_key
        Path(filename).write_bytes(self.model_bytes)


def release_fixture():
    data = b"tiny gguf fixture"
    digest = hashlib.sha256(data).hexdigest()
    release_id = f"qwen3.5-0.8b-hass-{digest[:16]}"
    model_key = f"home-assistant/blobs/sha256/{digest}/model-Q4_K_M.gguf"
    marker_key = f"home-assistant/cataloged/{release_id}.json"
    uri = f"s3://models/{model_key}"
    marker = {"catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
              "release_id": release_id, "model_name": "qwen3.5-0.8b-hass", "model_uri": uri,
              "models_bucket": "models", "model_sha256": digest, "model_size_bytes": len(data),
              "quantization": "Q4_K_M", "architecture": "qwen3_5_conditional_generation",
              # Written by the registration job after the Polaris commit.
              "catalog_run_id": "dagster-run-1", "manifest_uri": f"s3://models/home-assistant/releases/{release_id}/manifest.json"}
    return data, digest, release_id, marker_key, uri, marker


class ModelReleaseAcquisitionTests(unittest.TestCase):
    def test_installs_a_versioned_marker_without_attempt_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n"
            )
            (root / "configs/profiles/small").mkdir(parents=True)
            data, digest, release_id, marker_key, uri, marker = release_fixture()
            stable = {key: value for key, value in marker.items() if key != "catalog_run_id"}
            stable["marker_version"] = 2
            receipts = {f"home-assistant/cataloged/attempts/{release_id}/dagster-run-1.json":
                        {"attempt_status": "published", "dagster_run_id": "dagster-run-1"}}
            fake = FakeS3(stable, marker_key, uri, data, receipts)
            with patch("core.model_releases._s3_client", return_value=fake):
                entries = list_published_releases(root=root)
                installed = acquire_model_release(root=root, release_id=release_id)
            self.assertEqual([entry["release_id"] for entry in entries], [release_id])
            self.assertEqual(installed["marker_version"], 2)
            self.assertEqual(installed["sha256"], digest)

    def test_ignores_future_marker_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n"
            )
            data, _, release_id, marker_key, uri, marker = release_fixture()
            fake = FakeS3({**marker, "marker_version": 9}, marker_key, uri, data)
            with patch("core.model_releases._s3_client", return_value=fake):
                self.assertEqual(list_published_releases(root=root), [])
                with self.assertRaisesRegex(RuntimeError, "marker version"):
                    acquire_model_release(root=root, release_id=release_id)

    def test_list_and_install_cataloged_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n"
            )
            (root / "configs/profiles/small").mkdir(parents=True)
            data, digest, release_id, marker_key, uri, marker = release_fixture()
            fake = FakeS3(marker, marker_key, uri, data)
            with patch("core.model_releases._s3_client", return_value=fake):
                entries = list_published_releases(root=root)
                installed = acquire_model_release(root=root, release_id=release_id)
            self.assertEqual(entries[0]["release_id"], release_id)
            self.assertEqual(Path(installed["model_path"]).read_bytes(), data)
            self.assertEqual(installed["sha256"], digest)
            profile = Path(installed["profile_path"]).read_text()
            self.assertIn('MODEL_FILE="model-Q4_K_M.gguf"', profile)
            self.assertIn('MODEL_FAMILY="qwen3.5"', profile)
            self.assertNotIn("MODEL_REPO", profile)

    def test_bucket_only_finds_and_installs_root_and_legacy_releases(self) -> None:
        for prefix in ("", "home-assistant", "old/releases/team"):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / ".env").write_text(f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\n"
                                           "MODELS_PREFIX=unrelated-stale-value\n")
                data, digest, release_id, _, _, marker = release_fixture()
                path_prefix = (prefix + "/") if prefix else ""
                uri = f"s3://models/{path_prefix}blobs/sha256/{digest}/model-Q4_K_M.gguf"
                marker.update(model_uri=uri,
                              manifest_uri=f"s3://models/{path_prefix}releases/{release_id}/manifest.json")
                fake = FakeS3(marker, f"{path_prefix}cataloged/{release_id}.json", uri, data,
                              {f"{path_prefix}cataloged/attempts/{release_id}/run.json": {}})
                with patch("core.model_releases._s3_client", return_value=fake):
                    self.assertEqual([entry["release_id"] for entry in list_published_releases(root=root)], [release_id])
                    result = acquire_model_release(root=root, release_id=release_id)
                self.assertEqual(Path(result["model_path"]).read_bytes(), data)

    def test_duplicate_marker_locations_are_reported_instead_of_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\n")
            data, _, release_id, marker_key, uri, marker = release_fixture()
            fake = FakeS3(marker, marker_key, uri, data, {f"cataloged/{release_id}.json": marker})
            with patch("core.model_releases._s3_client", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "Multiple catalog markers"):
                    acquire_model_release(root=root, release_id=release_id)

    def test_rejects_uncataloged_or_corrupt_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                f"MODEL_HOME={root / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n"
            )
            data, _, release_id, marker_key, uri, marker = release_fixture()
            fake = FakeS3({**marker, "catalog_status": "candidate"}, marker_key, uri, data)
            with patch("core.model_releases._s3_client", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "publication marker"):
                    acquire_model_release(root=root, release_id=release_id)
            fake = FakeS3(marker, marker_key, uri, b"corrupt")
            with patch("core.model_releases._s3_client", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    acquire_model_release(root=root, release_id=release_id)


if __name__ == "__main__":
    unittest.main()
