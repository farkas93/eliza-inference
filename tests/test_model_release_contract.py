"""Pins the cross-repository model-release contract (see eliza-lab/tests/fixtures).

The exporter writes the publication request, the registration job writes the
catalog marker, and this runtime reads that marker; a change here must therefore
be made in all three repositories.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "eliza-cli"))

from core.model_releases import SUPPORTED_MARKER_VERSIONS, list_published_releases

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "model_release_contract.json").read_text())


class FakePaginator:
    def __init__(self, objects):
        self.objects = objects

    def paginate(self, *, Bucket, Prefix, **kwargs):
        return [{"Contents": [{"Key": key} for key in sorted(self.objects) if key.startswith(Prefix)]}]


class FakeS3:
    def __init__(self, objects):
        self.objects = {key: (value if isinstance(value, bytes) else json.dumps(value).encode())
                        for key, value in objects.items()}

    def get_paginator(self, name):
        return FakePaginator(self.objects)

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


def marker_fixture():
    release_id = FIXTURE["publication_request"]["body"]["release_id"]
    digest = "a" * 64
    marker = {"marker_version": FIXTURE["catalog_marker"]["marker_version"],
              "catalog": "polaris.eliza_releases.model_releases", "catalog_status": "published",
              "models_bucket": "models", "release_id": release_id,
              "model_name": "qwen3.5-0.8b-hass",
              "model_uri": f"s3://models/home-assistant/blobs/sha256/{digest}/model-Q4_K_M.gguf",
              "model_sha256": digest, "model_size_bytes": 5, "quantization": "Q4_K_M",
              "architecture": "qwen3_5_conditional_generation",
              "manifest_uri": f"s3://models/{FIXTURE['publication_request']['body']['manifest_key']}",
              "manifest_sha256": FIXTURE["publication_request"]["body"]["manifest_sha256"]}
    return release_id, marker


class CatalogMarkerContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / ".env").write_text(
            f"MODEL_HOME={self.root / 'models'}\nMODELS_BUCKET=models\nMODELS_PREFIX=home-assistant\n")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_supported_marker_versions_cover_the_shared_contract(self):
        self.assertIn(FIXTURE["catalog_marker"]["marker_version"], SUPPORTED_MARKER_VERSIONS)

    def test_marker_written_by_the_registration_job_is_readable(self):
        release_id, marker = marker_fixture()
        objects = {f"home-assistant/cataloged/{release_id}.json": marker}
        with patch("core.model_releases._s3_client", return_value=FakeS3(objects)):
            entries = list_published_releases(root=self.root)
        self.assertEqual([entry["release_id"] for entry in entries], [release_id])
        for field in FIXTURE["catalog_marker"]["required_fields"]:
            self.assertIn(field, entries[0], field)
        for field in FIXTURE["catalog_marker"]["forbidden_fields"]:
            self.assertNotIn(field, entries[0], field)

    def test_registration_attempt_receipts_are_never_treated_as_releases(self):
        release_id, marker = marker_fixture()
        objects = {f"home-assistant/cataloged/{release_id}.json": marker,
                   f"home-assistant/cataloged/attempts/{release_id}/dagster-run-1.json":
                       {"attempt_status": "published", "dagster_run_id": "dagster-run-1",
                        "release_id": release_id}}
        with patch("core.model_releases._s3_client", return_value=FakeS3(objects)):
            entries = list_published_releases(root=self.root)
        self.assertEqual([entry["release_id"] for entry in entries], [release_id])
        self.assertNotIn("dagster_run_id", entries[0])


if __name__ == "__main__":
    unittest.main()
