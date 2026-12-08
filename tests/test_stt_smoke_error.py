import io
import sys
from contextlib import redirect_stderr
from unittest.mock import patch
from urllib.error import HTTPError

from clients.audio import stt_test


def test_smoke_test_reports_server_error_detail():
    error = HTTPError("http://127.0.0.1:8011", 500, "Internal Server Error", {},
                      io.BytesIO(b'{"detail":"Whisper model files are missing"}'))
    stderr = io.StringIO()
    with patch.object(sys, "argv", ["stt_test", "--base-url", "http://127.0.0.1:8011/v1",
                                    "--model", "whisper-small"]), \
         patch("urllib.request.urlopen", side_effect=error), redirect_stderr(stderr):
        assert stt_test.main() == 1
    assert "HTTP 500" in stderr.getvalue()
    assert "Whisper model files are missing" in stderr.getvalue()
