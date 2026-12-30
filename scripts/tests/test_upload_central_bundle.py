#!/usr/bin/env python3
"""Tests for scripts/ci/upload-central-bundle.sh against a loopback stub of the Central Portal API: the bundle is sent
at most once whatever the answer (a repeated upload would create a second deployment), a failed upload says so instead
of polling a made-up id, a version Central already serves is not uploaded again (#537), and the status poll survives
errors that carry a body. Never contacts Maven Central.

Usage: python3 -I scripts/tests/test_upload_central_bundle.py
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path
from unittest import TestCase, main
from urllib.parse import parse_qs, urlparse

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "upload-central-bundle.sh"
DEPLOYMENT = "77a31678-0000-4000-8000-000000000001"
BOM_POM = "com/donfuldauer/kggml-bom/0.0.0/kggml-bom-0.0.0.pom"
VALIDATED = (200, json.dumps({"deploymentState": "VALIDATED"}))


class Central(http.server.ThreadingHTTPServer):
    """Answers each endpoint with its scripted (status, body) replies in order, repeating the last one."""

    def __init__(self, uploads: list[tuple[int, str]], statuses: list[tuple[int, str]], served: int = 404) -> None:
        super().__init__(("127.0.0.1", 0), CentralHandler)
        self.replies = {"/upload": uploads, "/status": statuses}
        self.served = served  # HTTP status of the BOM's POM in the repository
        self.requests: dict[str, list[dict[str, list[str]]]] = {"/upload": [], "/status": []}


class CentralHandler(http.server.BaseHTTPRequestHandler):
    server: Central

    def log_message(self, format: str, *args: object) -> None:
        """Keeps the test output quiet."""

    def do_HEAD(self) -> None:
        self.send_response(self.server.served if self.path == f"/{BOM_POM}" else 500)
        self.end_headers()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        url = urlparse(self.path)
        seen, replies = self.server.requests[url.path], self.server.replies[url.path]
        seen.append(parse_qs(url.query))
        status, body = replies[min(len(seen), len(replies)) - 1]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


def upload(api: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle.zip"
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr(BOM_POM, "not a real POM")
        env = {
            "PATH": os.environ["PATH"],
            "TMPDIR": tmp,
            "NO_PROXY": "127.0.0.1",
            "KGGML_CENTRAL_API": api,
            "KGGML_CENTRAL_REPOSITORY": api,
            "MAVEN_CENTRAL_USERNAME": "user",
            "MAVEN_CENTRAL_PASSWORD": "password",
        }
        result = subprocess.run(
            [str(SCRIPT), str(bundle), "kggml v0.0.0"], env=env, capture_output=True, text=True, timeout=90, check=False
        )
        leftovers = [p.name for p in Path(tmp).iterdir() if p != bundle]
        assert not leftovers, f"temporary files left behind: {leftovers}"
        return result


class UploadCentralBundleTest(TestCase):
    def run_against(
        self, uploads: list[tuple[int, str]], statuses: list[tuple[int, str]], served: int = 404
    ) -> tuple[subprocess.CompletedProcess[str], Central]:
        central = Central(uploads, statuses, served)
        threading.Thread(target=central.serve_forever, daemon=True).start()
        try:
            return upload(f"http://127.0.0.1:{central.server_port}"), central
        finally:
            central.shutdown()
            central.server_close()

    def test_upload_is_polled_until_validated(self) -> None:
        result, central = self.run_against([(201, DEPLOYMENT)], [VALIDATED])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(central.requests["/upload"], [{"publishingType": ["USER_MANAGED"]}])
        self.assertEqual(central.requests["/status"], [{"id": [DEPLOYMENT]}])

    def test_a_version_central_serves_is_not_uploaded_again(self) -> None:
        # A re-run after the upload succeeded and a later step failed (#537).
        result, central = self.run_against([(201, DEPLOYMENT)], [VALIDATED], served=200)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already serves", result.stdout)
        self.assertEqual(central.requests["/upload"], [])

    def test_an_unavailable_repository_does_not_stop_the_upload(self) -> None:
        result, central = self.run_against([(201, DEPLOYMENT)], [VALIDATED], served=429)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(central.requests["/upload"]), 1)

    def test_upload_whose_answer_is_lost_is_not_repeated(self) -> None:
        # Central has the bundle, a gateway times out: a second upload would be a second deployment.
        result, central = self.run_against([(504, "gateway timeout"), (201, DEPLOYMENT)], [VALIDATED])
        self.assertEqual(len(central.requests["/upload"]), 1)
        self.assertEqual(central.requests["/status"], [])
        self.assertEqual(result.returncode, 1)
        self.assertIn("gateway timeout", result.stderr)
        self.assertIn("central.sonatype.com/publishing/deployments", result.stderr)

    def test_status_error_body_does_not_corrupt_the_retried_answer(self) -> None:
        result, central = self.run_against([(201, DEPLOYMENT)], [(503, "try again later, please"), VALIDATED])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(central.requests["/status"]), 2)

    def test_refused_connection_fails_without_a_deployment(self) -> None:
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))  # bound, not listening: connections are refused
            result = upload(f"http://127.0.0.1:{unused.getsockname()[1]}")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("Deployment id", result.stdout)


if __name__ == "__main__":
    main()
