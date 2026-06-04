import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest


class MockBackend:
    def __init__(self, server: HTTPServer):
        self.server = server

    @property
    def url(self) -> str:
        port = self.server.server_address[1]
        return f"http://127.0.0.1:{port}"

    @property
    def generate_requests(self) -> list[dict[str, Any]]:
        return self.server.generate_requests  # type: ignore[attr-defined]


class _ModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": "test-model", "max_model_len": 32768}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/generate":
            content_length = int(self.headers.get("Content-Length", "0"))
            request_body = self.rfile.read(content_length)
            request = json.loads(request_body)
            self.server.generate_requests.append(request)  # type: ignore[attr-defined]
            body = json.dumps(
                {
                    "text": "",
                    "output_ids": [],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [],
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/abort_request":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="session")
def mock_backend():
    server = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    server.generate_requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield MockBackend(server)
    server.shutdown()


@pytest.fixture(scope="session")
def mock_backend_url(mock_backend):
    return mock_backend.url
