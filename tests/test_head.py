"""download.head() against a local HTTP server (no internet)."""
import http.server
import threading

import pytest

from gradpop.c20crv3 import download

BODY = b"x" * 12345


class Normal(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _headers(self, code, length, extra=None):
        self.send_response(code)
        self.send_header("Content-Length", str(length))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def do_HEAD(self):
        if self.path.endswith("missing.nc"):
            self._headers(404, 0)
        else:
            self._headers(200, len(BODY))

    def do_GET(self):
        if self.path.endswith("missing.nc"):
            self._headers(404, 0)
            return
        if self.headers.get("Range") == "bytes=0-0":
            self._headers(206, 1, {"Content-Range": f"bytes 0-0/{len(BODY)}"})
            self.wfile.write(BODY[:1])
        else:
            self._headers(200, len(BODY))
            self.wfile.write(BODY)


class NoHead(Normal):
    def do_HEAD(self):
        self._headers(405, 0)


@pytest.fixture(params=[Normal, NoHead], ids=["head-ok", "head-refused"])
def server(request, monkeypatch):
    # never send requests to the local test server through a proxy
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(k, "127.0.0.1,localhost")
    srv = http.server.HTTPServer(("127.0.0.1", 0), request.param)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_head_size(server):
    assert download.head(f"{server}/a/file.nc", retries=1) == (True, len(BODY))


def test_head_missing(server):
    assert download.head(f"{server}/a/missing.nc", retries=1) == (False, None)
