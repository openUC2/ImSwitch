"""The versions in the test report, read from a small copy of the web pages of the openUC2 OS."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "hil"))
import os_rpi


def panel(version):
    """The version table of machine-admin v0.1.7-beta.0 (web/templates/home/index.page.tmpl)."""
    def row(title, label, value):
        return (f'<tr>\n<th class="is-narrow">\n<abbr title="{title}">\n{label}</abbr>\n</th>\n'
                f"<td>\n\n                  {value}\n\n</td>\n</tr>\n")
    return ("<h3>Version</h3><table><tbody>"
            + row("the active version of Forklift", "Forklift", "v0.8.0")
            + row("the originally installed (i.e. factory-reset) operating system version",
                  "Originally installed", "github.com/openUC2/os-rpi@v25")
            + row("the currently running operating system version", "Currently booted", version)
            + row("the operating system version to try running on the next boot",
                  "Pending for next boot", "github.com/openUC2/os-rpi@v27")
            + "</tbody></table>")


UNKNOWN = '<span class="tag is-warning">unknown</span>'


@pytest.fixture
def computer(monkeypatch):
    """A web server; set its ``pages``: {path: [answer, next answer, ...]}, the last one stays."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            answers = self.server.pages.get(self.path)
            if not answers:
                return self.send_error(404)
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(f"{len(answer.encode()):x}\r\n{answer}\r\n".encode())
            if self.path.endswith("/stream"):
                self.server.closing.wait(20)  # like Dozzle, which never ends its answer
            self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.pages = {}
    server.closing = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(os_rpi, "page", lambda path: f"http://127.0.0.1:{server.server_port}{path}")
    monkeypatch.setattr(os_rpi.time, "sleep", lambda seconds: None)
    yield server
    server.closing.set()
    server.shutdown()
    server.server_close()


def events(containers):
    return ('retry: 3000\n\nevent: server-version\ndata: {"version":"v11.6.4"}\n\n'
            f"event: containers-changed\ndata: {json.dumps(containers)}\n\n")


@pytest.mark.parametrize("url, expected", [
    ("http://localhost:8001", "http://host.docker.internal/admin/panel/"),
    ("http://127.0.0.1:8001", "http://host.docker.internal/admin/panel/"),
    ("http://192.168.1.20/imswitch", "http://192.168.1.20/admin/panel/"),
    ("https://openuc2.local:8001/imswitch", "http://openuc2.local/admin/panel/"),
])
def test_the_pages_are_those_of_the_computer_imswitch_runs_on(monkeypatch, url, expected):
    monkeypatch.setattr(os_rpi.client, "IMSWITCH_URL", url)
    assert os_rpi.page("/admin/panel/") == expected


def test_the_version_is_the_running_one_and_waited_for(computer):
    version = "github.com/openUC2/os-rpi@v26 &#43; 20261222-7865942"  # a + as Go writes it
    computer.pages["/admin/panel/"] = [panel(UNKNOWN), panel(UNKNOWN), panel(version)]
    assert os_rpi.pallet_version() == "github.com/openUC2/os-rpi@v26 + 20261222-7865942"


def test_a_version_that_stays_unknown_is_still_an_os_rpi(computer, monkeypatch):
    monkeypatch.setattr(os_rpi, "VERSION_TIMEOUT", 0.2)
    computer.pages["/admin/panel/"] = [panel(UNKNOWN)]
    assert os_rpi.pallet_version() == ""


def test_every_container_image_once(computer):
    computer.pages["/admin/dozzle/api/events/stream"] = [events([
        {"name": "imswitch-server-1", "image": "ghcr.io/openuc2/imswitch:sha-1@sha256:ab",
         "state": "running", "stats": "x" * 1_000_000},
        {"name": "volume-setup-1", "image": "alpine:3", "state": "exited"},
        {"name": "volume-setup-2", "image": "alpine:3", "state": "exited"}])]
    assert os_rpi.container_images() == ["alpine:3", "ghcr.io/openuc2/imswitch:sha-1@sha256:ab"]


@pytest.mark.parametrize("containers", [None, [], ["a string"], [{"picture": "a:1"}]])
def test_another_format_of_the_list_is_no_error(computer, containers):
    computer.pages["/admin/dozzle/api/events/stream"] = [events(containers)]
    assert os_rpi.container_images() == []


def test_another_system(computer):
    assert os_rpi.pallet_version() is None and os_rpi.container_images() == []  # 404
    computer.pages = {"/admin/panel/": ["<h1>My router</h1>"]}
    assert os_rpi.pallet_version() is None


def test_no_web_server_at_all(monkeypatch):
    monkeypatch.setattr(os_rpi, "page", lambda path: f"http://127.0.0.1:9{path}")
    assert os_rpi.pallet_version() is None and os_rpi.container_images() == []
