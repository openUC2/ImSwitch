import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from imswitch.imcontrol.model import network_scan

ANSWERS = {"/imswitch/api/version": {"version": "9.9.9"},
           "/imswitch/api/hostname": {"hostname": "frame-test"}}


class _FakeImSwitch(BaseHTTPRequestHandler):
    def do_GET(self):
        body = ANSWERS.get(self.path)
        self.send_response(200 if body else 404)
        self.end_headers()
        self.wfile.write(json.dumps(body or {}).encode())

    def log_message(self, *args):
        pass


class _NotImSwitch(_FakeImSwitch):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"<html>router login</html>")


def _serve(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_probe_finds_imswitch_over_http():
    server = _serve(_FakeImSwitch)
    try:
        port = server.server_address[1]
        assert network_scan.probe("127.0.0.1", port) == {
            "url": "http://127.0.0.1", "host": "127.0.0.1", "port": port,
            "version": "9.9.9", "hostname": "frame-test"}
    finally:
        server.shutdown()


def test_probe_ignores_other_web_servers_and_closed_ports():
    server = _serve(_NotImSwitch)
    try:
        assert network_scan.probe("127.0.0.1", server.server_address[1]) is None
    finally:
        server.shutdown()
    with socket.socket() as s:  # a port that was free a moment ago is closed
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    assert network_scan.probe("127.0.0.1", closed, timeout=0.2) is None


def test_local_networks_are_at_most_a_slash_24_and_not_loopback():
    for net in network_scan.local_networks():
        assert net.prefixlen >= 24
        assert not net.is_loopback
