"""How the server hands out the web app. No hardware."""
import sys

from fastapi.testclient import TestClient

from imswitch.imcontrol.controller.server import ImSwitchServer  # noqa: F401 (the package has the class of this name)
server = sys.modules["imswitch.imcontrol.controller.server.ImSwitchServer"]


def test_the_web_app_is_sent_compressed(tmp_path):
    """Its main script had 10 MB and went out as it is: slow at the first start over Wi-Fi."""
    script = "const answer = 42;\n" * 5000
    (tmp_path / "index.html").write_text("<html></html>")
    (tmp_path / "main.js").write_text(script)
    app = next(route.app for route in server.app.routes if getattr(route, "path", None) == "/ui")
    files = app.app
    before, files.directory, files.all_directories = (files.directory, files.all_directories), tmp_path, [tmp_path]
    try:
        client = TestClient(app)
        reply = client.get("/main.js", headers={"Accept-Encoding": "gzip"})
        assert reply.headers["content-encoding"] == "gzip" and reply.text == script
        again = client.get("/main.js", headers={"Accept-Encoding": "gzip", "If-None-Match": reply.headers["etag"]})
        assert again.status_code == 304
        plain = client.get("/main.js", headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in plain.headers and plain.text == script
        assert client.get("/index.html").headers["cache-control"] == "no-cache"
    finally:
        files.directory, files.all_directories = before
