"""Copies of recordings on a NAS (folder, WebDAV) and in Dropbox, against small local servers."""
import base64
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from fastapi import HTTPException

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.controller.controllers.storage_upload_api import (
    UploadApiMixin, UploadRequest, UploadTargetRequest)
from imswitch.imcontrol.model import upload

BIG = bytes(range(256)) * 4000      # about 1 MB


class Server(BaseHTTPRequestHandler):
    """As much WebDAV and Dropbox as the uploads need; the files end up in ``server.files``."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, code, body=b"", length=None):
        body = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        self.send_response(code)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def allowed(self):
        wanted = "Basic " + base64.b64encode("ana:geheim".encode()).decode()
        if self.headers.get("Authorization") != wanted:
            self.answer(401)
            return False
        return True

    def do_PROPFIND(self):
        self.body()
        if self.allowed():
            self.answer(207)

    def do_MKCOL(self):
        if self.allowed():
            path = unquote(self.path).strip("/")
            parent = path.rpartition("/")[0]
            if path in self.server.folders:
                self.answer(405)
            elif parent not in self.server.folders:
                self.answer(409)
            else:
                self.server.folders.add(path)
                self.answer(201)

    def do_HEAD(self):
        if self.allowed():
            data = self.server.files.get(unquote(self.path).strip("/"))
            self.answer(404) if data is None else self.answer(200, length=len(data))

    def do_PUT(self):
        if self.server.hang_ups:
            self.server.hang_ups -= 1
            self.connection.shutdown(socket.SHUT_RDWR)      # close() waits for rfile, and the file would be the next request
            self.close_connection = True
            return
        data = self.body()
        if self.allowed():
            path = unquote(self.path).strip("/")
            assert path.rpartition("/")[0] in self.server.folders
            self.server.files[path] = data
            self.answer(201)

    def do_POST(self):
        data, path, files = self.body(), urlsplit(self.path).path, self.server.files
        if path == "/oauth2/token":
            form = {k: v[0] for k, v in parse_qs(data.decode()).items()}
            if form["grant_type"] == "authorization_code":
                ok = form["code"] == "C0DE" and form["code_verifier"]
                self.answer(200, {"refresh_token": "lasting"}) if ok else self.answer(400)
            else:
                ok = form["refresh_token"] == "lasting"
                self.answer(200, {"access_token": "short", "expires_in": 14400}) if ok else self.answer(400)
            return
        assert self.headers["Authorization"] == "Bearer short"
        argument = json.loads(self.headers.get("Dropbox-API-Arg") or "null")
        what = path.partition("/2/files/")[2]
        if path == "/2/users/get_current_account":
            self.answer(200, {})
        elif what == "get_metadata":
            found = files.get(json.loads(data)["path"])
            self.answer(409, {}) if found is None else self.answer(200, {"size": len(found)})
        elif what == "upload":
            files[argument["path"]] = data
            self.answer(200, {})
        elif what == "upload_session/start":
            self.server.session = data
            self.answer(200, {"session_id": "s"})
        else:
            assert argument["cursor"] == {"session_id": "s", "offset": len(self.server.session)}
            self.server.session += data
            if what.endswith("finish"):
                files[argument["commit"]["path"]] = self.server.session
            self.answer(200, {})


@pytest.fixture
def server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    server.daemon_threads = True
    server.files, server.folders, server.hang_ups, server.session = {}, {"", "dav"}, 0, b""
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """The endpoints on a data folder with one recording."""
    run = tmp_path / "data" / "STORM" / "Lauf 1 µm"
    run.mkdir(parents=True)
    (run / "frames.ome.tiff").write_bytes(BIG)
    (run / "locs.csv").write_bytes(b"x,y\n")
    monkeypatch.setattr(dirtools.UserFileDirs, "Config", str(tmp_path / "config"))
    monkeypatch.setattr(dirtools.UserFileDirs, "getValidatedDataPath",
                        classmethod(lambda cls: str(tmp_path / "data")))
    c = UploadApiMixin()
    c.recording = False
    c._master = SimpleNamespace(getController=lambda name: SimpleNamespace(
        isRecording=lambda: c.recording) if name == "Recording" else None)
    c._uploader = upload.Uploader(waits=c._upload_waits, poll_s=0.02, retry_s=0.02)
    yield c
    c.cancelUpload()


def finish(storage, state="done"):
    end = time.monotonic() + 20
    while storage.getUploadStatus()["state"] in ("running", "waiting"):
        assert time.monotonic() < end
        time.sleep(0.01)
    status = storage.getUploadStatus()
    assert status["state"] == state, status["error"] or status
    return status


RUN = "/STORM/Lauf 1 µm"
NAMES = ["STORM/Lauf 1 µm/frames.ome.tiff", "STORM/Lauf 1 µm/locs.csv"]


def test_a_mounted_share_gets_the_files_and_is_gone_on_with(storage, tmp_path):
    share = tmp_path / "nas"
    with pytest.raises(HTTPException, match="mounted"):
        storage.setUploadTarget(UploadTargetRequest(name="NAS", kind="folder", path=str(share)))
    assert storage.getUploadTargets() == []             # what does not answer is not kept
    share.mkdir()
    storage.setUploadTarget(UploadTargetRequest(name="NAS", kind="folder", path=str(share)))
    storage.startUpload(UploadRequest(target="NAS", paths=[RUN]))
    status = finish(storage)
    assert (status["filesDone"], status["skipped"], status["bytesDone"]) == (2, 0, len(BIG) + 4)
    assert (share / NAMES[0]).read_bytes() == BIG
    (share / NAMES[0]).write_bytes(BIG[:100])           # broke off last time
    storage.startUpload(UploadRequest(target="NAS", paths=[RUN, RUN + "/locs.csv"]))
    assert finish(storage)["skipped"] == 1
    assert (share / NAMES[0]).read_bytes() == BIG
    assert len([p for p in share.rglob("*") if p.is_file()]) == 2       # no .part left


def test_webdav_with_password(storage, server):
    given = dict(name="Synology", kind="webdav", url=server.url + "/dav/", user="ana")
    with pytest.raises(HTTPException, match="password"):
        storage.setUploadTarget(UploadTargetRequest(**given, password="falsch"))
    storage.setUploadTarget(UploadTargetRequest(**given, password="geheim"))
    storage.setUploadTarget(UploadTargetRequest(**given))               # keeps the password
    assert "geheim" not in json.dumps(storage.getUploadTargets())
    server.hang_ups = 2                                                 # bad Wi-Fi
    storage.startUpload(UploadRequest(target="Synology", paths=[RUN]))
    finish(storage)
    assert server.files == {"dav/" + NAMES[0]: BIG, "dav/" + NAMES[1]: b"x,y\n"}
    # the password does not go to another address
    with pytest.raises(HTTPException, match="password"):
        storage.setUploadTarget(UploadTargetRequest(**{**given, "url": server.url + "/other"}))


def test_dropbox_in_pieces(storage, server, monkeypatch):
    monkeypatch.setattr(upload.DropboxTarget, "API", server.url)
    monkeypatch.setattr(upload.DropboxTarget, "CONTENT", server.url)
    monkeypatch.setattr(upload, "CHUNK", 300_000)
    link = storage.getDropboxLink("key")
    assert "client_id=key" in link["url"] and link["code_verifier"] not in link["url"]
    given = dict(name="Dropbox", kind="dropbox", app_key="key", folder="Mikroskop",
                 code_verifier=link["code_verifier"])
    with pytest.raises(HTTPException, match="code"):
        storage.setUploadTarget(UploadTargetRequest(**given, code="old"))
    assert storage.setUploadTarget(UploadTargetRequest(**given, code="C0DE")) == [
        {"name": "Dropbox", "kind": "dropbox", "app_key": "key", "folder": "Mikroskop"}]
    storage.startUpload(UploadRequest(target="Dropbox", paths=[RUN]))
    finish(storage)
    assert server.files == {"/Mikroskop/" + NAMES[0]: BIG, "/Mikroskop/" + NAMES[1]: b"x,y\n"}
    storage.startUpload(UploadRequest(target="Dropbox", paths=[RUN]))
    assert finish(storage)["skipped"] == 2


def test_an_upload_waits_for_a_recording_and_can_be_cancelled(storage, tmp_path):
    (tmp_path / "nas").mkdir()
    storage.setUploadTarget(UploadTargetRequest(name="NAS", kind="folder", path=str(tmp_path / "nas")))
    storage.recording = True
    storage.startUpload(UploadRequest(target="NAS", paths=[RUN]))
    while (status := storage.getUploadStatus())["state"] != "waiting":
        assert status["state"] == "running", status
        time.sleep(0.01)
    assert (status["state"], status["reason"], status["bytesDone"]) == ("waiting", "a recording is running", 0)
    with pytest.raises(HTTPException) as e:
        storage.startUpload(UploadRequest(target="NAS", paths=[RUN]))
    assert e.value.status_code == 409
    storage.cancelUpload()
    finish(storage, "cancelled")
    storage.recording = False
    storage.startUpload(UploadRequest(target="NAS", paths=[RUN]))
    finish(storage)


@pytest.mark.parametrize("path, status", [("/../config", 404), ("/nothing", 404), ("/", 404)])
def test_only_what_is_in_the_data_folder(storage, path, status):
    with pytest.raises(HTTPException) as e:
        storage.startUpload(UploadRequest(target="NAS", paths=[path]))
    assert e.value.status_code == status
    with pytest.raises(HTTPException, match="No upload target"):
        storage.startUpload(UploadRequest(target="NAS", paths=[RUN]))
