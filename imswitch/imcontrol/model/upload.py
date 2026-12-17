"""Copy recordings from the microscope to a NAS or to Dropbox.

A target is where copies go: a folder the computer sees (a mounted network share, a USB disk), a
WebDAV server (Synology, QNAP, Nextcloud, ownCloud) or a Dropbox folder. One upload runs at a time,
in a thread. A file that is already there with the same size is left alone, so an upload that broke
off goes on when it is started again. Nothing is deleted on either side.

Targets with their passwords are kept in ``upload_targets.json`` in the config folder, readable for
the user of ImSwitch only, and never in the setup file, which people share. No ImSwitch imports here.
"""
import base64
import hashlib
import json
import os
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional
from urllib.parse import quote, urlencode, urlsplit

import requests

CHUNK = 8 << 20                     # Dropbox wants multiples of 4 MiB
TIMEOUT = (10, 300)                 # s to connect, s without an answer
TRIES = 3                           # per file, when the connection breaks
SECRETS = ("password", "refresh_token")


class UploadError(Exception):
    """Says what went wrong in words for the user."""


class Cancelled(Exception):
    pass


class _Reader:
    """A file that reports what was read; ``len`` makes requests send a Content-Length."""

    def __init__(self, path: Path, progress: Callable[[int], None]):
        self._file, self._progress = open(path, "rb"), progress
        self._size = os.fstat(self._file.fileno()).st_size

    def __len__(self):
        return self._size

    def read(self, n=-1):
        data = self._file.read(n)
        self._progress(len(data))
        return data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._file.close()


def _check(response, allowed=(200, 201, 204)):
    if response.status_code in allowed:
        return response
    if response.status_code in (401, 403):
        raise UploadError("The server refuses: check the user name, the password and the rights.")
    if response.status_code == 507:
        raise UploadError("The server is full.")
    raise UploadError(f"The server answers {response.status_code}: {response.text[:200]}")


# -------------------------------------------------------------------------------- the targets
class FolderTarget:
    def __init__(self, settings: dict):
        self.root = Path(settings["path"])

    def check(self):
        if not self.root.is_dir():
            raise UploadError(f"{self.root} is not there. Is the share or the disk mounted?")
        if not os.access(self.root, os.W_OK):
            raise UploadError(f"ImSwitch may not write to {self.root}.")

    def size(self, name: str) -> Optional[int]:
        path = self.root / name
        return path.stat().st_size if path.is_file() else None

    def put(self, name: str, source: Path, progress):
        goal = self.root / name
        goal.parent.mkdir(parents=True, exist_ok=True)
        part = goal.with_name(goal.name + ".part")      # never half a file under its real name
        try:
            with _Reader(source, progress) as reader, open(part, "wb") as out:
                shutil.copyfileobj(reader, out, CHUNK)
            shutil.copystat(source, part)
            os.replace(part, goal)
        finally:
            part.unlink(missing_ok=True)


class WebDAVTarget:
    def __init__(self, settings: dict):
        self.url = settings["url"].rstrip("/")
        self._session = requests.Session()
        if settings.get("user"):
            self._session.auth = (settings["user"], settings.get("password") or "")
        self._session.verify = bool(settings.get("verify", True))
        self._folders = set()

    def _address(self, name: str) -> str:
        return f"{self.url}/{quote(name)}"

    def check(self):
        _check(self._session.request("PROPFIND", self.url + "/", headers={"Depth": "0"}, timeout=TIMEOUT),
               (200, 207))

    def size(self, name: str) -> Optional[int]:
        answer = self._session.head(self._address(name), timeout=TIMEOUT, allow_redirects=True)
        if answer.status_code in (404, 409):
            return None
        _check(answer)
        length = answer.headers.get("Content-Length")
        return int(length) if length else None

    def _make_folder(self, folder: str):
        if folder in ("", ".") or folder in self._folders:
            return
        self._make_folder(os.path.dirname(folder))
        # 405: it exists
        _check(self._session.request("MKCOL", self._address(folder) + "/", timeout=TIMEOUT), (200, 201, 405))
        self._folders.add(folder)

    def put(self, name: str, source: Path, progress):
        self._make_folder(os.path.dirname(name))
        with _Reader(source, progress) as reader:
            _check(self._session.put(self._address(name), data=reader, timeout=TIMEOUT))


class DropboxTarget:
    """Dropbox's own HTTP interface. The refresh token comes from ``dropbox_link`` and the code
    Dropbox shows the user; no password passes through ImSwitch."""
    API, CONTENT = "https://api.dropboxapi.com", "https://content.dropboxapi.com"

    def __init__(self, settings: dict):
        self._settings = settings
        self._folder = "/" + settings.get("folder", "").strip("/")
        self._session = requests.Session()
        self._valid_until = 0.0

    def _path(self, name: str) -> str:
        return f"{self._folder.rstrip('/')}/{name}"

    def _authorize(self):
        if time.monotonic() < self._valid_until:
            return
        answer = self._session.post(f"{self.API}/oauth2/token", timeout=TIMEOUT, data={
            "grant_type": "refresh_token", "refresh_token": self._settings["refresh_token"],
            "client_id": self._settings["app_key"]})
        if answer.status_code == 400:
            raise UploadError("Dropbox no longer accepts this connection: connect it again.")
        token = _check(answer).json()
        self._session.headers["Authorization"] = f"Bearer {token['access_token']}"
        self._valid_until = time.monotonic() + token.get("expires_in", 14400) - 600

    def check(self):
        self._authorize()
        _check(self._session.post(f"{self.API}/2/users/get_current_account", timeout=TIMEOUT))

    def size(self, name: str) -> Optional[int]:
        self._authorize()
        answer = self._session.post(f"{self.API}/2/files/get_metadata", json={"path": self._path(name)},
                                    timeout=TIMEOUT)
        return None if answer.status_code == 409 else _check(answer).json().get("size")

    def _send(self, what: str, argument: dict, data: bytes):
        self._authorize()
        answer = self._session.post(
            f"{self.CONTENT}/2/files/{what}", data=data, timeout=TIMEOUT,
            headers={"Content-Type": "application/octet-stream", "Dropbox-API-Arg": json.dumps(argument)})
        if answer.status_code == 409 and "insufficient_space" in answer.text:
            raise UploadError("The Dropbox is full.")
        return _check(answer)

    def put(self, name: str, source: Path, progress):
        commit = {"path": self._path(name), "mode": "overwrite", "mute": True}
        size = source.stat().st_size
        with _Reader(source, progress) as reader:
            if size <= CHUNK:
                self._send("upload", commit, reader.read())
                return
            session = self._send("upload_session/start", {"close": False}, reader.read(CHUNK)).json()
            offset = CHUNK
            while True:
                cursor = {"session_id": session["session_id"], "offset": offset}
                data = reader.read(CHUNK)
                if offset + len(data) >= size or not data:
                    self._send("upload_session/finish", {"cursor": cursor, "commit": commit}, data)
                    return
                self._send("upload_session/append_v2", {"cursor": cursor, "close": False}, data)
                offset += len(data)


def dropbox_link(app_key: str) -> Dict[str, str]:
    """{url, code_verifier}: at ``url`` Dropbox asks its user and shows a code for
    ``dropbox_token`` (OAuth 2 with PKCE, so no app secret is needed)."""
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return {"code_verifier": verifier, "url": "https://www.dropbox.com/oauth2/authorize?" + urlencode({
        "client_id": app_key, "response_type": "code", "token_access_type": "offline",
        "code_challenge": challenge, "code_challenge_method": "S256"})}


def dropbox_token(app_key: str, code: str, code_verifier: str) -> str:
    """The lasting token for the code that Dropbox showed."""
    answer = requests.post(f"{DropboxTarget.API}/oauth2/token", timeout=TIMEOUT, data={
        "grant_type": "authorization_code", "code": code.strip(), "client_id": app_key,
        "code_verifier": code_verifier})
    if answer.status_code == 400:
        raise UploadError("Dropbox does not accept this code. Codes work once and for a few minutes.")
    return _check(answer).json()["refresh_token"]


KINDS = {"folder": (FolderTarget, ("path",)), "webdav": (WebDAVTarget, ("url",)),
         "dropbox": (DropboxTarget, ("app_key", "refresh_token"))}


def open_target(settings: dict):
    kind, needed = KINDS.get(settings.get("kind"), (None, ()))
    if kind is None:
        raise UploadError(f"Unknown kind of target {settings.get('kind')!r}")
    missing = [key for key in needed if not settings.get(key)]
    if missing:
        raise UploadError(f"The target needs {', '.join(missing)}")
    if kind is WebDAVTarget and urlsplit(settings["url"]).scheme not in ("http", "https"):
        raise UploadError("The address starts with https:// or http://")
    return kind(settings)


# ------------------------------------------------------------------------------ where they are kept
class TargetStore:
    def __init__(self, path: Path):
        self._path = Path(path)

    def _read(self) -> Dict[str, dict]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _write(self, targets: Dict[str, dict]):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        part = self._path.with_suffix(".part")
        with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(targets, f, indent=2, ensure_ascii=False)
        os.replace(part, self._path)

    def public(self) -> List[dict]:
        """The targets without their secrets."""
        return [{"name": name, **{k: v for k, v in settings.items() if k not in SECRETS}}
                for name, settings in sorted(self._read().items())]

    def get(self, name: str) -> dict:
        try:
            return self._read()[name]
        except KeyError:
            raise UploadError(f"No upload target {name!r}") from None

    def merged(self, name: str, settings: dict) -> dict:
        """``settings`` with the secrets already known, as long as they go to the same account."""
        before = self._read().get(name, {})
        same = all(before.get(k) == settings.get(k) for k in ("kind", "url", "user", "app_key"))
        kept = {k: v for k, v in before.items() if k in SECRETS} if same else {}
        return {**kept, **{k: v for k, v in settings.items() if v not in (None, "")}}

    def set(self, name: str, settings: dict):
        self._write({**self._read(), name: settings})

    def delete(self, name: str):
        targets = self._read()
        if targets.pop(name, None) is not None:
            self._write(targets)


# --------------------------------------------------------------------------------- the upload
class UploadFile(NamedTuple):
    path: Path
    name: str       # at the target, with /
    size: int


class Uploader:
    """Sends files one after the other. ``waits()`` gives a reason to hold on (a run is going on:
    the disk and the network belong to the camera) or None."""

    def __init__(self, waits: Callable[[], Optional[str]] = lambda: None, poll_s: float = 2.0,
                 retry_s: float = 5.0):
        self._waits, self._poll_s, self._retry_s = waits, poll_s, retry_s
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status: dict = {"state": "idle"}
        self._asked = 0.0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        """{state: idle | running | waiting | done | cancelled | error, target, files, filesDone,
        skipped, bytes, bytesDone, bytesPerSecond, current, error, reason}"""
        with self._lock:
            return dict(self._status)

    def _set(self, **values):
        with self._lock:
            self._status.update(values)

    def start(self, target, label: str, files: List[UploadFile]):
        with self._lock:
            if self.running:
                raise UploadError("An upload is already running")
            self._cancel.clear()
            self._status = {
                "state": "running", "target": label, "files": len(files), "filesDone": 0, "skipped": 0,
                "bytes": sum(f.size for f in files), "bytesDone": 0, "bytesPerSecond": 0.0,
                "current": None, "error": None, "reason": None}
            self._thread = threading.Thread(target=self._run, args=(target, files), daemon=True,
                                            name="upload")
            self._thread.start()

    def cancel(self):
        self._cancel.set()

    def _hold(self):
        """Stop between two pieces: cancelled, or while something else needs the computer."""
        if self._cancel.is_set():
            raise Cancelled
        if time.monotonic() - self._asked < self._poll_s:
            return
        while reason := self._waits():
            self._set(state="waiting", reason=reason)
            if self._cancel.wait(self._poll_s):
                raise Cancelled
        self._asked = time.monotonic()
        self._set(state="running", reason=None)

    def _run(self, target, files: List[UploadFile]):
        before = 0                  # bytes of the files that are finished
        here = sent = 0             # bytes of the current file, and of all that went out
        spent, last = 0.0, 0.0      # s spent sending, without the time waited for a run

        def progress(n: int):
            nonlocal here, sent, spent, last
            here, sent = here + n, sent + n
            spent += time.monotonic() - last
            self._set(bytesDone=before + here, bytesPerSecond=sent / max(spent, 1e-3))
            self._hold()
            last = time.monotonic()

        try:
            target.check()
            for i, file in enumerate(files):
                self._set(current=file.name)
                self._hold()
                here, last = 0, time.monotonic()
                there = target.size(file.name) == file.size
                if there:
                    self._set(skipped=self.status()["skipped"] + 1)
                for attempt in range(0 if there else TRIES):
                    here, last = 0, time.monotonic()
                    try:
                        target.put(file.name, file.path, progress)
                        break
                    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                        # Wi-Fi, or the server hung up while the upload waited for a run
                        if attempt == TRIES - 1:
                            raise
                        if self._cancel.wait(self._retry_s):
                            raise Cancelled from None
                if not there and target.size(file.name) not in (None, here):
                    raise UploadError(f"{file.name} did not arrive whole")
                before += file.size
                self._set(filesDone=i + 1, bytesDone=before)
            self._set(state="done", current=None)
        except Cancelled:
            self._set(state="cancelled", reason=None)
        except (UploadError, OSError) as e:         # requests' errors are OSErrors
            self._set(state="error", reason=None, error=in_words(e))
        except Exception as e:      # anything else must not leave "running" behind
            self._set(state="error", reason=None, error=f"{type(e).__name__}: {e}")


def in_words(error: Exception) -> str:
    if isinstance(error, requests.exceptions.SSLError):
        return "The server's certificate is not trusted. Switch the check off for your own NAS."
    if isinstance(error, requests.exceptions.ConnectionError):
        return "No connection to the server. Is the address right, and is the microscope online?"
    return str(error)


__all__ = ["UploadError", "in_words", "UploadFile", "Uploader", "TargetStore", "open_target", "dropbox_link",
           "dropbox_token"]
