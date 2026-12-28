"""StorageController endpoints that copy recordings to a NAS or to Dropbox (model/upload.py)."""
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from pydantic import BaseModel

from imswitch.imcommon.model import APIExport, dirtools
from imswitch.imcontrol.controller.busy import busy_reasons
from imswitch.imcontrol.model.io.zip_stream import folder_entries
from imswitch.imcontrol.model.upload import (
    TargetStore, Uploader, UploadError, UploadFile, dropbox_link, dropbox_token, in_words,
    open_target)


class UploadTargetRequest(BaseModel):
    """A place to copy recordings to. Fields by ``kind``: ``folder`` path; ``webdav`` url, user,
    password, verify (the server's certificate, true if not given); ``dropbox`` app_key, folder, and once the code
    Dropbox showed with the code_verifier of ``getDropboxLink``."""
    name: str
    kind: str
    path: Optional[str] = None
    url: Optional[str] = None
    user: Optional[str] = None
    password: Optional[str] = None
    verify: Optional[bool] = None
    app_key: Optional[str] = None
    folder: Optional[str] = None
    code: Optional[str] = None
    code_verifier: Optional[str] = None


class UploadRequest(BaseModel):
    target: str
    paths: List[str]        # files and folders, below the data folder


def _refuse(error: Exception, status: int = 400):
    return HTTPException(status_code=status, detail=str(error))


class UploadApiMixin:

    def _init_upload(self):
        self._uploader = Uploader(waits=self._upload_waits)

    def _upload_waits(self) -> Optional[str]:
        """Why an upload holds on: the disk and the network belong to what is running."""
        reasons = busy_reasons(self._master)
        return reasons[0] if reasons else None

    @staticmethod
    def _targets() -> TargetStore:
        return TargetStore(Path(dirtools.UserFileDirs.Config) / "upload_targets.json")

    @APIExport(runInThreadpool=True)
    def getUploadTargets(self) -> List[Dict[str, Any]]:
        """Where recordings can be copied to: ``name``, ``kind`` (folder | webdav | dropbox) and the
        address. Passwords and tokens are never given back."""
        return self._targets().public()

    @APIExport(runInThreadpool=True, requestType="POST")
    def setUploadTarget(self, target: UploadTargetRequest) -> List[Dict[str, Any]]:
        """Add or change a target after trying it (400 with the reason when it does not answer).
        A password left out stays as it was. Returns ``getUploadTargets()``."""
        settings = target.model_dump(exclude={"name", "code"}, exclude_none=True)
        name = target.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Give the target a name")
        store = self._targets()
        try:
            if target.kind == "dropbox" and target.code:
                settings["refresh_token"] = dropbox_token(
                    target.app_key or "", target.code, target.code_verifier or "")
            settings.pop("code_verifier", None)
            settings = store.merged(name, settings)
            open_target(settings).check()
            store.set(name, settings)
        except UploadError as e:
            raise _refuse(e)
        except OSError as e:
            raise _refuse(in_words(e))
        return store.public()

    @APIExport(runInThreadpool=True, requestType="POST")
    def deleteUploadTarget(self, name: str) -> List[Dict[str, Any]]:
        """Forget a target and its password; what was copied there stays."""
        store = self._targets()
        store.delete(name)
        return store.public()

    @APIExport(runInThreadpool=True)
    def getDropboxLink(self, app_key: str) -> Dict[str, str]:
        """``url``: the Dropbox page on which its owner allows the access and gets a code for
        ``setUploadTarget``, together with ``code_verifier``. ``app_key`` is that of a Dropbox app
        with the rights files.content.write, files.content.read and account_info.read."""
        return dropbox_link(app_key)

    @APIExport(runInThreadpool=True, requestType="POST")
    def startUpload(self, request: UploadRequest) -> Dict[str, Any]:
        """Copy files and folders (``paths`` below the data folder) to a target, in the background.
        They keep their path below the data folder; a file that is there with the same size is
        skipped. While an acquisition runs the upload waits. 409 when one is running already."""
        base = Path(dirtools.UserFileDirs.getValidatedDataPath()).resolve()
        files: Dict[str, UploadFile] = {}
        for given in request.paths:
            path = (base / given.lstrip("/\\")).resolve()
            if not path.is_relative_to(base) or path == base or not path.exists():
                raise HTTPException(status_code=404, detail=f"{given} is not in the data folder")
            found = [(path, path.stat().st_size)] if path.is_file() else [
                (entry.path, entry.size) for entry in folder_entries(path)]
            for file, size in found:
                name = file.relative_to(base).as_posix()
                files[name] = UploadFile(file, name, size)
        if not files:
            raise HTTPException(status_code=400, detail="There are no files in the selection")
        try:
            target = open_target(self._targets().get(request.target))
        except UploadError as e:
            raise _refuse(e)
        try:
            self._uploader.start(target, request.target, list(files.values()))
        except UploadError as e:
            raise _refuse(e, 409)
        return self._uploader.status()

    @APIExport()
    def getUploadStatus(self) -> Dict[str, Any]:
        """``state`` idle | running | waiting (``reason``: an acquisition runs) | done | cancelled |
        error (``error``), ``target``, ``files``, ``filesDone``, ``skipped`` (were there already),
        ``bytes``, ``bytesDone``, ``bytesPerSecond``, ``current``."""
        return self._uploader.status()

    @APIExport(requestType="POST")
    def cancelUpload(self) -> Dict[str, Any]:
        """Stop the upload; finished files stay at the target, and a new upload goes on from there."""
        self._uploader.cancel()
        return self._uploader.status()
