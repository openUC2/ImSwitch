import threading
from imswitch.imcommon.framework import Worker
from imswitch.imcommon.model import dirtools, initLogger
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException, Form, Body
from pydantic import BaseModel
from pathlib import Path
from imswitch.imcontrol.model import Options
from imswitch.imcommon.model import ostools
from imswitch.imcontrol.view.guitools.ViewSetupInfo import ViewSetupInfo
import dataclasses
from typing import List
import os
import re
import shutil
from urllib.parse import quote
from fastapi.responses import FileResponse, Response, StreamingResponse
import uvicorn
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from typing import Optional
from fastapi import Request, WebSocket
from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware
import imswitch
from functools import wraps
import socket
from typing import Dict, Tuple
from imswitch import __ssl__, __httpport__, __version__
from imswitch.imcontrol.model import configfiletools
from imswitch.imcontrol.model.setup_conversion import convertSetup
from imswitch.imcontrol.model.io.zip_stream import folder_entries, zip_length, zip_stream
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from uc2rest import UC2Error
from fastapi.responses import RedirectResponse
try:
    # On-the-fly thumbnails + OME metadata for the FileManager (optional: never block startup).
    from imswitch.imcontrol.model.io import thumbnails as _thumbnails
except Exception:
    _thumbnails = None
import asyncio
from datetime import datetime
from fastapi.openapi.docs import (
    get_swagger_ui_html,
)
from fastapi.staticfiles import StaticFiles

# Import Socket.IO app from noqt framework
from imswitch.imcommon.framework.noqt import get_socket_app, set_shared_event_loop



PORT = __httpport__
IS_SSL = __ssl__
VERSION = __version__

_baseDataFilesDir = os.path.join(os.path.dirname(os.path.realpath(imswitch.__file__)), '_data')
static_dir = os.path.join(_baseDataFilesDir,  'static')
imswitchapp_dir = os.path.join(_baseDataFilesDir,  'static', 'imswitch')
images_dir =  os.path.join(_baseDataFilesDir, 'images')
app = FastAPI(root_path="/imswitch", docs_url=None, redoc_url=None)
api_router = APIRouter(prefix="/api")


class _DataStaticFiles(StaticFiles):
    """The data folder, wherever it is now.

    The folder can change while the server runs (StorageController.set_active_path, a USB
    drive that appears); a mount fixed at start-up then answers 404 for every new dataset.
    """

    def lookup_path(self, path):
        directory = dirtools.UserFileDirs.getValidatedDataPath()
        if directory != self.directory:
            self.directory, self.all_directories = directory, [directory]
        return super().lookup_path(path)


class _SPAStaticFiles(StaticFiles):
    """React build: the HTML shell is never answered with 304.

    Starlette's ETag is md5(mtime-size) and it also honours If-Modified-Since when
    If-None-Match does not match. A rebuilt index.html only swaps the hashes inside its
    bundle names (same size), so after a frontend update or rollback the browser got a 304,
    kept its old index.html, requested bundles that no longer exist and showed a blank page
    (a private window worked). The shell is ~1 kB: always send it and make the browser ask
    every time. The hashed bundles keep Starlette's normal conditional caching.
    """

    def file_response(self, full_path, stat_result, scope, status_code=200):
        if not str(full_path).endswith(".html"):
            return super().file_response(full_path, stat_result, scope, status_code)
        return FileResponse(full_path, status_code=status_code, stat_result=stat_result,
                            headers={"Cache-Control": "no-cache"})


# Mount Socket.IO app at root path for WebSocket connections
# This allows Socket.IO to handle all socket.io/* paths
socket_app = get_socket_app()
app.mount('/socket.io', socket_app)
print("Socket.IO app mounted at /socket.io")

# Mount static files and other apps
app.mount("/static", StaticFiles(directory=static_dir), name="static")  # serve static files such as the swagger UI
# serve react app; gzip sends a third of its bytes. Only here: it would hold back the live streams
try:app.mount("/ui", GZipMiddleware(_SPAStaticFiles(directory=imswitchapp_dir), compresslevel=6), name="imswitch")
except:print("Could not mount /imcontrol ui static files since directory is missing/a symlink. Please copy the react build files to:", imswitchapp_dir)
app.mount("/images", StaticFiles(directory=images_dir), name="images") # serve images for GUI
# provide data path via static files
app.mount("/data", _DataStaticFiles(directory=dirtools.UserFileDirs.getValidatedDataPath()), name="data")  # serve user data files


@app.websocket("/ws/websmlm")
async def websmlm_stream(websocket: WebSocket):
    """Frames of the running STORM acquisition for the webSMLM page (model/websmlm.py)."""
    from imswitch.imcontrol.model.websmlm import BRIDGE
    await BRIDGE.serve(websocket)


# manifests for the react app
_ui_manifests = []


if IS_SSL:
    app.add_middleware(HTTPSRedirectMiddleware)

origins = [
    "http://localhost:8001",
    "http://localhost:8000",
    "http://localhost",
    "http://localhost:8080",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _workcell_lock_guard(request: Request, call_next):
    """While a SiLA workcell holds the lock, refuse requests that move, light or start (423)."""
    from imswitch.imcontrol.model import workcell_lock
    reason = workcell_lock.http_refusal(request.url.path)
    if reason:
        return JSONResponse(status_code=423, content={"detail": reason})
    return await call_next(request)


@app.middleware("http")
async def _stage_motion_guard(request: Request, call_next):
    """While a run drives the stage, refuse manual stage moves (409, controller/busy.py). The
    run's own moves are in-process calls and do not pass here."""
    from imswitch.imcontrol.controller import busy
    detail = busy.manual_motion_refusal(request.url.path, request.query_params)
    if detail:
        return JSONResponse(status_code=409, content={"detail": detail})
    return await call_next(request)

'''Add Endpoints for Filemanager'''

# Pydantic Model for folder creation
class CreateFolderRequest(BaseModel):
    name: str
    parentId: Optional[str] = None


class CopyMoveRequest(BaseModel):
    sourceIds: List[str]
    destinationId: Optional[str] = None


class RenameRequest(BaseModel):
    id: str
    newName: str


class DeleteRequest(BaseModel):
    ids: List[str]

@api_router.get("/version")
def get_version():
    """
    Returns the current version of the ImSwitch server.
    """
    return {"version": VERSION}

@api_router.get("/scanNetwork")
def scan_network(timeout: float = 0.4):
    """
    Finds ImSwitch servers in this server's own subnets (each cut to a /24): every host
    is tried on ports 80 and 8001, `timeout` (s) per TCP connect, then GET
    /imswitch/api/version. Takes about 2 s per subnet; moves and lights nothing.
    Returns {networks: ["192.168.1.0/24"], instances: [{url, host, port, version, hostname}]},
    `url` with scheme and without port, as the connection settings store it.
    """
    from imswitch.imcontrol.model import network_scan
    return network_scan.scan(timeout=min(max(timeout, 0.05), 3.0))

@api_router.get("/getAvailableControllers")
def get_available_controllers() -> Dict[str, List[str]]:
    """
    Returns a list of available controllers in the ImSwitch server.
    """
    from imswitch import __available_controllers__
    controllers = list(__available_controllers__)
    return {"availableControllers": controllers}

# Storage Management API Endpoints are now handled via APIExport in StorageController
# The controller is automatically initialized by MasterController


# Create a Folder
@api_router.post("/FileManager/folder")
def create_folder(body: CreateFolderRequest):
    """
    Create a folder using JSON payload. Expects: {"name": "folder_name", "parentId": "/path/to/parent"}
    """
    name = body.name
    parent_id = body.parentId or ""
    
    if not name:
        raise HTTPException(status_code=400, detail="Folder name is required")
    
    # Resolve folder path safely (prevent path traversal)
    base_path = _get_base_path()
    _validate_simple_name(name, "folder name")
    parent_path = _safe_resolve_path(base_path, parent_id or "")
    folder_path = (parent_path / name).resolve()
    if not folder_path.is_relative_to(base_path):
        raise HTTPException(status_code=400, detail="Invalid folder path")

    # Check if folder already exists
    if folder_path.exists():
        raise HTTPException(status_code=400, detail="Folder already exists")

    # Create folder
    try:
        folder_path.mkdir(parents=True, exist_ok=True)
        
        # Return full folder metadata matching list_folder structure
        return _build_item_metadata(folder_path, base_path, is_dir_override=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class FileSystemItem(BaseModel):
    name: str
    isDirectory: bool
    path: str
    size: int = None
    mimeType: str = None


def _validate_simple_name(value: str, label: str) -> None:
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label}")


def _get_base_path() -> Path:
    return Path(dirtools.UserFileDirs.getValidatedDataPath()).resolve()


def _safe_resolve_path(base_path: Path, relative_path: str) -> Path:
    if relative_path is None:
        relative_path = ""
    relative_path = relative_path.lstrip("/")
    if ":" in relative_path:
        raise HTTPException(status_code=400, detail="Invalid path")
    rel_path_obj = Path(relative_path)
    if rel_path_obj.is_absolute() or rel_path_obj.anchor or rel_path_obj.drive:
        raise HTTPException(status_code=400, detail="Invalid path")
    resolved = (base_path / rel_path_obj).resolve()
    if not resolved.is_relative_to(base_path):
        raise HTTPException(status_code=400, detail="Invalid path")
    return resolved


def _make_rel_path(base_path: Path, target_path: Path) -> str:
    return f"/{os.path.relpath(target_path, base_path).replace(os.path.sep, '/')}"


def _build_item_metadata(path: Path, base_path: Path, is_dir_override: Optional[bool] = None) -> Dict:
    stat_info = path.stat()
    is_dir = path.is_dir() if is_dir_override is None else is_dir_override
    rel_path = _make_rel_path(base_path, path)
    preview_url = None if is_dir else f"/preview{rel_path}"

    # Image detection so the grid can show a thumbnail (note: *.zarr is a directory).
    is_image, image_type = (False, None)
    if _thumbnails is not None:
        try:
            is_image, image_type = _thumbnails.is_image(str(path))
        except Exception:
            is_image, image_type = (False, None)

    return {
        "name": path.name,
        "isDirectory": is_dir,
        "path": rel_path,
        "_id": rel_path,
        "size": None if is_dir else stat_info.st_size,
        "filePreviewPath": preview_url,
        "thumbnailPath": f"/thumbnail{rel_path}" if is_image else None,
        "isImage": is_image,
        "imageType": image_type,
        "modifiedTime": stat_info.st_mtime,
    }


def _unique_destination(dest_dir: Path, name: str) -> Path:
    base = Path(name)
    stem = base.stem
    suffix = base.suffix
    for index in range(0, 1000):
        if index == 0:
            candidate = f"{stem} (copy){suffix}"
        else:
            candidate = f"{stem} (copy {index + 1}){suffix}"
        dest = dest_dir / candidate
        if not dest.exists():
            return dest
    raise HTTPException(status_code=409, detail="Too many copy name conflicts")


def list_folder(directory: Path, base_path: Path, offset: int = 0,
                limit: int = 0) -> Tuple[List[Dict], int]:
    """One page of the files and folders directly in ``directory`` (newest first) and how many
    there are.

    One level and one page at a time: listing a data folder with every subfolder took seconds
    and megabytes. Sorting needs one stat per entry; only the page (``limit`` 0 = all) gets the
    full metadata. A ``*.zarr`` store is one entry; listing the store shows its content.
    """
    entries = []
    with os.scandir(directory) as it:
        for entry in it:
            try:
                entries.append((entry.stat().st_mtime, entry.path))
            except OSError:
                continue  # removed while listing, or a broken link
    entries.sort(reverse=True)
    page = entries[offset:offset + limit] if limit > 0 else entries[offset:]
    items = []
    for _, path in page:
        try:
            items.append(_build_item_metadata(Path(path), base_path))
        except OSError:
            continue
    return items, len(entries)



@api_router.get("/FileManager/preview/{file_path:path}")
def preview_file(file_path: str):
    """
    Provides file previews by serving the file from disk.
    - `file_path` is the relative path to the file within dirtools.UserFileDirs.getValidatedDataPath().
    """
    # Resolve the absolute file path safely
    base_path = _get_base_path()
    absolute_path = _safe_resolve_path(base_path, file_path)

    # Check if the file exists and is a file
    if not absolute_path.exists() or not absolute_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # Optionally: Prevent serving unsupported file types
    unsupported_extensions = [".js"]
    if absolute_path.suffix in unsupported_extensions:
        raise HTTPException(status_code=400, detail="File type not supported for preview")

    # Serve the file
    return FileResponse(absolute_path, filename=absolute_path.name)


@api_router.get("/FileManager/thumbnail/{file_path:path}")
def thumbnail_file(file_path: str, size: int = 256):
    """Serve a small cached JPEG thumbnail for an image file/store.

    Generated on first request and cached outside the data folder; subsequent requests
    are served from cache. Supports OME-TIFF, OME-Zarr, plain TIFF and standard images.
    """
    if _thumbnails is None:
        raise HTTPException(status_code=503, detail="Thumbnail service unavailable")
    base_path = _get_base_path()
    absolute_path = _safe_resolve_path(base_path, file_path)
    if not absolute_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    is_image, _ = _thumbnails.is_image(str(absolute_path))
    if not is_image:
        raise HTTPException(status_code=415, detail="Not a previewable image")
    size = max(16, min(2048, int(size)))
    try:
        thumb_path = _thumbnails.get_thumbnail(str(absolute_path), size)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Thumbnail generation failed: {e}")
    return FileResponse(
        thumb_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@api_router.get("/FileManager/metadata/{file_path:path}")
def metadata_file(file_path: str):
    """Return OME/NGFF metadata (pixel size, channels, dimensions, ...) as JSON."""
    if _thumbnails is None:
        raise HTTPException(status_code=503, detail="Metadata service unavailable")
    base_path = _get_base_path()
    absolute_path = _safe_resolve_path(base_path, file_path)
    if not absolute_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        return _thumbnails.extract_metadata(str(absolute_path))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=200)


@api_router.get("/FileManager/tiffzarr/{file_path:path}")
def tiff_as_zarr(file_path: str):
    """One key of a TIFF read as a Zarr v2 store (NGFF 0.4), e.g. ``run/a.ome.tif/0/.zarray``.

    ``file_path`` is the TIFF relative to the data folder plus the store key (``.zattrs``,
    ``<level>/.zarray``, ``<level>/<chunk>``). The dataset viewer opens OME-TIFF through this;
    one chunk is one TIFF tile, sent uncompressed.
    """
    from imswitch.imcontrol.model.aufgaben import tiffzarr
    match = re.match(r"(.+?\.tiff?)/(.+)$", file_path, re.IGNORECASE)
    tiff = _safe_resolve_path(_get_base_path(), match.group(1)) if match else None
    if tiff is None or not tiff.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        content = tiffzarr.read(tiff, match.group(2))
    except KeyError:
        raise HTTPException(status_code=404, detail="No such key")
    except Exception as e:                    # a layout the reader does not handle, a codec
        raise HTTPException(status_code=415, detail=str(e))
    is_json = match.group(2).rsplit("/", 1)[-1].startswith(".z")
    return Response(content, media_type="application/json" if is_json else "application/octet-stream")


_IMAGE_SUFFIXES = (".zarr", ".ome.tif", ".ome.tiff")


def find_datasets(directory: Path, base_path: Path, limit: int = 2000) -> List[Dict]:
    """Every *.zarr folder and *.ome.tif(f) file below ``directory``, newest first.

    It never walks into a zarr store, so it stays fast on a data folder with millions of
    chunk files. Hidden names are left out: the canvas a running scan still fills, and
    the "._" files macOS leaves on a USB drive.
    """
    found = []
    for root, dirs, files in os.walk(directory):
        root_path = Path(root)
        names = [d for d in dirs if d.endswith(".zarr")]
        names += [f for f in files if f.lower().endswith(_IMAGE_SUFFIXES[1:])]
        for name in [n for n in names if not n.startswith(".")]:
            path = root_path / name
            found.append({
                "name": name,
                "path": _make_rel_path(base_path, path),
                "folder": _make_rel_path(base_path, root_path),
                "format": "zarr" if name.endswith(".zarr") else "tiff",
                "modifiedTime": path.stat().st_mtime,
            })
        dirs[:] = [d for d in dirs if not d.endswith(".zarr") and not d.startswith(".")]
    found.sort(key=lambda item: item["modifiedTime"], reverse=True)
    return found[:limit]


@api_router.get("/FileManager/datasets")
def get_datasets(path: str = "", limit: int = 2000):
    """OME-Zarr stores and OME-TIFF files below ``path`` (relative to the data folder)."""
    base_path = _get_base_path()
    directory = _safe_resolve_path(base_path, path)
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="Path not found")
    return find_datasets(directory, base_path, limit)


@api_router.get("/FileManager/")
def get_items(response: Response, path: str = "", offset: int = 0, limit: int = 0):
    """Files and folders directly in ``path`` (relative to the data folder), newest first.

    ``offset``/``limit`` page the list (``limit`` 0: all of it); the ``X-Total-Count`` header
    gives the number of entries in the folder. Subfolders are listed by their own request.
    """
    base_path = _get_base_path()
    directory = _safe_resolve_path(base_path, path)
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="Path not found")
    items, total = list_folder(directory, base_path, max(offset, 0), max(limit, 0))
    response.headers["X-Total-Count"] = str(total)
    # the UI may be served from another origin (dev server, remote host)
    response.headers["Access-Control-Expose-Headers"] = "X-Total-Count"
    return items

@api_router.post("/FileManager/upload")
def upload_file(file: UploadFile = File(...), parentId: Optional[str] = Form(None)):
    """
    Upload a file to the specified target directory.
    - `file`: The file being uploaded.
    - `parentId`: The relative path (folder ID) where the file should be uploaded.
    """
    # Resolve target directory
    _validate_simple_name(file.filename, "file name")
    base_path = _get_base_path()
    upload_dir = _safe_resolve_path(base_path, parentId or "")
    upload_dir.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist

    # Save the uploaded file
    file_location = upload_dir / file.filename
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Return full file metadata matching list_folder structure
    return _build_item_metadata(file_location, base_path, is_dir_override=False)

# Copy File(s) or Folder(s)
@api_router.post("/FileManager/copy")
def copy_item(body: CopyMoveRequest):
    """Copy files or folders. Expects JSON body: {"sourceIds": ["path1", ...], "destinationId": "dest_path"}"""
    source_ids = body.sourceIds
    destination_id = body.destinationId or ""
    
    if not source_ids:
        raise HTTPException(status_code=400, detail="No source items provided")
    
    base_path = _get_base_path()
    dest_dir = _safe_resolve_path(base_path, destination_id or "")
    if destination_id and not dest_dir.exists():
        raise HTTPException(status_code=404, detail="Destination not found")
    if dest_dir.exists() and not dest_dir.is_dir():
        raise HTTPException(status_code=400, detail="Destination is not a folder")
    
    copied_items = []
    for source_id in source_ids:
        src = _safe_resolve_path(base_path, source_id)
        if not src.exists():
            raise HTTPException(status_code=404, detail=f"Source '{source_id}' not found")
        
        dest = dest_dir / src.name
        if dest.exists():
            dest = _unique_destination(dest_dir, src.name)
        
        if src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)
        copied_items.append(_make_rel_path(base_path, dest))
    
    return {"message": "Item(s) copied successfully", "destinations": copied_items}


# Move File(s) or Folder(s)
@api_router.put("/FileManager/move")
def move_item(body: CopyMoveRequest):
    """Move files or folders. Expects JSON body: {"sourceIds": ["path1", ...], "destinationId": "dest_path"}"""
    source_ids = body.sourceIds
    destination_id = body.destinationId or ""
    
    if not source_ids:
        raise HTTPException(status_code=400, detail="No source items provided")
    
    base_path = _get_base_path()
    dest_dir = _safe_resolve_path(base_path, destination_id or "")
    if destination_id and not dest_dir.exists():
        raise HTTPException(status_code=404, detail="Destination not found")
    if dest_dir.exists() and not dest_dir.is_dir():
        raise HTTPException(status_code=400, detail="Destination is not a folder")
    
    moved_items = []
    for source_id in source_ids:
        src = _safe_resolve_path(base_path, source_id)
        if not src.exists():
            raise HTTPException(status_code=404, detail=f"Source '{source_id}' not found")
        
        dest = dest_dir / src.name
        shutil.move(src, dest)
        moved_items.append(_make_rel_path(base_path, dest))
    
    return {"message": "Item(s) moved successfully", "destinations": moved_items}


# Rename a File or Folder
@api_router.patch("/FileManager/rename")
def rename_item(body: RenameRequest):
    """Rename a file or folder. Expects JSON body: {"id": "path", "newName": "new_name"}"""
    file_id = body.id
    new_name = body.newName
    
    _validate_simple_name(new_name, "new name")
    base_path = _get_base_path()
    src = _safe_resolve_path(base_path, file_id)
    new_path = (src.parent / new_name).resolve()
    if not new_path.is_relative_to(base_path):
        raise HTTPException(status_code=400, detail="Invalid new path")
    
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    
    src.rename(new_path)
    return {"message": "Item renamed successfully", "new_path": str(new_path)}


# Delete File(s) or Folder(s)
@api_router.delete("/FileManager")
def delete_item(body: DeleteRequest):
    """Delete files or folders. Expects JSON body: {"ids": ["path1", "path2"]}"""
    paths = body.ids
    if not paths:
        raise HTTPException(status_code=400, detail="No paths provided")
    
    base_path = _get_base_path()
    deleted_items = []
    for path in paths:
        if path is None:
            continue
        target = _safe_resolve_path(base_path, path)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Path '{path}' not found")
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        deleted_items.append(_make_rel_path(base_path, target))
    return {"message": "Item(s) deleted successfully", "deleted": deleted_items}


#  Download File(s) or Folder(s)
@api_router.get("/FileManager/download/{path:path}")
def download_file(path: str):
    """A file as it is (also in parts: HTTP ranges), a folder as a ZIP made while it is sent."""
    target = _safe_resolve_path(_get_base_path(), path)
    if not target.exists():
        raise HTTPException(status_code=404, detail="File/Folder not found")
    if target.is_file():
        return FileResponse(str(target), filename=target.name)
    entries = folder_entries(target)
    return StreamingResponse(
        zip_stream(entries), media_type="application/zip", headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(target.name)}.zip",
            "Content-Length": str(zip_length(entries)),
        })


@api_router.get("/FileManager/files")
def get_folder_files(path: str = ""):
    """Every file below the folder ``path`` (relative to the data folder), to download them one
    by one: [{path, size}], the path relative to the data folder, the size in bytes."""
    base_path = _get_base_path()
    folder = _safe_resolve_path(base_path, path)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Path not found")
    return [{"path": _make_rel_path(base_path, entry.path), "size": entry.size}
            for entry in folder_entries(folder)]


# Custom exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Parsing of Request failed. Please check your submission format.",
            "errors": exc.errors()
        },
    )


# A move, a Stop or a homing that was refused, by ImSwitch or by the board
@app.exception_handler(StageLimitError)
async def stage_limit_handler(request: Request, exc: StageLimitError):
    return JSONResponse(status_code=409, content={"detail": {"reason": exc.reason, "message": str(exc)}})


# Anything else a UC2 board refused, or did not answer
@app.exception_handler(UC2Error)
async def board_error_handler(request: Request, exc: UC2Error):
    initLogger("ImSwitchServer").warning(f"{request.url.path}: {exc}")
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# Redirect root URL "/" to "/imswitch"
@app.get("/", include_in_schema=False)
async def root_redirect(request: Request):
    root_path = request.scope.get("root_path")
    return RedirectResponse(url=root_path+"/ui/index.html")
class ServerThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.server = None
        # On Windows, force the SelectorEventLoopPolicy *before* the
        # loop is constructed.
        #
        # Python 3.8+ defaults to ``ProactorEventLoop`` on Windows. That
        # loop is mostly fine for HTTP, but the python-socketio +
        # uvicorn + websockets stack has a long tail of issues with it
        # (slow websocket upgrades, occasional drop-back to long-poll,
        # buffered frame writes that translate into hundreds of ms
        # latency at high frame rates). Symptom: live stream from a Pi
        # 5 to a Chrome browser running on Windows hits 3–4 FPS while
        # the same backend feeding a Chrome on macOS/Linux runs at
        # 20–30 FPS, and even loopback (frontend + backend on the same
        # Windows host) shows >1 s latency.
        #
        # ``WindowsSelectorEventLoopPolicy`` is the recommended fix and
        # carries no downsides for our workload (no Unix-domain sockets
        # or named pipes are used).
        import sys
        if sys.platform == "win32":
            try:
                asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
                print("Set asyncio policy: WindowsSelectorEventLoopPolicy "
                      "(fixes socket.io ws latency on Windows)")
            except Exception as e:
                print(f"Could not set WindowsSelectorEventLoopPolicy: {e}")
        # Create a new asyncio event loop for the server
        self._asyncio_loop = asyncio.new_event_loop()
        # Store reference in imswitch module for global access
        imswitch._asyncio_loop_imswitchserver = self._asyncio_loop

    def run(self):
        try:
            # Set the event loop for this thread
            asyncio.set_event_loop(self._asyncio_loop)

            # Configure the shared event loop for signal emission
            set_shared_event_loop(self._asyncio_loop)
            print("Shared event loop configured for Socket.IO and FastAPI")
            # Confirm that the WindowsSelectorEventLoopPolicy we set in
            # __init__ is actually still in effect by the time we run.
            # uvicorn >=0.36 has been known to override this — if you
            # see ``ProactorEventLoop`` in this line on Windows your
            # streaming will be slow regardless of how big MAX_FRAME_LAG
            # is, and the fix is to either downgrade uvicorn or pass
            # ``loop="asyncio"`` here. (We pass an event-loop instance
            # below, which should sidestep uvicorn's selection — this
            # print is the proof.)
            print(f"Server event loop: {type(self._asyncio_loop).__name__}")

            # Create Uvicorn config with the shared event loop.
            #
            # ``ws="websockets"`` forces the C-accelerated ``websockets``
            # library if it's installed (defaults to ``auto`` which can
            # silently fall back to the pure-Python ``wsproto``). On
            # Windows that fallback combined with ProactorEventLoop
            # (until we set Selector above) is what tanks the streaming
            # FPS. ``websockets`` is a hard dependency of python-socketio
            # so it's available.
            config = uvicorn.Config(
                app,
                host="0.0.0.0",
                port=PORT,
                ssl_keyfile=os.path.join(_baseDataFilesDir, "ssl", "key.pem") if IS_SSL else None,
                ssl_certfile=os.path.join(_baseDataFilesDir, "ssl", "cert.pem") if IS_SSL else None,
                loop=self._asyncio_loop,  #loop="none",  # Use "none" to let us manage the loop # TODO: This is not yet complete
                ws="websockets",
                log_level="info" # no debugging for now "error"
            )

            # Create server instance
            self.server = uvicorn.Server(config)

            # Run the server using the existing event loop
            self._asyncio_loop.run_until_complete(self.server.serve())
        except Exception as e:
            print(f"Couldn't start server (ImSwitchServer): {e}")
        finally:
            # Clean up the event loop
            try:
                self._asyncio_loop.close()
            except Exception as e:
                print(f"Error closing event loop: {e}")

    def stop(self):
        if self.server:
            self.server.should_exit = True
            # Schedule shutdown in the event loop
            if self._asyncio_loop and self._asyncio_loop.is_running():
                asyncio.run_coroutine_threadsafe(self.server.shutdown(), self._asyncio_loop)
            print("Server is stopping...")


def includeAPIRoute(router: APIRouter, path: str, func):
    """Register an APIExport-decorated function on ``router`` at ``path``.

    How FastAPI runs the handler follows from the wrapper type:
    - ``asyncExecution`` exports are coroutines and are awaited on the event loop.
    - Synchronous POST exports, and synchronous GET exports flagged with
      ``runInThreadpool``, get a plain ``def`` wrapper, which FastAPI runs in its
      worker threadpool, so a slow call does not stall other requests.
    - Other synchronous GET exports get an ``async def`` wrapper and therefore
      run on the event loop thread. Code relies on that (DebugController
      captures the running loop from its GET endpoints, and GET handlers have
      always been serialised against each other), so it stays the default.
    """
    isPost = getattr(func, '_APIRequestType', "GET") == "POST"
    route = router.post(path) if isPost else router.get(path)  # TODO: Perhaps we want POST instead?

    if getattr(func, '_APIAsyncExecution', False):
        @route
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)  # sometimes we need to return a future
    elif isPost or getattr(func, '_APIRunInThreadpool', False):
        @route
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
    else:
        @route
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
    return wrapper


class ImSwitchServer(Worker):

    def __init__(self, api, uiapi, setupInfo):
        super().__init__()

        self._api = api
        self._uiapi = uiapi
        self._paused = False
        self._canceled = False

        self.__logger =  initLogger(self)


    def moveToThread(self, thread) -> None:
        return super().moveToThread(thread)

    def run(self):
        # serve the fastapi
        self.createAPI()
        # Note(ethanjli): all FastAPI path operations must be added before we call `include_router`!
        app.include_router(api_router)

        # To operate remotely we need to provide https
        # openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365
        # uvicorn your_fastapi_app:app --host 0.0.0.0 --port 8001 --ssl-keyfile=./key.pem --ssl-certfile=./cert.pem

        # Create and start the server thread
        self.server_thread = ServerThread()
        self.server_thread.start()


    def stop(self):
        self.__logger.debug("Stopping ImSwitchServer")
        try:
            self.server_thread.stop()
            #self.server_thread.join()
        except Exception as e:
            self.__logger.error("Couldn't stop server: "+str(e))

    def get_ip(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            IP = s.getsockname()[0]
        except Exception:
            IP = '127.0.0.1'
        finally:
            s.close()
        return IP

    @api_router.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html(request: Request):
        root_path = request.scope.get("root_path")
        return get_swagger_ui_html(
            openapi_url=root_path+app.openapi_url,
            title=app.title + " - ImSwitch Swagger UI",
            oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
            swagger_js_url=root_path+"/static/swagger-ui-bundle.js",
            swagger_css_url=root_path+"/static/swagger-ui.css",
        )

    @api_router.get("/jupyternotebookurl")
    def get_jupyter_notebook_url():
        """
        Returns where the Jupyter Lab server can be reached.

        `url` is the address the notebook module reported at startup (the
        server's own LAN IP), which is only useful to a browser that can reach
        that IP. `port` and `path` let the caller rebuild the address against
        whatever host it is already talking to: behind Caddy (Docker) the path
        is proxied on the API port, on a plain local instance Jupyter is only
        reachable on its own port. `token` opens it (Jupyter never runs without one unless
        the operator set IMSWITCH_JUPYTER_TOKEN to ""); the UI adds it as ?token=.
        """
        from imswitch.config import get_config
        config = get_config()

        path = "/jupyter/"
        # config.jupyter_url is set by imnotebook once the server is up; it
        # still holds the "localhost" placeholder if the module never started.
        jupyter_url = config.jupyter_url
        if not isinstance(jupyter_url, str) or not jupyter_url.startswith("http"):
            jupyter_url = f"http://localhost:{config.jupyter_port}{path}"

        try:
            from imswitch.imnotebook.view.notebook_process import jupyter_token
            token = jupyter_token()
        except Exception:   # notebook module not installed
            token = ""
        return {"url": jupyter_url, "port": config.jupyter_port, "path": path, "token": token}

    @api_router.get("/plugins")
    def get_plugins():
        """
        Returns a list of available plugins
        """
        plugins = []
        for f in _ui_manifests:
            plugin = f
            plugins.append(plugin)
        return {"plugins": plugins}

    @api_router.get("/hostname")
    def get_hostname():
        """
        Returns the hostname of the server.
        """
        hostname = socket.gethostname()
        return {"hostname": hostname}


    def createAPI(self):
        api_dict = self._api._asdict()
        functions = api_dict.keys()

        def includeAPI(str, func):
            return includeAPIRoute(api_router, str, func)

        def includeUIAPI(str, func):
            # based on UIExport decorator, only get is supported


            if hasattr(func, '_UIExport') and func._UIExport:
                @app.get(str)
                @wraps(func)
                async def wrapper(*args, **kwargs):
                    return func(*args, **kwargs)
            else:
                @app.get(str)
                @wraps(func)
                async def wrapper(*args, **kwargs):
                    return func(*args, **kwargs)
            return wrapper

        # add APIExport decorated functions to the fastAPI
        for f in functions:
            func = api_dict[f]
            if hasattr(func, 'module'):
                module = func.module
            else:
                module = func.__module__.split('.')[-1]
            self.func = includeAPI("/"+module+"/"+f, func)

        # add UIExport decorated functions to the fastAPI under /externUI
        if self._uiapi is None: return # we are on QT mode
        uiapi_dict = self._uiapi._asdict()
        functions = uiapi_dict.keys()
        for f in functions:
            func = uiapi_dict[f]
            if hasattr(func, 'module'):
                module = func.module
            else:
                module = func.__module__.split('.')[-1]
            meta = getattr(func, "_ui_meta", None)
            mount = f"/plugin/{meta['name']}"
            # self.func = includeUIAPI(mount, func)
            _ui_manifests.append({
                "name": meta["name"],
                "icon": meta["icon"],
                "path": meta["path"],
                "exposed": "Widget",
                "scope": "lightsheet_plugin",
                "url": os.path.join(mount,"index.html"),
                "remote": os.path.join(mount,"remoteEntry.js")
            })
            # only if the mount exists:
            self.__logger.debug(f"Mounting {mount} to {os.path.join(meta['path'])}")
            if os.path.exists(os.path.join(meta["path"])):
                app.mount(
                    mount,
                    StaticFiles(directory=os.path.join(meta["path"])),
                    name=meta["name"],
                )

    @api_router.get("/UC2ConfigController/is_connected")
    def is_connected():
        return True
    
    @api_router.get("/UC2ConfigController/getDiskUsage")
    def getDiskUsage():
        return dirtools.getDiskusage()

    # The reason why it's still called UC2ConfigController is because we don't want to change the API
    @api_router.get("/UC2ConfigController/returnAvailableSetups")
    def returnAvailableSetups():
        """
        Returns a list of available setups in the config file.
        """
        _, _ = configfiletools.loadOptions()
        setup_list = configfiletools.getSetupList()
        # sort list alphabetically
        setup_list.sort()
        return {"available_setups": setup_list}

    @api_router.get("/UC2ConfigController/getCurrentSetupFilename")
    def getCurrentSetupFilename() -> Dict[str, str]:
        """
        Returns the current setup filename.
        """
        options, _ = configfiletools.loadOptions()
        current_setup = options.setupFileName or imswitch.DEFAULT_SETUP_FILE or ""
        return {"current_setup": current_setup}


    @api_router.get("/UC2ConfigController/readSetupFile")
    def readSetupFile(setupFileName: str=None) -> dict:
        '''Reads the setup file. If setupFileName is None, reads the current setup file.'''
        if setupFileName is None:
            # get current setup file name
            options, _ = configfiletools.loadOptions()
            setupFileName = options.setupFileName
        if setupFileName.split("/")[-1] not in configfiletools.getSetupList():
            print(f"Setup file {setupFileName} does not exist.")
            raise HTTPException(status_code=404, detail=f"Setup file {setupFileName} does not exist.")
        mOptions = Options(setupFileName=setupFileName)
        setup_dict = configfiletools.loadSetupInfo(mOptions, ViewSetupInfo)
        return setup_dict.to_dict()

    @api_router.post("/UC2ConfigController/writeNewSetupFile")
    def writeNewSetupFile(setupFileName: str, setupDict: dict, setAsCurrentConfig: bool = True, restart: bool = False, overwrite: bool = False) -> str:
        '''Writes a new setup file. and set as new setup file if needed on next boot.'''
        if setupFileName is None:
            raise HTTPException(status_code=400, detail="No setup file name provided.")
        if setupFileName in configfiletools.getSetupList() and not overwrite:
            print(f"Setup file {setupFileName} already exists.")
            raise HTTPException(status_code=409, detail=f"Setup file {setupFileName} already exists.")
        mOptions = Options(
            setupFileName=setupFileName
        )
        setupInfo = ViewSetupInfo.from_dict(convertSetup(setupDict))
        configfiletools.saveSetupInfo(mOptions, setupInfo)
        if setAsCurrentConfig:
            options, _ = configfiletools.loadOptions()
            options = dataclasses.replace(options, setupFileName=setupFileName)
            configfiletools.saveOptions(options)
        if restart:
            ostools.restartSoftware(forceConfigFile=not setAsCurrentConfig)
        return f"Setup file {setupFileName} written successfully."

    @api_router.get("/UC2ConfigController/setSetupFileName")
    def setSetupFileName(setupFileName: str, restartSoftware: bool=False) -> str:
        '''Sets the setup file name in the options file.'''
        if setupFileName is  None:
            return "No setup file name provided."
        if setupFileName not in configfiletools.getSetupList():
            print(f"Setup file {setupFileName} does not exist.")
            return f"Setup file {setupFileName} does not exist."
        options, _ = configfiletools.loadOptions()
        options = dataclasses.replace(options, setupFileName=setupFileName)
        configfiletools.saveOptions(options)
        if restartSoftware:
            ostools.restartSoftware()
        return f"Setup file {setupFileName} set successfully."

    # Log file management endpoints
    @api_router.get("/LogController/listLogFiles")
    def list_log_files() -> Dict[str, List[Dict[str, str]]]:
        """
        Returns a list of available log files in alphanumerical order.
        """
        from imswitch.imcommon.model import get_log_folder
        log_folder = get_log_folder()

        if not os.path.exists(log_folder):
            return {"log_files": []}

        log_files = []
        for filename in os.listdir(log_folder):
            if filename.endswith('.log'):
                file_path = os.path.join(log_folder, filename)
                file_stat = os.stat(file_path)
                log_files.append({
                    'filename': filename,
                    'size': str(file_stat.st_size),
                    'modified': datetime.fromtimestamp(file_stat.st_mtime).isoformat(),
                    'path': file_path
                })

        # Sort alphanumerically by filename
        log_files.sort(key=lambda x: x['filename'])

        return {"log_files": log_files}

    @api_router.get("/LogController/downloadLogFile")
    def download_log_file(filename: str):
        """
        Download a specific log file.
        """
        from imswitch.imcommon.model import get_log_folder
        log_folder = get_log_folder()

        # Security: prevent directory traversal
        if '..' in filename or '/' in filename or '\\' in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")

        file_path = os.path.join(log_folder, filename)

        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Log file not found")

        if not os.path.isfile(file_path):
            raise HTTPException(status_code=400, detail="Not a file")

        return FileResponse(file_path, filename=filename, media_type='text/plain')


# Copyright (C) 2020-2024 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
