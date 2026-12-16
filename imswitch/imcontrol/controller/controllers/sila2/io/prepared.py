"""Prepared files (export ZIP parts, stitched images): written by an observable Prepare
command, read by an unobservable Fetch, deleted after sila2.preparedLifetime (DP13)."""
import os
import shutil
import threading
import time
import uuid
import zipfile
from typing import Dict, List, Optional


class PreparedStore:
    def __init__(self, root: str, lifetime_s: float):
        self.root = os.path.join(root, "_prepared")
        shutil.rmtree(self.root, ignore_errors=True)   # nothing survives a restart
        os.makedirs(self.root, exist_ok=True)
        self.lifetime = lifetime_s
        self._items: Dict[str, dict] = {}
        self._mutex = threading.Lock()

    def new(self) -> tuple:
        pid = str(uuid.uuid4())
        folder = os.path.join(self.root, pid)
        os.makedirs(folder)
        return pid, folder

    def add(self, pid: str, files: List[str]) -> dict:
        item = {"files": files, "expires": time.time() + self.lifetime,
                "bytes": sum(os.path.getsize(f) for f in files)}
        with self._mutex:
            self._items[pid] = item
        return item

    def get(self, pid: str) -> Optional[dict]:
        with self._mutex:
            item = self._items.get(pid)
        if item is None or item["expires"] < time.time():
            return None
        return item

    def janitor(self) -> None:
        now = time.time()
        with self._mutex:
            old = [pid for pid, item in self._items.items() if item["expires"] < now]
            for pid in old:
                self._items.pop(pid, None)
        for pid in old:
            shutil.rmtree(os.path.join(self.root, pid), ignore_errors=True)


def zip_parts(files: List[str], base: str, folder: str, part_size: int) -> List[str]:
    """Pack whole files into ZIP parts of at most part_size bytes (a larger file gets a part of
    its own); paths inside are relative to ``base``. Stored, not compressed (zarr chunks and
    TIFFs are compressed already)."""
    parts, current, size = [], [], 0
    for f in files:
        n = os.path.getsize(f)
        if current and size + n > part_size:
            parts.append(current)
            current, size = [], 0
        current.append(f)
        size += n
    if current or not parts:
        parts.append(current)
    out = []
    for i, group in enumerate(parts):
        path = os.path.join(folder, f"part_{i:04d}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            for f in group:
                z.write(f, os.path.relpath(f, base))
        out.append(path)
    return out
