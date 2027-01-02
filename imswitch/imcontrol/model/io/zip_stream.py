"""A ZIP of a folder made while it is sent: nothing is written to the microscope's disk.

The files are stored, not compressed (camera data hardly shrinks, and the Pi has better things
to do), so the length is known before the first byte and the browser can show the progress.
"""
import os
import zipfile
from pathlib import Path
from typing import Iterator, List, NamedTuple

CHUNK = 1 << 20


class Entry(NamedTuple):
    path: Path
    name: str       # in the archive, with /
    size: int       # bytes; a file that still grows is cut there


def folder_entries(folder: Path) -> List[Entry]:
    """Every file below ``folder``; names start with the folder's own name."""
    entries = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for file in sorted(files):
            path = Path(root) / file
            try:
                size = path.stat().st_size
            except OSError:
                continue        # removed meanwhile, or a broken link
            entries.append(Entry(path, path.relative_to(folder.parent).as_posix(), size))
    return entries


def _is_large(size: int) -> bool:
    return size * 1.05 > zipfile.ZIP64_LIMIT        # as ZipFile.open decides


def zip_length(entries: List[Entry]) -> int:
    """Bytes ``zip_stream`` gives for these entries."""
    limit = zipfile.ZIP64_LIMIT
    offset = directory = 0
    for entry in entries:
        name = len(entry.name.encode("utf-8"))
        wide = (2 if entry.size > limit else 0) + (1 if offset > limit else 0)
        directory += 46 + name + (4 + 8 * wide if wide else 0)
        large = _is_large(entry.size)
        offset += 30 + name + (20 if large else 0) + entry.size + (24 if large else 16)
    end = 22
    if len(entries) > zipfile.ZIP_FILECOUNT_LIMIT or offset > limit or directory > limit:
        end += 56 + 20
    return offset + directory + end


class _Sink:
    """What ZipFile writes to; it cannot seek, so sizes go behind each file."""

    def __init__(self):
        self.parts = []

    def write(self, data) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    def take(self) -> bytes:
        data, self.parts = b"".join(self.parts), []
        return data


def zip_stream(entries: List[Entry]) -> Iterator[bytes]:
    sink = _Sink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED) as archive:
        for entry in entries:
            info = zipfile.ZipInfo.from_file(entry.path, entry.name, strict_timestamps=False)
            info.file_size = entry.size
            with open(entry.path, "rb") as source, archive.open(info, "w") as target:
                left = entry.size
                while left:
                    data = source.read(min(CHUNK, left))
                    if not data:
                        raise OSError(f"{entry.name} became shorter while it was sent")
                    left -= len(data)
                    target.write(data)
                    yield sink.take()
            yield sink.take()
    yield sink.take()
