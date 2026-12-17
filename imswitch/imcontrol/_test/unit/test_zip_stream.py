"""Folders are sent as a ZIP that is never written to disk."""
import io
import zipfile

import pytest

from imswitch.imcontrol.model.io.zip_stream import Entry, folder_entries, zip_length, zip_stream


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "Läufe 1"
    (folder / "a.zarr" / "0").mkdir(parents=True)
    (folder / "a.zarr" / "0" / "0.0").write_bytes(b"\x01\x02" * 5000)
    (folder / "a.zarr" / ".zattrs").write_text("{}")
    (folder / "empty.csv").write_bytes(b"")
    (folder / "µ.tif").write_bytes(bytes(range(256)) * 9000)      # more than one chunk
    return folder


@pytest.mark.parametrize("limit", [None, 100, 2500, 2_000_000])
def test_the_archive_is_whole_and_as_long_as_announced(run, monkeypatch, limit):
    if limit:       # the fields for files and archives beyond 2 GiB, without such files
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", limit)
    entries = folder_entries(run)
    data = b"".join(zip_stream(entries))
    assert len(data) == zip_length(entries)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == [
            "Läufe 1/a.zarr/.zattrs", "Läufe 1/a.zarr/0/0.0", "Läufe 1/empty.csv", "Läufe 1/µ.tif"]
        assert archive.read("Läufe 1/µ.tif") == (run / "µ.tif").read_bytes()
    assert [p.name for p in run.parent.iterdir()] == ["Läufe 1"]  # nothing left beside it


def test_a_growing_file_is_cut_and_a_shrunken_one_fails(run):
    path = run / "µ.tif"
    data = b"".join(zip_stream([Entry(path, "x", 10)]))
    assert zipfile.ZipFile(io.BytesIO(data)).read("x") == path.read_bytes()[:10]
    with pytest.raises(OSError, match="shorter"):
        b"".join(zip_stream([Entry(path, "x", path.stat().st_size + 1)]))
