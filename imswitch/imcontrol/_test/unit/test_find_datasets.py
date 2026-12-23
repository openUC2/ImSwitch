"""The OME-Zarr viewer lists datasets with find_datasets: it must not walk into zarr stores."""
from pathlib import Path

from imswitch.imcontrol.controller.server.ImSwitchServer import find_datasets


def test_lists_zarr_stores_and_ome_tiffs_without_entering_stores(tmp_path: Path):
    run = tmp_path / "Aufgaben" / "20261118_214930_job"
    (run / "ra_0000_img.ome.zarr" / "0" / "0").mkdir(parents=True)
    (run / "ra_0000_img.ome.zarr" / "nested.zarr").mkdir()     # inside a store: not listed
    (run / "ra_0000_img.ome.tif").write_bytes(b"")
    (run / "job.json").write_text("{}")
    (tmp_path / ".hidden" / "x.zarr").mkdir(parents=True)
    (run / ".canvas.ome.zarr").mkdir()                         # what a running scan still fills
    (run / "._ra_0000_img.ome.tif").write_bytes(b"")           # left by macOS on a USB drive

    items = find_datasets(tmp_path, tmp_path)

    assert sorted(i["path"] for i in items) == [
        "/Aufgaben/20261118_214930_job/ra_0000_img.ome.tif",
        "/Aufgaben/20261118_214930_job/ra_0000_img.ome.zarr",
    ]
    assert {i["folder"] for i in items} == {"/Aufgaben/20261118_214930_job"}
    assert {i["format"] for i in items} == {"zarr", "tiff"}


def test_file_list_shows_one_level_and_a_zarr_store_as_one_folder(tmp_path: Path):
    from imswitch.imcontrol.controller.server.ImSwitchServer import list_folder
    store = tmp_path / "run" / "img.ome.zarr"
    (store / "0" / "0").mkdir(parents=True)
    (store / "0" / "0" / "0").write_bytes(b"")
    (tmp_path / "run" / "job.json").write_text("{}")

    assert [i["path"] for i in list_folder(tmp_path, tmp_path)[0]] == ["/run"]
    run, total = list_folder(tmp_path / "run", tmp_path)
    assert sorted(i["path"] for i in run) == ["/run/img.ome.zarr", "/run/job.json"]
    assert total == 2
    # asked for the store itself, its content is listed
    assert [i["path"] for i in list_folder(store, tmp_path)[0]] == ["/run/img.ome.zarr/0"]


def test_file_list_pages_newest_first(tmp_path: Path):
    import os
    from imswitch.imcontrol.controller.server.ImSwitchServer import list_folder
    for i in range(5):
        (tmp_path / f"f{i}.txt").write_text("x")
        os.utime(tmp_path / f"f{i}.txt", (1000 + i, 1000 + i))

    first, total = list_folder(tmp_path, tmp_path, offset=0, limit=2)
    rest, _ = list_folder(tmp_path, tmp_path, offset=2, limit=10)

    assert total == 5
    assert [i["name"] for i in first] == ["f4.txt", "f3.txt"]
    assert [i["name"] for i in rest] == ["f2.txt", "f1.txt", "f0.txt"]


def test_data_mount_follows_a_changed_data_folder(tmp_path: Path, monkeypatch):
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol.controller.server.ImSwitchServer import _DataStaticFiles
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (second / "new.zarr").mkdir()
    current = [str(first)]
    monkeypatch.setattr(dirtools.UserFileDirs, "getValidatedDataPath", lambda: current[0])
    mount = _DataStaticFiles(directory=str(first))

    assert mount.lookup_path("new.zarr")[1] is None
    current[0] = str(second)
    assert mount.lookup_path("new.zarr")[1] is not None


def test_file_list_route_pages_and_counts(tmp_path: Path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol.controller.server.ImSwitchServer import api_router
    monkeypatch.setattr(dirtools.UserFileDirs, "getValidatedDataPath", lambda: str(tmp_path))
    for i in range(3):
        (tmp_path / f"f{i}.txt").write_text("x")
    (tmp_path / "sub" / "deep").mkdir(parents=True)
    app = FastAPI()
    app.include_router(api_router)
    client = TestClient(app)

    response = client.get("/api/FileManager/", params={"limit": 2})
    assert response.status_code == 200
    assert response.headers["X-Total-Count"] == "4"
    assert "X-Total-Count" in response.headers["Access-Control-Expose-Headers"]
    assert len(response.json()) == 2
    sub = client.get("/api/FileManager/", params={"path": "/sub"}).json()
    assert [i["path"] for i in sub] == ["/sub/deep"]
    assert client.get("/api/FileManager/", params={"path": "f0.txt"}).status_code == 404
