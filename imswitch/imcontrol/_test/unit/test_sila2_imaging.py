"""SiLA imaging and run data in-process against a fake camera and stage (D4, DP10-DP14,
review M4)."""
import asyncio
import io
import zipfile

import numpy as np
import pytest

pytest.importorskip("sila")
tifffile = pytest.importorskip("tifffile")

from imswitch.imcontrol._test.unit.sila2_fakes import FakeMaster, ServerThread  # noqa: E402
from imswitch.imcontrol._test.unit.test_sila2_server import _client, _run, feat  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.io.config import load_policy  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.server.app import build_features  # noqa
from imswitch.imcontrol.controller.controllers.sila2.server.context import (  # noqa: E402
    ServerContext)
from imswitch.imcontrol.model.SetupInfo import SiLA2Info  # noqa: E402

CH = {"Illumination": "LED", "Intensity": 20.0, "ExposureTime": 5.0, "Gain": 1.0}
FOCUS = {"ZReference": "current", "ZOffset": 0.0, "Autofocus": "none", "Range": 50.0,
         "Step": 5.0, "AutofocusChannel": [], "OnFailure": "fail run"}


def make(tmp_path, snap_delay=0.0):
    master = FakeMaster(snap_delay=snap_delay)
    ctx = ServerContext(master, load_policy(SiLA2Info(), virtual_stage=True),
                        config_dir=str(tmp_path), data_dir=str(tmp_path))
    return master, ctx, build_features(ctx)


def positions_params(n=3, zstack=True, crid=""):
    return {"Positions": [{"Label": f"p{i}", "X": 1000.0 + 500 * i, "Y": 2000.0, "Z": []}
                          for i in range(n)],
            "Detector": "Cam", "Channels": [CH, {**CH, "Intensity": 40.0}], "Focus": FOCUS,
            "ZStack": [{"AwayFromSample": 2.0, "TowardSample": 2.0, "Step": 2.0,
                        "Order": "channel then z"}] if zstack else [],
            "SettleTime": 0.0, "PreviewEdge": [256], "Retention": "keep",
            "MaximumDuration": 600.0, "ClientRequestId": crid, "RunLabel": "test"}


async def _collect(execution):
    got = []
    try:
        stream = await execution.subscribe_intermediate_responses()
        async for item in stream:
            got.append(item)
    except Exception:
        pass
    return got


def test_positions_run_records_previews_and_fetch(tmp_path):
    master, ctx, features = make(tmp_path)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            img, data = feat(c, "ImagingController"), feat(c, "RunDataController")
            ex = await img.commands["ImagePositions"].execute(
                parameters=positions_params(crid="r1"))
            streamed = asyncio.ensure_future(_collect(ex))
            r = await _run(ex, timeout=30)
            run = r["Run"]
            assert run["State"] == "completed" and run["ImagesStored"] == 3 * 2 * 3
            assert run["ImagesExpected"] == 18 and run["Kind"] == "positions"
            got = await streamed
            assert got and got[0]["AcquiredImage"]["Record"]["RunId"] == run["RunId"]
            listed = await data.commands["ListImages"].execute(
                parameters={"RunId": run["RunId"], "Offset": 0, "Count": 100})
            assert listed["ImagesStored"] == 18 and listed["NextOffset"] == 18
            page = await data.commands["FetchImages"].execute(parameters={
                "RunId": run["RunId"], "Offset": 0, "Count": 4, "FromEnd": True,
                "OutputBitDepth": 8, "MaximalEdgeLength": 64})
            assert page["NextOffset"] == 4 and page["RunState"] == "completed"
            assert page["Images"][0]["Record"]["ImageIndex"] == 17
            arr = tifffile.imread(io.BytesIO(page["Images"][0]["Data"]))
            assert arr.dtype == np.uint8 and max(arr.shape) <= 64
            one = await data.commands["FetchImage"].execute(parameters={
                "RunId": run["RunId"], "ImageIndex": 0, "OutputBitDepth": 16,
                "MaximalEdgeLength": 128})
            raw = tifffile.imread(io.BytesIO(one["Image"]["Data"]))
            assert raw.shape == (96, 128) and raw.dtype == np.uint16
            stack = await data.commands["FetchPositionStack"].execute(parameters={
                "RunId": run["RunId"], "PositionIndex": 1, "OutputBitDepth": 16,
                "MaximalEdgeLength": 128})
            assert tifffile.imread(io.BytesIO(stack["Stack"])).shape == (2, 3, 96, 128)
            again = await _run(await img.commands["ImagePositions"].execute(
                parameters=positions_params(crid="r1")))
            assert again["Run"]["RunId"] == run["RunId"]          # retry: same run
            byreq = await data.commands["GetRunByClientRequestId"].execute(
                parameters={"ClientRequestId": "r1"})
            assert byreq["Run"]["RunId"] == run["RunId"]
            exp = await _run(await data.commands["PrepareExport"].execute(
                parameters={"RunId": run["RunId"], "PartSize": 1024 * 1024}))
            part = await data.commands["FetchExportPart"].execute(
                parameters={"PreparedId": exp["PreparedId"], "Part": 0})
            assert "run.json" in zipfile.ZipFile(io.BytesIO(part["Archive"])).namelist()
            freed = await _run(await data.commands["DeleteRun"].execute(
                parameters={"RunId": run["RunId"]}))
            assert freed["FreedBytes"] > 0
            await c.__aexit__(None, None, None)
    asyncio.run(go())
    assert not master.lasersManager["LED"].enabled        # light off at the end


def test_stop_run_ends_stopped_and_keeps_images(tmp_path):
    master, ctx, features = make(tmp_path, snap_delay=0.05)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            img, data = feat(c, "ImagingController"), feat(c, "RunDataController")
            ex = await img.commands["ImagePositions"].execute(parameters=positions_params(5))
            async with asyncio.timeout(20):     # a busy computer takes longer for its first two
                while not (run := ctx.runs.active()) or len(run.records) < 2:
                    await asyncio.sleep(0.02)
            assert (await img.commands["StopRun"].execute(parameters={}))["WasRunning"]
            with pytest.raises(Exception) as e:
                await _run(ex, timeout=30)
            assert type(e.value).__name__ == "AcquisitionStopped"
            last = await (await data.properties["LastEndedRun"].subscribe()).__anext__()
            assert last[0]["State"] == "stopped" and 0 < last[0]["ImagesStored"] < 30
            page = await data.commands["FetchLastRunImages"].execute(parameters={
                "Offset": 0, "Count": 2, "FromEnd": False, "OutputBitDepth": 16,
                "MaximalEdgeLength": 64})
            assert len(page["Images"]) == 2
            await c.__aexit__(None, None, None)
    asyncio.run(go())


def test_capture_image_returns_pixels_and_writes_no_run(tmp_path):
    master, ctx, features = make(tmp_path)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            img = feat(c, "ImagingController")
            r = await img.commands["CaptureImage"].execute(parameters={
                "Position": [], "Detector": "Cam", "Channel": CH, "OutputBitDepth": 16,
                "MaximalEdgeLength": 64})
            arr = tifffile.imread(io.BytesIO(r["Image"]))
            assert max(arr.shape) <= 64 and r["Width"] == arr.shape[1]
            assert r["PixelSize"] == [pytest.approx(0.5 * 2)]
            assert not ctx.runs.runs
            await c.__aexit__(None, None, None)
    asyncio.run(go())


def test_restart_marks_active_runs_interrupted(tmp_path):
    from imswitch.imcontrol.controller.controllers.sila2.io.runs import RunIndex
    policy = load_policy(SiLA2Info())
    index = RunIndex(str(tmp_path), policy)
    run = index.create(Kind="positions", ClientRequestId="abc")
    again = RunIndex(str(tmp_path), policy)
    assert again.get(run.id).state == "interrupted"
    assert again.by_request("abc").id == run.id
    assert again.create(Kind="positions").meta["RunSequence"] == 2


def test_well_names_map_to_ngff_rows_and_columns():
    from imswitch.imcontrol.controller.controllers.sila2.io.runs import well_row_col
    assert well_row_col("B3") == (1, 2)
    assert well_row_col("b03") == (1, 2)
    assert well_row_col("P24") == (15, 23)
    assert well_row_col("AA12") == (26, 11)       # 1536-well rows go on after Z
    assert well_row_col("3B") is None and well_row_col("A0") is None
    assert well_row_col("") is None


def _wells_run(index, wells):
    """A run as ImageWells stores it: two channels per field, each field a position."""
    run = index.create(Kind="wells", Labware=[{"LoadName": "corning_96_wellplate_360ul_flat"}])
    for i, (well, ix) in enumerate(wells):
        for c in range(2):
            rec = {"RunId": run.id, "PositionIndex": i, "Label": f"{well}_{ix}_0",
                   "Well": [well], "Field": [{"Column": ix, "Row": 0}],
                   "ChannelIndex": c, "ZIndex": 0}
            run.add_image(np.full((8, 10), 100 * i + c, np.uint16), rec, 2, 1, ["LED", "LASER"],
                          1.0, (0.0, 0.0, 0.0), 16)
    index.finish(run, "completed")
    return run


def test_image_wells_runs_are_one_ngff_plate(tmp_path):
    import os
    import zarr
    from imswitch.imcontrol.controller.controllers.sila2.io.runs import PLATE, RunIndex
    from imswitch.imcontrol.controller.controllers.sila2.server.features.runview import (
        RECORD_KEYS)
    policy = load_policy(SiLA2Info())
    index = RunIndex(str(tmp_path), policy)
    run = _wells_run(index, [("B3", 0), ("B3", 1), ("A1", 0), ("H12", 0), ("B3", 0)])

    stores = sorted(n for n in os.listdir(run.folder) if n.endswith(".ome.zarr"))
    assert stores == [PLATE]
    plate = zarr.open_group(os.path.join(run.folder, PLATE), mode="r")
    meta = plate.attrs["plate"]
    assert meta["name"] == "corning_96_wellplate_360ul_flat"
    assert sorted(w["path"] for w in meta["wells"]) == ["A/1", "B/3", "H/12"]
    assert [r["name"] for r in meta["rows"]][-1] == "H" and len(meta["columns"]) == 12
    assert meta["field_count"] == 3                # B3 imaged twice: a third field, no overwrite
    assert [im["path"] for im in plate["B/3"].attrs["well"]["images"]] == ["0", "1", "2"]
    assert plate["B/3/1"].attrs["multiscales"][0]["name"] == "B3_1_0"
    assert run.records[2]["Store"] == "plate.ome.zarr/B/3/1"
    assert "Store" not in RECORD_KEYS              # the path never goes out over SiLA

    again = RunIndex(str(tmp_path), policy).get(run.id)   # after a restart
    for rec in again.records:
        assert again.plane(rec)[0, 0] == 100 * rec["PositionIndex"] + rec["ChannelIndex"]
    assert index.evict(again) > 0 and not os.path.exists(os.path.join(run.folder, PLATE))


def test_runs_without_wells_keep_a_store_per_position(tmp_path):
    import os
    from imswitch.imcontrol.controller.controllers.sila2.io.runs import RunIndex
    index = RunIndex(str(tmp_path), load_policy(SiLA2Info()))
    run = index.create(Kind="positions")
    rec = {"RunId": run.id, "PositionIndex": 0, "Label": "p0", "Well": [], "Field": [],
           "ChannelIndex": 0, "ZIndex": 0}
    stored = run.add_image(np.full((8, 10), 7, np.uint16), rec, 1, 1, ["LED"], 1.0,
                           (0.0, 0.0, 0.0), 16)
    index.finish(run, "completed")
    assert stored["Store"] == "pos_00000.ome.zarr"
    assert os.path.isdir(os.path.join(run.folder, "pos_00000.ome.zarr"))
    old = {k: v for k, v in stored.items() if k != "Store"}   # a run from before "Store"
    assert run.plane(old)[0, 0] == 7


def test_too_many_images_are_refused_at_initiation(tmp_path):
    master, ctx, features = make(tmp_path)
    ctx.policy.max_images_per_run = 10

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            img = feat(c, "ImagingController")
            with pytest.raises(Exception) as e:
                await img.commands["ImagePositions"].execute(parameters=positions_params(3))
            assert type(e.value).__name__ == "ValidationError"
            assert ctx.motion.holder() is None and not ctx.runs.runs
            await c.__aexit__(None, None, None)
    asyncio.run(go())
