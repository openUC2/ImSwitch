"""Aufgaben storage: what it writes must open as standard OME-Zarr / OME-TIFF."""
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr

from imswitch.imcontrol.model.aufgaben.storage import (
    FrameInfo, ImageSpec, NgffImage, OmeStore,
)

ome_zarr_models = pytest.importorskip("ome_zarr_models")
ome_types = pytest.importorskip("ome_types")
from ome_zarr_models import open_ome_zarr  # noqa: E402
from ome_zarr_models.v04.image import Image as Image04  # noqa: E402


def _spec(**kw):
    base = dict(shape=(2, 2, 3, 600, 520), pixel_size_um=0.5, z_step_um=2.0, t_step_s=30.0,
                origin_um=(100.0, -50.0, 10.0), channel_names=["LED", "Laser488"], name="field")
    return ImageSpec(**{**base, **kw})


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_image_is_valid_ngff(tmp_path, version):
    image = NgffImage.create(tmp_path / "a.ome.zarr", _spec(), version)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4000, size=(2, 2, 3, 600, 520), dtype=np.uint16)
    for t, c, z in np.ndindex(2, 2, 3):
        image.write(data[t, c, z], t, c, z)
    image.finalize(min_size=128)

    model = open_ome_zarr(zarr.open_group(str(tmp_path / "a.ome.zarr"), mode="r"))
    assert type(model).__module__.split(".")[1] == ("v04" if version == "0.4" else "v05")
    group = zarr.open_group(str(tmp_path / "a.ome.zarr"), mode="r")
    attrs = group.attrs.asdict() if version == "0.4" else group.attrs["ome"]
    ms = attrs["multiscales"][0]
    assert "coordinateTransformations" not in ms   # no scale on top of the datasets
    scales = [d["coordinateTransformations"][0]["scale"] for d in ms["datasets"]]
    assert scales[0] == [30.0, 1.0, 2.0, 0.5, 0.5] and scales[1][3:] == [1.0, 1.0]
    assert ms["datasets"][0]["coordinateTransformations"][1]["translation"] == [0, 0, 10, -50, 100]
    np.testing.assert_array_equal(group["0"][:], data)
    np.testing.assert_array_equal(group["1"][1, 1, 2], data[1, 1, 2, ::2, ::2])


def test_time_grows_and_tiles_land_in_a_canvas(tmp_path):
    image = NgffImage.create(tmp_path / "c.ome.zarr", _spec(shape=(1, 1, 1, 20, 30)))
    image.write(np.full((10, 15), 5, np.uint16), t=3, c=0, z=0, y0=10, x0=15)
    assert image.array.shape[0] == 4
    assert image.array[3, 0, 0, 10:, 15:].min() == 5 and image.array[3, 0, 0, :10].max() == 0


def test_ome_tiff_export_is_valid_ome(tmp_path):
    image = NgffImage.create(tmp_path / "t.ome.zarr", _spec(shape=(2, 2, 3, 64, 48)))
    for t, c, z in np.ndindex(2, 2, 3):
        image.write(np.full((64, 48), 100 * t + 10 * c + z, np.uint16), t, c, z)
    path = image.export_ome_tiff(tmp_path / "t.ome.tif")
    ome = ome_types.from_tiff(path)
    pixels = ome.images[0].pixels
    assert (pixels.size_t, pixels.size_c, pixels.size_z) == (2, 2, 3)
    assert pixels.physical_size_x == 0.5 and pixels.physical_size_z == 2.0
    assert [c.name for c in pixels.channels] == ["LED", "Laser488"]
    data = tifffile.imread(path)
    assert data.shape == (2, 2, 3, 64, 48) and data[1, 1, 2, 0, 0] == 112


def _info(node="img", t=0, c=0, z=0, pos=None, tile=None, g=None):
    index = {"t": t, "c": c, "z": z}
    if g is not None:
        index["g"] = g
    return FrameInfo(node_id=node, index=index, sizes={"t": 2, "c": 2, "z": 1},
                     channel_names=["LED", "Laser488"], pixel_size_um=1.0,
                     position=pos, tile=tile, z_um=5.0, z_step_um=1.0, t_step_s=10.0)


def test_store_writes_one_image_per_position_and_exports_tiff(tmp_path):
    store = OmeStore(tmp_path, formats=("ome-zarr", "ome-tiff"))
    for name, x in (("a", 0.0), ("b", 500.0)):
        for t, c in np.ndindex(2, 2):
            store.write(np.full((32, 40), t * 10 + c, np.uint16),
                        _info(t=t, c=c, pos={"name": name, "x": x, "y": 0.0, "z": 5.0}))
    tiffs = store.close()
    assert sorted(p.name for p in tiffs) == ["a_img.ome.tif", "b_img.ome.tif"]
    group = zarr.open_group(str(tmp_path / "b_img.ome.zarr"), mode="r")
    Image04.from_zarr(group)
    assert group["0"].shape == (2, 2, 1, 32, 40) and group["0"][1, 1, 0, 0, 0] == 11
    translation = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][1]
    assert translation["translation"] == [0, 0, 5.0, -16.0, 480.0]   # centre minus half a field


def test_store_writes_a_plate_for_wells(tmp_path):
    store = OmeStore(tmp_path)
    for (row, col, name) in ((0, 0, "A1"), (1, 2, "B3")):
        for g in range(2):
            pos = {"name": name, "x": 0.0, "y": 0.0, "z": None, "row": row, "col": col}
            store.write(np.ones((16, 16), np.uint16), _info(pos=pos, g=g,
                        tile={"name": f"{g:04d}", "x": 10.0 * g, "y": 0.0}))
    store.close()
    plate_group = zarr.open_group(str(tmp_path / "img.ome.zarr"), mode="r")
    assert type(open_ome_zarr(plate_group)).__name__ == "HCS"
    attrs = plate_group.attrs["plate"]
    assert [w["path"] for w in attrs["wells"]] == ["A/1", "B/3"] and attrs["field_count"] == 2
    Image04.from_zarr(plate_group["B/3/1"])


def test_rgb_frames_become_three_channels(tmp_path):
    store = OmeStore(tmp_path)
    info = FrameInfo(node_id="rgb", index={"c": 0}, sizes={"c": 1}, channel_names=["BF"],
                     pixel_size_um=1.0)
    frame = np.zeros((8, 8, 3), np.uint8)
    frame[..., 2] = 200
    store.write(frame, info)
    store.close()
    group = zarr.open_group(str(tmp_path / "rgb.ome.zarr"), mode="r")
    assert group["0"].shape == (1, 3, 1, 8, 8) and group["0"][0, 2, 0].max() == 200
    assert [c["color"] for c in group.attrs["omero"]["channels"]] == ["FF0000", "00FF00", "0000FF"]


def test_recording_writer_output_is_valid_ngff(tmp_path):
    """RecordingService's OME-Zarr writer shares NgffImage."""
    from imswitch.imcontrol.model.writers.base import DetectorContext, SessionContext
    from imswitch.imcontrol.model.writers.ome_zarr_writer import OMEZarrWriter

    session = SessionContext(session_id="s1", base_path=str(tmp_path / "data.ome.zarr"),
                             n_time_points=5, time_interval_s=0.5)
    writer = OMEZarrWriter(session)
    writer.open({"cam": DetectorContext(name="cam", shape_px=(40, 30), pixel_size_um=0.65)})
    for t in range(3):
        writer.write("cam", np.full((30, 40), t, np.uint16))
    writer.finalize()
    group = zarr.open_group(str(tmp_path / "data.ome.zarr" / "cam"), mode="r")
    Image04.from_zarr(group)
    assert group["0"].shape == (3, 1, 1, 30, 40) and int(group["0"][2, 0, 0, 0, 0]) == 2
    assert group.attrs["acquisition_complete"] is True


@pytest.mark.parametrize("rgb", [False, True])
def test_experiment_writer_output_is_valid_ngff(tmp_path, rgb):
    """ExperimentController's OMEWriter shares NgffImage: a 2x2 mosaic validates as NGFF 0.4."""
    from imswitch.imcontrol.model.io.ome_writers.ome_writer import (
        OMEFileStorePaths, OMEWriter, OMEWriterConfig,
    )

    cfg = OMEWriterConfig(write_zarr=True, write_tiff=True, pixel_size=0.5, pixel_size_z=3.0,
                          n_z_planes=2,
                          n_channels=2, channel_names=["LED", "Laser488"], time_interval=60.0,
                          z_start=7.0)
    paths = OMEFileStorePaths(str(tmp_path / "run"))
    writer = OMEWriter(paths, (64, 80), (2, 2), (100.0, 200.0, 40.0, 32.0), cfg, isRGB=rgb)
    chunks = []
    for iy, ix, c, z in np.ndindex(2, 2, 2, 2):
        value = 1 + ix + 2 * iy + 4 * c + 8 * z
        frame = np.full((64, 80, 3) if rgb else (64, 80), value, np.uint8 if rgb else np.uint16)
        chunks.append(writer.write_frame(frame, {"x": 100.0 + 40 * ix, "y": 200.0 + 32 * iy,
                                                 "channel_index": c, "z_index": z})["rel_chunk"])
    writer.finalize()

    group = zarr.open_group(writer.store, mode="r")
    Image04.from_zarr(group)
    assert all((Path(writer.store) / key).is_file() for key in chunks)   # keys sent to the UI
    level0 = group["0"]
    assert level0.shape == (1, 6 if rgb else 2, 2, 128, 160)
    c = 3 if rgb else 1                                   # channel 1 starts here
    assert int(level0[0, c, 1, 64, 80]) == 1 + 1 + 2 + 4 + 8   # tile (1, 1), channel 1, z 1
    transforms = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert transforms[0]["scale"] == [60.0, 1.0, 3.0, 0.5, 0.5]
    assert transforms[1]["translation"] == [0.0, 0.0, 7.0, 184.0, 80.0]   # top-left pixel corner

    mosaic = tmp_path / "run" / "stitched.ome.tif"   # the canvas exported, same metadata model
    pixels = ome_types.from_tiff(mosaic).images[0].pixels
    # A colour canvas exports as one interleaved RGB channel per light source
    # (SamplesPerPixel 3), which is what brightfield/pathology viewers open.
    assert [c.name for c in pixels.channels] == ["LED", "Laser488"]
    assert [c.samples_per_pixel for c in pixels.channels] == [3 if rgb else 1] * 2
    assert pixels.size_c == (6 if rgb else 2) and pixels.physical_size_z == 3.0
    assert pixels.planes[0].position_x == 80.0
    with tifffile.TiffFile(mosaic) as f:
        shape = f.series[0].shape
        assert (shape[-3:-1] if rgb else shape[-2:]) == (128, 160)
        assert f.pages[0].photometric == (tifffile.PHOTOMETRIC.RGB if rgb
                                          else tifffile.PHOTOMETRIC.MINISBLACK)
        if rgb:   # tile (1, 1), channel 1, z 1, every sample
            assert f.series[0].asarray()[1, 1, 64, 80].tolist() == [16] * 3


@pytest.mark.parametrize("rgb", [False, True])
def test_experiment_canvas_is_laid_out_in_stage_coordinates(tmp_path, rgb):
    """With tile positions the canvas follows the stage: overlaps are not repeated.

    A 3x2 scan with 20 % overlap of a known scene must give back the scene
    itself, every canvas pixel written exactly once, and a translation that is
    the stage position of the top-left pixel.
    """
    from imswitch.imcontrol.model.io.ome_writers.ome_writer import (
        CanvasLayout, OMEFileStorePaths, OMEWriter, OMEWriterConfig,
    )

    px, th, tw = 0.5, 60, 80
    step_x, step_y = tw * px * 0.8, th * px * 0.8
    positions = [(1000.0 + ix * step_x, 2000.0 + iy * step_y) for iy in range(2) for ix in range(3)]
    layout = CanvasLayout(positions, th, tw, px)
    assert (layout.height, layout.width) == (th + int(step_y / px), tw + 2 * int(step_x / px))
    coverage = np.zeros((layout.height, layout.width), int)
    for x, y in positions:
        sy, sx, y0, x0 = layout.placement(x, y)
        coverage[y0:y0 + sy.stop - sy.start, x0:x0 + sx.stop - sx.start] += 1
    assert coverage.min() == coverage.max() == 1

    rng = np.random.default_rng(1)
    shape = (layout.height, layout.width) + ((3,) if rgb else ())
    scene = rng.integers(0, 255, shape).astype(np.uint8 if rgb else np.uint16)
    cfg = OMEWriterConfig(write_zarr=True, pixel_size=px, channel_names=["BF"])
    writer = OMEWriter(OMEFileStorePaths(str(tmp_path / "slide")), (th, tw), (3, 2),
                       (1000.0, 2000.0, step_x, step_y), cfg, isRGB=rgb, tile_positions=positions)
    for x, y in positions:
        y0, x0 = int(round((y - 2000.0) / px)), int(round((x - 1000.0) / px))
        writer.write_frame(scene[y0:y0 + th, x0:x0 + tw], {"x": x, "y": y})
    writer.finalize()

    group = zarr.open_group(writer.store, mode="r")
    Image04.from_zarr(group)
    canvas = group["0"][0, :, 0]
    assert np.array_equal(np.moveaxis(canvas, 0, -1) if rgb else canvas[0], scene)
    transforms = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert transforms[0]["scale"][-2:] == [px, px]
    assert transforms[1]["translation"][-2:] == [2000.0 - th * px / 2, 1000.0 - tw * px / 2]


def test_large_ome_tiff_export_streams_tiles_and_keeps_the_pyramid(tmp_path):
    """Planes wider than one 512 px TIFF tile: tifffile needs tiles, not planes."""
    data = np.random.default_rng(3).integers(0, 4000, (1, 2, 2, 700, 1100), dtype=np.uint16)
    spec = ImageSpec(shape=data.shape, pixel_size_um=0.5, channel_names=["a", "b"],
                     exposure_ms=[5.0, 20.0], name="big")
    image = NgffImage.create(tmp_path / "big.ome.zarr", spec)
    for t, c, z in np.ndindex(*data.shape[:3]):
        image.write(data[t, c, z], t, c, z)
    image.finalize(min_size=256)
    path = image.export_ome_tiff(tmp_path / "big.ome.tif")
    with tifffile.TiffFile(path) as f:
        series = f.series[0]
        assert series.axes == "CZYX" and len(series.levels) == 2
        assert np.array_equal(series.asarray(), data[0])
        assert np.array_equal(series.levels[1].asarray(), data[0, ..., ::2, ::2])
    planes = ome_types.from_tiff(path).images[0].pixels.planes
    assert [p.exposure_time for p in planes] == [5.0, 5.0, 20.0, 20.0]


@pytest.mark.parametrize("rgb", [False, True])
def test_experiment_tiles_carry_position_and_channel(tmp_path, rgb):
    """Individual experiment tiles: one plane, top-left position in µm, napari-plugin name."""
    from imswitch.imcontrol.model.io.ome_writers.ome_writer import (
        OMEFileStorePaths, OMEWriter, OMEWriterConfig,
    )
    cfg = OMEWriterConfig(write_zarr=False, write_individual_tiffs=True, pixel_size=0.5,
                          channel_names=["LED"])
    writer = OMEWriter(OMEFileStorePaths(str(tmp_path / "run")), (30, 40), (1, 1),
                       (1000.0, 2000.0, 40.0, 32.0), cfg, isRGB=rgb)
    frame = np.zeros((30, 40, 3) if rgb else (30, 40), np.uint8 if rgb else np.uint16)
    writer.write_frame(frame, {"x": 1000.0, "y": 2000.0, "z": 3.0, "exposure": 12,
                               "illuminationChannel": "LED", "illuminationValue": 5})
    writer.finalize()
    tile = next((tmp_path / "run" / "tiles" / "timepoint_0000").glob("*.tif"))
    assert "_x1000000_y2000000_z3000_c0_LED_i0000_p5" in tile.name
    pixels = ome_types.from_tiff(tile).images[0].pixels
    plane = pixels.planes[0]
    assert (plane.position_x, plane.position_y, plane.exposure_time) == (990.0, 1992.5, 12.0)
    assert [c.name for c in pixels.channels] == ["LED"]
    assert pixels.channels[0].samples_per_pixel == (3 if rgb else 1)
    assert not (tmp_path / "run.ome.zarr").exists()


def test_save_image_axes_formats_and_unknown_metadata(tmp_path):
    from imswitch.imcontrol.model.aufgaben.storage import save_image
    zyx = np.arange(3 * 20 * 30, dtype=np.uint16).reshape(3, 20, 30)
    tif = save_image(tmp_path / "stack.ome.tif", zyx, "ZYX", z_step_um=2.0)
    pixels = ome_types.from_tiff(tif).images[0].pixels
    assert (pixels.size_z, pixels.size_c) == (3, 1) and pixels.physical_size_x is None
    assert pixels.planes[0].position_x is None                   # unknown: left out
    assert np.array_equal(tifffile.imread(tif), zyx)
    yxs = np.zeros((20, 30, 3), np.uint8)
    yxs[..., 1] = 7
    store = save_image(tmp_path / "rgb.ome.zarr", yxs, pixel_size_um=0.5, channel_names=["bf"])
    group = zarr.open_group(str(store), mode="r")
    open_ome_zarr(group)
    assert group["0"].shape == (1, 3, 1, 20, 30) and int(group["0"][0, 1, 0, 0, 0]) == 7
    assert [c["label"] for c in group.attrs["omero"]["channels"]] == ["bf_rgb_r", "bf_rgb_g",
                                                                    "bf_rgb_b"]
    with pytest.raises(ValueError, match="do not describe"):
        save_image(tmp_path / "bad.ome.tif", zyx)                  # 3-D needs axes
    with pytest.raises(ValueError, match="use .tif"):
        save_image(tmp_path / "bad.png", zyx[0])


def test_every_image_records_its_objective(tmp_path, monkeypatch):
    from imswitch.imcontrol.model.aufgaben import storage
    now = {"name": "Plan 20x", "na": 0.75, "magnification": 20, "immersion": "air"}
    monkeypatch.setattr(storage, "current_objective", lambda: dict(now))
    image = NgffImage.create(tmp_path / "a.ome.zarr", _spec(shape=(1, 1, 2, 64, 64)))
    now.update(name="Plan 40x", na=0.95)          # changed while the image is being written
    for z in range(2):
        image.write(np.ones((64, 64), np.uint16), 0, 0, z)
    image.finalize()
    acquisition = zarr.open_group(str(tmp_path / "a.ome.zarr"), mode="r").attrs["acquisition"]
    assert {k: v for k, v in acquisition.items() if k.startswith("objective_")} == {
        "objective_name": "Plan 20x", "objective_na": 0.75, "objective_magnification": 20,
        "objective_immersion": "Air"}
    image.export_ome_tiff(tmp_path / "a.ome.tif")
    storage.save_image(tmp_path / "b.ome.tif", np.ones((8, 8), np.uint16))   # 40x by now
    for name, na in (("a.ome.tif", 0.75), ("b.ome.tif", 0.95)):
        ome = ome_types.from_tiff(tmp_path / name)
        objective = ome.instruments[0].objectives[0]
        assert (objective.lens_na, objective.immersion.value) == (na, "Air")
        assert ome.images[0].instrument_ref.id == ome.instruments[0].id
        assert ome.images[0].objective_settings.id == objective.id
    storage.save_image(tmp_path / "c.ome.tif", np.ones((8, 8), np.uint16), objective={})
    assert not ome_types.from_tiff(tmp_path / "c.ome.tif").instruments   # {}: data taken earlier
    monkeypatch.setattr(storage, "current_objective", lambda: 1 / 0)
    storage.save_image(tmp_path / "d.ome.zarr", np.ones((8, 8), np.uint16))   # still written
    assert "acquisition" not in zarr.open_group(str(tmp_path / "d.ome.zarr"), mode="r").attrs


def _slide(tmp_path, monkeypatch, name="s", h=600, w=1000, frame=(150, 200)):
    """A canvas filled with abutting frames, too large to go without an overview (limit 128 px)."""
    monkeypatch.setattr(NgffImage, "OVERVIEW_PX", 128)
    y, x = np.mgrid[:h, :w]
    data = np.stack([(x + k * y) // 8 % 256 for k in range(3)]).astype(np.uint8)
    spec = ImageSpec(shape=(1, 3, 1, h, w), dtype="uint8", pixel_size_um=0.5, name=name,
                     channel_names=[f"LED_rgb_{c}" for c in "rgb"], chunks_yx=(256, 256))
    image = NgffImage.create(tmp_path / f"{name}.ome.zarr", spec)
    for y0 in range(0, h, frame[0]):
        for x0 in range(0, w, frame[1]):
            for c in range(3):
                image.write(data[c, y0:y0 + frame[0], x0:x0 + frame[1]], 0, c, 0, y0, x0)
    return image, data


@pytest.mark.parametrize("pyramid, factors", [(1, [1, 8]), (3, [1, 2, 4, 8]), (5, [1, 2, 4, 8])])
def test_a_large_image_carries_a_small_copy(tmp_path, monkeypatch, pyramid, factors):
    """A 20x slide is 6 GB: without a small level a viewer or a thumbnail reads all of it."""
    image, data = _slide(tmp_path, monkeypatch)
    image.finalize(min_size=64, max_levels=pyramid)

    group = zarr.open_group(str(tmp_path / "s.ome.zarr"), mode="r")
    Image04.from_zarr(group)                                  # valid NGFF, uneven steps included
    datasets = group.attrs["multiscales"][0]["datasets"]
    scales = [d["coordinateTransformations"][0]["scale"][-1] for d in datasets]
    assert scales == [0.5 * f for f in factors]
    small = group[datasets[-1]["path"]][0, :, 0]
    assert small.shape == (3, 75, 125)
    # the mean of each 8 x 8 block (4 x 4 samples of it), across the seams between frames too
    means = data[:, ::2, ::2].reshape(3, 75, 4, 125, 4).mean(axis=(2, 4))
    seams = (np.arange(75)[:, None] % 18.75 >= 1) & (np.arange(125)[None] % 25 >= 1)
    assert np.abs(small - means)[:, seams].max() <= 1

    path = image.export_ome_tiff(tmp_path / "s.ome.tif")
    with tifffile.TiffFile(path) as f:
        levels = f.series[0].levels
        assert [lv.shape for lv in levels] == [(-(-600 // k), -(-1000 // k), 3) for k in factors]
        np.testing.assert_array_equal(levels[-1].asarray(), np.moveaxis(small, 0, -1))
        np.testing.assert_array_equal(levels[0].asarray(), np.moveaxis(data, 0, -1))


def test_the_small_copy_has_no_gaps_between_frames_off_its_grid(tmp_path, monkeypatch):
    """Frames start anywhere, not on the 8 px grid of the small copy: every pixel is covered."""
    monkeypatch.setattr(NgffImage, "OVERVIEW_PX", 128)
    image = NgffImage.create(tmp_path / "g.ome.zarr", _spec(shape=(1, 1, 1, 331, 1001)))
    edges_y, edges_x = [0, 67, 135, 200, 331], [0, 101, 333, 611, 1001]
    for y0, y1 in zip(edges_y, edges_y[1:]):
        for x0, x1 in zip(edges_x, edges_x[1:]):
            image.write(np.full((y1 - y0, x1 - x0), 900, np.uint16), 0, 0, 0, y0, x0)
    image.finalize(max_levels=1)
    assert image.steps == [0, 3]
    assert image.overview.shape[3:] == (42, 126) and image.overview[:].min() == 900


def test_the_small_copy_of_a_running_time_lapse_can_be_opened(tmp_path, monkeypatch):
    monkeypatch.setattr(NgffImage, "OVERVIEW_PX", 128)
    monkeypatch.setattr(NgffImage, "OVERVIEW_HOLD", 2)
    image = NgffImage.create(tmp_path / "t.ome.zarr", _spec(shape=(1, 1, 1, 300, 300)))
    for t in range(3):
        image.write(np.full((300, 300), t + 1, np.uint16), t, 0, 0)
    group = zarr.open_group(str(tmp_path / "t.ome.zarr"), mode="r")      # not finalized yet
    assert [d["path"] for d in group.attrs["multiscales"][0]["datasets"]] == ["0", "2"]
    assert group["2"][0, 0, 0].max() == 1
    image.finalize(max_levels=1)
    assert image.array.shape[0] == image.overview.shape[0] == 3
    assert [int(image.overview[t, 0, 0].max()) for t in range(3)] == [1, 2, 3]


def test_a_small_image_has_no_extra_level(tmp_path):
    image = NgffImage.create(tmp_path / "n.ome.zarr", _spec(shape=(1, 1, 1, 64, 48)))
    image.write(np.ones((64, 48), np.uint16), 0, 0, 0)
    image.finalize(max_levels=1)
    assert image.overview is None and image.levels == 1
