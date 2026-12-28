"""Previews in the File Manager: from the small level of an image, never from a plane that
would fill the memory. A stitched 20x slide without a small level is 6 GB in one plane; opening
its folder asked for its preview, which is more than a Raspberry Pi has.
"""
import numpy as np
import pytest

from imswitch.imcontrol.model.aufgaben.storage import ImageSpec, NgffImage, save_image
from imswitch.imcontrol.model.io import thumbnails


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("IMSWITCH_THUMBNAIL_CACHE", str(tmp_path / "cache"))


def _slide(path, levels):
    """An RGB canvas of 512 x 768 px: red left, blue right."""
    spec = ImageSpec(shape=(1, 3, 1, 512, 768), dtype="uint8",
                     channel_names=[f"LED_rgb_{c}" for c in "rgb"])
    image = NgffImage.create(path, spec)
    plane = np.zeros((512, 768, 3), np.uint8)
    plane[:, :384, 0], plane[:, 384:, 2] = 200, 200
    for c in range(3):
        image.write(plane[..., c], 0, c, 0)
    image.finalize(min_size=64, max_levels=levels)
    return image


@pytest.mark.parametrize("suffix", ["ome.zarr", "ome.tif"])
def test_a_plane_too_large_for_the_memory_is_not_read(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(thumbnails, "MAX_PLANE_BYTES", 500_000)     # the plane has 1.2 MB
    for name, levels in (("flat", 1), ("pyramid", 3)):
        image = _slide(tmp_path / f"{name}.ome.zarr", levels)
        image.export_ome_tiff(tmp_path / f"{name}.ome.tif")
    with pytest.raises(ValueError, match="no small level"):
        thumbnails.get_thumbnail(str(tmp_path / f"flat.{suffix}"))
    assert thumbnails.get_thumbnail(str(tmp_path / f"pyramid.{suffix}")).stat().st_size > 0


@pytest.mark.parametrize("suffix", ["ome.zarr", "ome.tif"])
def test_a_colour_slide_is_shown_in_colour(tmp_path, suffix):
    import cv2
    image = _slide(tmp_path / "c.ome.zarr", 3)
    image.export_ome_tiff(tmp_path / "c.ome.tif")
    small = cv2.imread(str(thumbnails.get_thumbnail(str(tmp_path / f"c.{suffix}"), 64)))
    left, right = small[10:30, 5:20].mean(axis=(0, 1)), small[10:30, 44:60].mean(axis=(0, 1))
    assert left[2] > 150 > 60 > left[0] and right[0] > 150 > 60 > right[2]   # imread gives B, G, R


@pytest.mark.parametrize("suffix", ["ome.zarr", "ome.tif"])
def test_a_stack_shows_one_plane(tmp_path, suffix):
    """Only that plane is read: a time lapse of stacks is larger than the memory as well."""
    stack = np.stack([np.full((40, 60), v, np.uint8) for v in (10, 100, 250)])
    stack[:, :20] = 0
    path = save_image(tmp_path / f"z.{suffix}", stack, "ZYX")
    read = thumbnails._read_zarr_plane if suffix == "ome.zarr" else thumbnails._read_tiff_plane
    plane = read(str(path))
    assert plane.shape == (40, 60) and plane.max() in (10, 100)     # the first, or the middle one
