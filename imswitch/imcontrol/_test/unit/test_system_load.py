"""What the STORM page says about the disk the recordings go to."""
from collections import namedtuple
from pathlib import Path

import pytest

from imswitch.imcontrol.model import system_load as sl

Part = namedtuple("Part", "device mountpoint")


@pytest.fixture
def mounts(monkeypatch):
    parts = [Part("/dev/mmcblk0p2", "/"), Part("/dev/sda1", "/media/usb"),
             Part("//nas/share", "/mnt/nas")]
    monkeypatch.setattr(sl.psutil, "disk_partitions", lambda all=False: parts)
    monkeypatch.setattr(sl, "_realpath", lambda p: str(p))


def _sysfs(monkeypatch, tmp_path, speed):
    """/sys/class/block/sda pointing into a USB device that reports ``speed`` Mbit/s."""
    usb = tmp_path / "devices" / "usb2" / "2-1"
    node = usb / "2-1.0" / "host0" / "block" / "sda"   # real name 2-1:1.0; no colons on Windows
    node.mkdir(parents=True)
    if speed is not None:
        (usb / "speed").write_text(f"{speed}\n")
    monkeypatch.setattr(sl, "_realpath",
                        lambda p: str(node) if str(p) == "/sys/class/block/sda1" else str(p))


def test_the_sd_card_and_the_mount_that_holds_the_folder(mounts):
    assert sl.disk_kind("/home/pi/data") == "sdcard"
    assert sl.disk_kind("/mnt/nas/runs") is None          # network folder: not told
    assert sl._mount_device("/media/usbstick") == "/dev/mmcblk0p2"   # not /media/usb


@pytest.mark.parametrize("speed, kind", [(480, "usb2"), (5000, "usb3"), (10000, "usb3")])
def test_usb_speed(mounts, monkeypatch, tmp_path, speed, kind):
    _sysfs(monkeypatch, tmp_path, speed)
    assert sl.disk_kind("/media/usb/runs") == kind


def test_the_load_carries_the_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(sl, "disk_kind", lambda path: "usb3")
    load = sl.system_load(tmp_path)
    assert load["diskKind"] == "usb3" and load["diskFreeGB"] is not None
    assert sl.disk_kind(Path("/nonexistent/folder/x")) in (None, "other", "sdcard", "nvme",
                                                            "usb2", "usb3")
