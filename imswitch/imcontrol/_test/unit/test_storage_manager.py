"""
Unit tests for storage management system.

Tests the StorageScanner and StoragePathManager classes.
"""
import os
import tempfile


# Import the modules to test
# We need to be careful with imports since they might depend on other imswitch modules
def test_storage_scanner_basic():
    """Test basic StorageScanner functionality."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()
    assert scanner is not None


def test_storage_scanner_is_writable():
    """Test the is_writable_directory method."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()

    # Test with a writable temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        assert scanner.is_writable_directory(tmpdir) is True

    # Test with non-existent path
    assert scanner.is_writable_directory("/nonexistent/path") is False

    # Test with a file (not a directory)
    with tempfile.NamedTemporaryFile() as tmpfile:
        assert scanner.is_writable_directory(tmpfile.name) is False


def test_a_read_only_mount_is_not_written_to(monkeypatch):
    """A read-only mount is not writable, without the test write: on an NTFS drive mounted
    read-only on macOS that write blocked for good, and ImSwitch never finished starting
    (2026-12-01)."""
    from imswitch.imcommon.model import storage_scanner
    scanner = storage_scanner.StorageScanner()

    class ReadOnly:
        f_flag = getattr(os, "ST_RDONLY", 1)

    def no_writes(*args, **kwargs):
        raise AssertionError("tried to write on a read-only mount")

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr(storage_scanner.os, "statvfs", lambda path: ReadOnly())
        monkeypatch.setattr("builtins.open", no_writes)
        assert scanner.is_writable_directory(tmpdir) is False


def test_storage_scanner_disk_usage():
    """Test disk usage retrieval."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()

    # Test with temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        free_gb, total_gb = scanner.get_disk_usage(tmpdir)

        assert free_gb >= 0
        assert total_gb > 0
        assert free_gb <= total_gb


def test_storage_scanner_is_system_volume():
    """Test system volume detection."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()

    # Test known system volumes
    assert scanner.is_system_volume("Macintosh HD") is True
    assert scanner.is_system_volume("System Volume Information") is True
    assert scanner.is_system_volume(".hidden") is True

    # Test regular names
    assert scanner.is_system_volume("USB_DRIVE") is False
    assert scanner.is_system_volume("data") is False


def test_storage_scanner_validate_path():
    """Test path validation."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()

    # Test with valid writable directory
    with tempfile.TemporaryDirectory() as tmpdir:
        is_valid, error_msg = scanner.validate_storage_path(tmpdir)
        assert is_valid is True
        assert error_msg == ""

    # Test with non-existent path
    is_valid, error_msg = scanner.validate_storage_path("/nonexistent/path")
    assert is_valid is False
    assert "does not exist" in error_msg.lower()

    # Test with empty path
    is_valid, error_msg = scanner.validate_storage_path("")
    assert is_valid is False
    assert "empty" in error_msg.lower()


def test_storage_scanner_scan_external_mounts():
    """Test scanning for external mounts."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner

    scanner = StorageScanner()

    # Create a mock external mount structure
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create some mock mount points
        mount_base = os.path.join(tmpdir, "media")
        os.makedirs(mount_base)

        # Create a mock USB drive
        usb_drive = os.path.join(mount_base, "USB_DRIVE")
        os.makedirs(usb_drive)

        # Create a system volume (should be ignored)
        system_vol = os.path.join(mount_base, "System Volume Information")
        os.makedirs(system_vol)

        # Scan for drives
        drives = scanner.scan_external_mounts([mount_base])

        # Should find USB_DRIVE but not System Volume Information
        drive_names = [d.label for d in drives]
        assert "USB_DRIVE" in drive_names
        assert "System Volume Information" not in drive_names

        # Verify USB_DRIVE properties
        usb = next(d for d in drives if d.label == "USB_DRIVE")
        assert usb.path == usb_drive
        assert usb.writable is True
        assert usb.free_space_gb > 0


def test_external_storage_dataclass():
    """Test ExternalStorage dataclass."""
    from imswitch.imcommon.model.storage_scanner import ExternalStorage

    storage = ExternalStorage(
        path="/media/usb",
        label="USB_DRIVE",
        writable=True,
        free_space_gb=128.5,
        total_space_gb=256.0,
        filesystem="ext4",
        is_active=False
    )

    assert storage.path == "/media/usb"
    assert storage.label == "USB_DRIVE"
    assert storage.writable is True
    assert storage.free_space_gb == 128.5
    assert storage.total_space_gb == 256.0
    assert storage.filesystem == "ext4"
    assert storage.is_active is False

    # Test to_dict conversion
    storage_dict = storage.to_dict()
    assert isinstance(storage_dict, dict)
    assert storage_dict["path"] == "/media/usb"
    assert storage_dict["free_space_gb"] == 128.5


def test_storage_configuration():
    """Test StorageConfiguration dataclass."""
    from imswitch.imcommon.model.storage_manager import StorageConfiguration

    config = StorageConfiguration(
        default_data_path="/data",
        config_path="/config",
        enable_external_scanning=True,
        external_mount_paths=["/media", "/Volumes"]
    )

    assert config.default_data_path == "/data"
    assert config.config_path == "/config"
    assert config.enable_external_scanning is True
    assert config.external_mount_paths == ["/media", "/Volumes"]

    # Test to_dict
    config_dict = config.to_dict()
    assert isinstance(config_dict, dict)
    assert config_dict["default_data_path"] == "/data"

    # Test from_dict
    config2 = StorageConfiguration.from_dict(config_dict)
    assert config2.default_data_path == "/data"


def test_storage_path_manager_basic():
    """Test basic StoragePathManager functionality."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager, StorageConfiguration

    config = StorageConfiguration(
        default_data_path=tempfile.gettempdir(),
        enable_external_scanning=False
    )

    manager = StoragePathManager(config)
    assert manager is not None

    # Test getting active data path
    active_path = manager.get_active_data_path()
    assert active_path is not None
    assert isinstance(active_path, str)


def test_storage_path_manager_get_config_path():
    """Test getting configuration path."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager, StorageConfiguration

    config = StorageConfiguration(
        config_path="/custom/config"
    )

    manager = StoragePathManager(config)
    config_path = manager.get_config_path()
    assert config_path == "/custom/config"

'''
def test_storage_path_manager_set_data_path():
    """Test setting data path."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager

    manager = StoragePathManager()

    # Set to a valid path
    with tempfile.TemporaryDirectory() as tmpdir:
        success, error_msg = manager.set_data_path(tmpdir, persist=False)
        assert success is True
        assert error_msg == ""
        assert manager.get_active_data_path() == tmpdir

    # Try to set to invalid path
    success, error_msg = manager.set_data_path("/nonexistent/path", persist=False)
    assert success is False
    assert error_msg != ""
'''

def test_storage_path_manager_is_path_valid():
    """Test path validation through manager."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager

    manager = StoragePathManager()

    # Valid path
    with tempfile.TemporaryDirectory() as tmpdir:
        assert manager.is_path_valid(tmpdir) is True

    # Invalid path
    assert manager.is_path_valid("/nonexistent/path") is False


def test_storage_path_manager_get_storage_status():
    """Test getting storage status."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager, StorageConfiguration

    with tempfile.TemporaryDirectory() as tmpdir:
        config = StorageConfiguration(
            default_data_path=tmpdir,
            enable_external_scanning=False
        )

        manager = StoragePathManager(config)
        status = manager.get_storage_status()

        assert isinstance(status, dict)
        assert "active_path" in status
        assert "fallback_path" in status
        assert "available_external_drives" in status
        assert "scan_enabled" in status
        assert "mount_paths" in status
        assert "free_space_gb" in status
        assert "total_space_gb" in status
        assert "percent_used" in status


def test_storage_path_manager_get_config_paths():
    """Test getting all configuration paths."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager, StorageConfiguration

    with tempfile.TemporaryDirectory() as tmpdir:
        config = StorageConfiguration(
            default_data_path=tmpdir,
            config_path="/config"
        )

        manager = StoragePathManager(config)
        paths = manager.get_config_paths()

        assert isinstance(paths, dict)
        assert "config_path" in paths
        assert "data_path" in paths
        assert "active_data_path" in paths
        assert paths["config_path"] == "/config"

'''
def test_storage_path_manager_update_config_paths():
    """Test updating configuration paths."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager

    manager = StoragePathManager()

    with tempfile.TemporaryDirectory() as tmpdir1, tempfile.TemporaryDirectory() as tmpdir2:
        # Update both paths
        success, error_msg = manager.update_config_paths(
            config_path=tmpdir1,
            data_path=tmpdir2,
            persist=False
        )

        assert success is True
        assert error_msg == ""

        # Verify paths were updated
        paths = manager.get_config_paths()
        assert paths["config_path"] == tmpdir1
        assert paths["active_data_path"] == tmpdir2


def test_storage_path_manager_fallback():
    """Test fallback behavior when preferred path is unavailable."""
    from imswitch.imcommon.model.storage_manager import StoragePathManager, StorageConfiguration

    with tempfile.TemporaryDirectory() as tmpdir:
        config = StorageConfiguration(
            default_data_path="/nonexistent/path",
            fallback_data_path=tmpdir
        )

        manager = StoragePathManager(config)
        active_path = manager.get_active_data_path()

        # Should fall back to fallback_data_path
        assert active_path == tmpdir
'''

def test_get_storage_manager_singleton():
    """Test that get_storage_manager returns a singleton."""
    from imswitch.imcommon.model.storage_manager import get_storage_manager

    manager1 = get_storage_manager()
    manager2 = get_storage_manager()

    # Should be the same instance
    assert manager1 is manager2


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


def _locked_drive(tmp_path, monkeypatch):
    """/media/UC2 as an ext4 stick is mounted: its top folder belongs to root."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner
    media = tmp_path / "media"
    drive = media / "UC2"
    drive.mkdir(parents=True)
    monkeypatch.setattr(StorageScanner, "MOUNT_ROOTS", {str(media)})
    monkeypatch.setattr(StorageScanner, "is_mount_point", lambda self, path: path == str(drive))
    access = os.access
    monkeypatch.setattr("imswitch.imcommon.model.storage_scanner.os.access",
                        lambda path, mode: path != str(drive) and access(path, mode))
    return media, drive


def test_a_drive_without_write_access_is_listed_with_the_reason(tmp_path, monkeypatch):
    """A stick formatted as ext4 was connected and missing from the storage dialog: its top
    folder belongs to root, and such a drive was left out without a word (2026-12-23)."""
    from imswitch.imcommon.model.storage_scanner import StorageScanner
    media, drive = _locked_drive(tmp_path, monkeypatch)
    (found,) = StorageScanner().scan_external_mounts([str(media)])
    assert found.path == str(drive) and found.writable is False
    assert "may not write" in found.note and f"{drive}/ImSwitchData" in found.note

    # with a data folder of ours on it the drive is fine, whoever owns the top folder
    (drive / "ImSwitchData").mkdir()
    (found,) = StorageScanner().scan_external_mounts([str(media)])
    assert found.writable is True and found.note == ""
    assert os.listdir(drive / "ImSwitchData") == []


def test_fat32_is_pointed_out():
    from imswitch.imcommon.model.storage_scanner import StorageScanner
    scanner = StorageScanner()
    assert "4 GB" in scanner.drive_note("/media/usb", True, "vfat")
    assert scanner.drive_note("/media/usb", True, "exfat") == ""


def test_the_file_system_is_the_one_of_the_innermost_mount(monkeypatch):
    from types import SimpleNamespace as Mount
    from imswitch.imcommon.model import storage_scanner
    mounts = [Mount(mountpoint="/", fstype="ext4"), Mount(mountpoint="/media/usb", fstype="exfat"),
              Mount(mountpoint="/media/usb2", fstype="vfat")]
    monkeypatch.setattr(storage_scanner.psutil, "disk_partitions", lambda all: mounts)
    scanner = storage_scanner.StorageScanner()
    assert scanner.get_filesystem_type("/media/usb/ImSwitchData") == "exfat"
    assert scanner.get_filesystem_type("/media/usb2") == "vfat"
    assert scanner.get_filesystem_type("/home") == "ext4"
    mounts.clear()
    assert scanner.get_filesystem_type("/home") == "unknown"


def _storage_controller(monkeypatch, busy=()):
    import threading
    from unittest.mock import MagicMock
    from imswitch.imcontrol.controller.controllers import StorageController as module
    c = module.StorageController.__new__(module.StorageController)
    c._logger = MagicMock()
    c._master = MagicMock()
    c._master.getController.return_value.getExperimentStatus.return_value = {
        "status": "idle", "writer": {"stitchedPending": 0}}
    c._speedTestLock = threading.Lock()
    c.sigStorageStatusUpdate = MagicMock()
    monkeypatch.setattr(module, "busy_reasons", lambda master, logger: list(busy))
    return module, c


def test_a_drive_whose_top_folder_is_not_ours_can_be_selected(tmp_path, monkeypatch):
    media, drive = _locked_drive(tmp_path, monkeypatch)
    module, c = _storage_controller(monkeypatch)
    access = os.access
    monkeypatch.setattr("imswitch.imcommon.model.storage_paths.os.access",
                        lambda path, mode: path != str(drive) and access(path, mode))
    chosen = []
    monkeypatch.setattr(module, "set_data_path", lambda path: (chosen.append(path), (True, ""))[1])
    monkeypatch.setattr(module, "get_data_path", lambda: chosen[-1])
    monkeypatch.setattr("imswitch.imcommon.model.dirtools.UserFileDirs.refresh_paths", lambda: None)
    import pytest
    with pytest.raises(module.HTTPException) as refused:
        c.set_active_path(str(drive))
    assert refused.value.status_code == 400 and not chosen
    (drive / "ImSwitchData").mkdir()
    assert c.set_active_path(str(drive))["active_path"] == str(drive / "ImSwitchData")


def test_write_speed_is_measured_and_nothing_is_left(tmp_path, monkeypatch):
    import pytest
    module, c = _storage_controller(monkeypatch)
    monkeypatch.setattr(c, "_get_storage_devices", lambda: [
        {"path": str(tmp_path), "writable": True, "filesystem": "ext4", "note": ""},
        {"path": "/media/locked", "writable": False, "filesystem": "ext4", "note": "not yours"}])
    result = c.test_write_speed(str(tmp_path), seconds=0)     # 1 s at least
    assert result["writeMBs"] > 0 and result["images"] >= 1
    assert result["slowestImageS"] >= result["imageS"] and result["filesystem"] == "ext4"
    assert list(tmp_path.iterdir()) == []
    for path, status in (("/etc", 404), ("/media/locked", 400)):
        with pytest.raises(module.HTTPException) as refused:
            c.test_write_speed(path)
        assert refused.value.status_code == status


def test_no_speed_test_while_images_are_written(tmp_path, monkeypatch):
    import pytest
    for busy, pending, text in ((["an experiment is running"], 0, "experiment"), ([], 2, "stitched")):
        module, c = _storage_controller(monkeypatch, busy)
        monkeypatch.setattr(c, "_get_storage_devices", lambda: [
            {"path": str(tmp_path), "writable": True, "filesystem": "ext4", "note": ""}])
        c._master.getController.return_value.getExperimentStatus.return_value = {
            "writer": {"stitchedPending": pending}}
        with pytest.raises(module.HTTPException) as refused:
            c.test_write_speed(str(tmp_path))
        assert refused.value.status_code == 409 and text in refused.value.detail
