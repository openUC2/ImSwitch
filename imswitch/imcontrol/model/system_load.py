"""How busy the computer is: CPU, memory, disk and (Raspberry Pi) temperature."""
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

_lock = threading.Lock()
_cpu = {"at": 0.0, "percent": 0.0}
CPU_PERIOD_S = 0.5      # several browsers ask: they share one reading


def _cpu_percent() -> float:
    with _lock:
        now = time.monotonic()
        if now - _cpu["at"] >= CPU_PERIOD_S:
            _cpu.update(at=now, percent=psutil.cpu_percent(None))   # since the last reading
        return _cpu["percent"]


def _temperature() -> Optional[float]:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def _realpath(path) -> str:
    return os.path.realpath(str(path))


def _mount_device(path) -> Optional[str]:
    """The device of the mounted file system that holds ``path`` (e.g. /dev/mmcblk0p2)."""
    path = _realpath(path)
    best = None
    for part in psutil.disk_partitions(all=False):
        mount = part.mountpoint.rstrip("/") or "/"
        inside = path == mount or path.startswith(mount if mount.endswith("/") else mount + "/")
        if inside and (best is None or len(mount) > len(best.mountpoint)):
            best = part
    return best.device if best else None


def disk_kind(path) -> Optional[str]:
    """What the recordings are written to, on Linux: ``"sdcard"``, ``"usb2"``, ``"usb3"``,
    ``"nvme"`` or ``"other"``; None where it cannot be told (other systems, network folders).
    A USB device says its link speed in Mbit/s in sysfs: 480 is USB 2, 5000 and more USB 3."""
    try:
        device = _mount_device(path)
        if not device or not device.startswith("/dev/"):
            return None
        name = os.path.basename(device)
        if name.startswith("mmcblk"):
            return "sdcard"
        if name.startswith("nvme"):
            return "nvme"
        node = Path(_realpath(f"/sys/class/block/{name}"))
        if not node.exists():
            return None
        if "/usb" not in node.as_posix():
            return "other"
        for parent in node.parents:
            speed = parent / "speed"
            if speed.is_file():
                return "usb3" if float(speed.read_text().strip()) >= 5000 else "usb2"
        return "other"
    except (OSError, ValueError):
        return None


def system_load(path=None) -> Dict[str, Any]:
    """``cpuPercent`` (all cores), ``memoryPercent``, ``memoryFreeMB``, ``temperatureC`` (None
    where unknown) and, for the disk that holds ``path``, ``diskFreeGB``, ``diskPercent`` and
    ``diskKind`` (see ``disk_kind``)."""
    memory = psutil.virtual_memory()
    load = {"cpuPercent": _cpu_percent(), "memoryPercent": memory.percent,
            "memoryFreeMB": round(memory.available / 2 ** 20), "temperatureC": _temperature(),
            "diskFreeGB": None, "diskPercent": None, "diskKind": None}
    try:
        disk = shutil.disk_usage(path)
        load.update(diskFreeGB=round(disk.free / 1e9, 1),
                    diskPercent=round(100 * disk.used / disk.total, 1), diskKind=disk_kind(path))
    except (OSError, TypeError):
        pass
    return load
