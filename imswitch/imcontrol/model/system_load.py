"""How busy the computer is: CPU, memory, disk and (Raspberry Pi) temperature."""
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


def system_load(path=None) -> Dict[str, Any]:
    """``cpuPercent`` (all cores), ``memoryPercent``, ``memoryFreeMB``, ``temperatureC`` (None
    where unknown) and, for the disk that holds ``path``, ``diskFreeGB`` and ``diskPercent``."""
    memory = psutil.virtual_memory()
    load = {"cpuPercent": _cpu_percent(), "memoryPercent": memory.percent,
            "memoryFreeMB": round(memory.available / 2 ** 20), "temperatureC": _temperature(),
            "diskFreeGB": None, "diskPercent": None}
    try:
        disk = shutil.disk_usage(path)
        load.update(diskFreeGB=round(disk.free / 1e9, 1),
                    diskPercent=round(100 * disk.used / disk.total, 1))
    except (OSError, TypeError):
        pass
    return load
