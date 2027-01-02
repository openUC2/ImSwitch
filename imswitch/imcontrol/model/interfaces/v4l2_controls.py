"""V4L2 camera controls by name, the names ``v4l2-ctl --list-ctrls`` prints
(``white_balance_automatic``, ``exposure_time_absolute``, ...).

Through ioctl, so it needs neither v4l2-ctl (the ImSwitch image has none) nor
OpenCV's CAP_PROP_* mapping, which has no power-line frequency or dynamic frame
rate and whose exposure values depend on the backend. A V4L2 node may be opened
again while OpenCV streams from it; controls are shared by every handle.
Linux only.
"""
import ctypes
import errno
import fcntl
import os
import re
from typing import Dict, Optional


class _QueryCtrl(ctypes.Structure):        # struct v4l2_queryctrl
    _fields_ = [("id", ctypes.c_uint32), ("type", ctypes.c_uint32), ("name", ctypes.c_char * 32),
                ("minimum", ctypes.c_int32), ("maximum", ctypes.c_int32), ("step", ctypes.c_int32),
                ("default_value", ctypes.c_int32), ("flags", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 2)]


class _Control(ctypes.Structure):          # struct v4l2_control
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


def _iowr(nr, struct):
    return (3 << 30) | (ctypes.sizeof(struct) << 16) | (ord("V") << 8) | nr


VIDIOC_G_CTRL = _iowr(27, _Control)
VIDIOC_S_CTRL = _iowr(28, _Control)
VIDIOC_QUERYCTRL = _iowr(36, _QueryCtrl)
FLAG_DISABLED, FLAG_INACTIVE, FLAG_NEXT_CTRL = 0x0001, 0x0010, 0x80000000
TYPE_INTEGER, TYPE_BOOLEAN, TYPE_MENU, TYPE_CTRL_CLASS = 1, 2, 3, 6


def control_name(label: str) -> str:
    """The driver's label as v4l2-ctl names it: 'Exposure Time, Absolute' -> 'exposure_time_absolute'."""
    return re.sub(r"[^0-9a-z]+", "_", label.lower()).strip("_")


class V4L2Controls:
    """Controls of one V4L2 device node, e.g. ``/dev/v4l/by-id/usb-...-video-index0``."""

    def __init__(self, device: str):
        self.device = device
        self._controls: Optional[Dict[str, dict]] = None

    def _ioctl(self, request, arg):
        fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        try:
            fcntl.ioctl(fd, request, arg)
        finally:
            os.close(fd)

    def controls(self, refresh: bool = False) -> Dict[str, dict]:
        """{name: {id, type, min, max, step, default, value, inactive}}; {} when the
        node cannot be queried."""
        if self._controls is not None and not refresh:
            return self._controls
        found = {}
        try:
            fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        except OSError:
            return {}
        try:
            q = _QueryCtrl(id=FLAG_NEXT_CTRL)
            while True:
                try:
                    fcntl.ioctl(fd, VIDIOC_QUERYCTRL, q)
                except OSError:
                    break
                if q.type in (TYPE_INTEGER, TYPE_BOOLEAN, TYPE_MENU) and not q.flags & FLAG_DISABLED:
                    c = _Control(id=q.id)
                    try:
                        fcntl.ioctl(fd, VIDIOC_G_CTRL, c)
                        value = int(c.value)
                    except OSError:
                        value = None
                    found[control_name(q.name.decode(errors="replace"))] = {
                        "id": int(q.id), "type": int(q.type), "min": int(q.minimum),
                        "max": int(q.maximum), "step": int(q.step) or 1,
                        "default": int(q.default_value), "value": value,
                        "inactive": bool(q.flags & FLAG_INACTIVE)}
                q = _QueryCtrl(id=q.id | FLAG_NEXT_CTRL)
        finally:
            os.close(fd)
        self._controls = found
        return found

    def has(self, name: str) -> bool:
        return name in self.controls()

    def get(self, name: str) -> Optional[int]:
        info = self.controls().get(name)
        if info is None:
            return None
        c = _Control(id=info["id"])
        try:
            self._ioctl(VIDIOC_G_CTRL, c)
        except OSError:
            return None
        return int(c.value)

    def set(self, name: str, value) -> int:
        """Set a control (clamped to its range and step) and return what the camera
        reads back. KeyError: no such control; OSError: the camera refused it."""
        info = self.controls().get(name)
        if info is None:
            raise KeyError(f"{self.device} has no control '{name}'")
        v = int(round(float(value)))
        v = min(max(v, info["min"]), info["max"])
        v = info["min"] + (v - info["min"]) // info["step"] * info["step"]
        try:
            self._ioctl(VIDIOC_S_CTRL, _Control(id=info["id"], value=v))
        except OSError as e:
            if e.errno == errno.EACCES and info["inactive"]:
                raise OSError(e.errno, f"'{name}' is inactive (an automatic mode is on)") from e
            raise
        read = self.get(name)
        info["value"] = v if read is None else read
        return info["value"]
