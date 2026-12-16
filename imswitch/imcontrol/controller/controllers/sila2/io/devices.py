"""Cameras and light sources.

Cameras: the acquisition detectors of the setup, their ranges and state, one fresh frame
(``snap``), and a snapshot/restore of exposure, gain, binning and trigger around a run.

Light: lasers and LEDs of ``lasersManager`` without pump and valve channels, the ``LEDs``
block, and the LED-matrix channels "LED Matrix Ring" and "LED Matrix DPC" that
ExperimentController offers. SiLA intensities are percent of each source's native range
(``valueRangeMin``..``valueRangeMax``; 0..255 for the matrix), capped per source by
sila2.maxIntensityPercent.
"""
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .errors import CameraNotReady, IlluminationFault, NotAvailable

RING, DPC = "LED Matrix Ring", "LED Matrix DPC"


def _param(detector, name):
    p = (getattr(detector, "parameters", {}) or {}).get(name)
    return p


def _num(value, default=0.0) -> float:
    try:
        v = float(value)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


class CameraIO:
    def __init__(self, master, logger=None):
        self._master = master
        self._logger = logger
        self.max_edge = 4096

    @property
    def manager(self):
        return self._master.detectorsManager

    def names(self) -> List[str]:
        try:
            return list(self.manager.getAllDeviceNames(lambda d: d.forAcquisition))
        except Exception:
            return []

    def detector(self, name: str):
        if name not in self.names():
            raise NotAvailable(f"No camera {name!r}.")
        return self.manager[name]

    def info(self, name: str) -> dict:
        d = self.detector(name)
        exposure, gain = _param(d, "exposure"), _param(d, "gain")
        shape = tuple(getattr(d, "fullShape", None) or getattr(d, "shape", (1, 1)))
        bits = getattr(d, "bitDepth", None)
        return {
            "Name": name, "SensorWidth": max(1, int(shape[1] if len(shape) > 1 else shape[0])),
            "SensorHeight": max(1, int(shape[0])),
            "BitDepth": int(bits) if bits else (8 if self._is_rgb(d) else 16),
            "IsColor": self._is_rgb(d),
            "ExposureMinimum": max(0.0, _num(getattr(exposure, "valueMin", 0.0))),
            "ExposureMaximum": max(0.0, _num(getattr(exposure, "valueMax", 10000.0), 10000.0)),
            "GainMinimum": _num(getattr(gain, "valueMin", 0.0)),
            "GainMaximum": _num(getattr(gain, "valueMax", 0.0)),
            "SupportedBinnings": [int(b) for b in (self._binnings(d) or [1])],
            "GainScale": "native",
        }

    @staticmethod
    def _is_rgb(d) -> bool:
        try:
            return bool(d.isRGB)
        except Exception:
            return False

    @staticmethod
    def _binnings(d) -> List[int]:
        try:
            return [int(b) for b in d.supportedBinnings]
        except Exception:
            return [1]

    def ranges(self) -> dict:
        """Union of exposure and gain ranges and binnings over the acquisition cameras, and the
        longest frame edge (startup constraints)."""
        infos = [self.info(n) for n in self.names()]
        if not infos:
            return {"exposure": (0.01, 10000.0), "gain": (0.0, 100.0), "binnings": [1],
                    "max_edge": 4096}
        return {
            "exposure": (min(i["ExposureMinimum"] for i in infos) or 0.01,
                         max(i["ExposureMaximum"] for i in infos)),
            "gain": (min(i["GainMinimum"] for i in infos), max(i["GainMaximum"] for i in infos)),
            "binnings": sorted({b for i in infos for b in i["SupportedBinnings"]}),
            "max_edge": max(max(i["SensorWidth"], i["SensorHeight"]) for i in infos),
        }

    def settings(self, name: str) -> dict:
        d = self.detector(name)
        exposure, gain = _param(d, "exposure"), _param(d, "gain")
        return {"Detector": name, "ExposureTime": max(0.0, _num(getattr(exposure, "value", 0))),
                "Gain": _num(getattr(gain, "value", 0)),
                "Binning": max(1, int(getattr(d, "binning", 1) or 1))}

    def health(self, name: str) -> str:
        d = self.detector(name)
        if getattr(d, "isPlaceholder", False) is True:
            return "placeholder"
        live = self._master.getController("LiveView")
        try:
            if live is not None and live.getCameraHealth().get(name, {}).get("stalled"):
                return "stalled"
        except Exception:
            return "unknown"
        return "ready"

    def require_ready(self, name: str) -> None:
        state = self.health(name)
        if state != "ready":
            raise CameraNotReady(f"Camera {name} is {state}: its images would be fake or "
                                 "missing. Restart ImSwitch or check the camera.")

    def check_settings(self, name: str, exposure: Optional[float] = None,
                       gain: Optional[float] = None, binning: Optional[int] = None) -> str:
        """'' when the values fit this camera, else the reason."""
        i = self.info(name)
        if exposure is not None and not i["ExposureMinimum"] <= exposure <= i["ExposureMaximum"]:
            return (f"Exposure {exposure} ms is outside {i['ExposureMinimum']}.."
                    f"{i['ExposureMaximum']} ms of {name}.")
        if gain is not None and i["GainMaximum"] > i["GainMinimum"] and \
                not i["GainMinimum"] <= gain <= i["GainMaximum"]:
            return f"Gain {gain} is outside {i['GainMinimum']}..{i['GainMaximum']} of {name}."
        if binning is not None and binning not in i["SupportedBinnings"]:
            return f"{name} supports binning {i['SupportedBinnings']}, not {binning}."
        return ""

    def _settings_controller(self):
        c = self._master.getController("Settings")
        if c is None:
            raise NotAvailable("The Settings controller is not loaded.")
        return c

    def set_exposure(self, name: str, ms: float) -> None:
        self._settings_controller().setDetectorExposureTime(detectorName=name, exposureTime=ms)

    def set_gain(self, name: str, gain: float) -> None:
        self._settings_controller().setDetectorGain(detectorName=name, gain=gain)

    def set_binning(self, name: str, binning: int) -> None:
        reply = self._settings_controller().setDetectorBinning(detectorName=name,
                                                               binning=int(binning))
        if isinstance(reply, dict) and reply.get("success") is False:
            raise NotAvailable(str(reply.get("error") or reply))

    def snap(self, name: str) -> np.ndarray:
        """One frame taken after this call."""
        exp = self._master.getController("Experiment")
        if exp is not None and getattr(getattr(exp, "mDetector", None), "name", None) == name:
            return np.asarray(exp.grabCameraFrame())
        frames = self._master.getController("Recording").snapNumpy()
        frame = frames.get(name)
        if frame is None:
            raise CameraNotReady(f"No frame from camera {name}.")
        return np.asarray(frame)

    def pixel_size(self, name: str) -> Optional[float]:
        px = getattr(self.detector(name), "pixelSizeUm", None)
        try:
            value = float(px[-1])
        except (TypeError, IndexError, ValueError):
            return None
        return value if value > 0 else None

    def bit_depth(self, name: str) -> int:
        return self.info(name)["BitDepth"]

    # -- camera state around a run (IMPLEMENTATION.md step 3.5) -----------------------------
    def snapshot(self, name: str) -> dict:
        state = dict(self.settings(name))
        settings = self._master.getController("Settings")
        try:
            state["trigger"] = settings.getDetectorCurrentTriggerType(detectorName=name)
        except Exception:
            state["trigger"] = None
        return state

    def restore(self, name: str, state: dict) -> None:
        try:
            current = self.settings(name)
            if state.get("ExposureTime") and current["ExposureTime"] != state["ExposureTime"]:
                self.set_exposure(name, state["ExposureTime"])
            if current["Gain"] != state.get("Gain"):
                self.set_gain(name, state["Gain"])
            if state.get("Binning") and current["Binning"] != state["Binning"]:
                self.set_binning(name, state["Binning"])
            if state.get("trigger"):
                self._settings_controller().setDetectorTriggerType(
                    detectorName=name, triggerType=state["trigger"])
        except Exception as e:
            if self._logger:
                self._logger.warning(f"SiLA: could not restore camera {name}: {e}")


class LightIO:
    def __init__(self, master, policy, logger=None):
        self._master = master
        self._policy = policy
        self._logger = logger
        self._mutex = threading.Lock()
        self._matrix_on = {}          # matrix channel -> percent
        self.off_at = {}              # source -> epoch seconds of the automatic switch-off

    def _exp(self):
        return self._master.getController("Experiment")

    def _lasers(self) -> Dict[str, object]:
        lasers = getattr(self._master, "lasersManager", None)
        if lasers is None:
            return {}
        used = set()
        for group in ("pumpsManager", "valvesManager"):
            mgr = getattr(self._master, group, None)
            try:
                if mgr is not None and mgr.hasDevices():
                    used |= {n for n in mgr.execOnAll(
                        lambda d: getattr(d, "laserName", None)).values() if n}
            except Exception:
                pass
        return {n: lasers[n] for n in lasers.getAllDeviceNames() if n not in used}

    def _leds(self) -> Dict[str, object]:
        leds = getattr(self._master, "LEDsManager", None)
        try:
            return {n: leds[n] for n in leds.getAllDeviceNames()} if leds is not None else {}
        except Exception:
            return {}

    def _matrix(self):
        exp = self._exp()
        return getattr(exp, "_ledMatrix", None) if exp is not None else None

    def names(self) -> List[str]:
        out = list(self._lasers()) + [n for n in self._leds() if n not in self._lasers()]
        if self._matrix() is not None:
            out += [RING, DPC]
        return out

    def info(self, name: str) -> dict:
        if name in (RING, DPC):
            return {"Name": name, "Kind": "led matrix ring" if name == RING else "led matrix dpc",
                    "Wavelength": [], "MaximumPower": [],
                    "IntensityCap": self._policy.intensity_cap(name), "NativeScale": "pwm count"}
        device = self._device(name)
        wavelength = _num(getattr(device, "wavelength", 0))
        units = str(getattr(device, "valueUnits", "") or "")
        kind = "led" if (name in self._leds() or "led" in name.lower()) else "laser"
        max_power = _num(getattr(device, "valueRangeMax", 0)) if units == "mW" else 0
        return {"Name": name, "Kind": kind,
                "Wavelength": [wavelength] if wavelength > 0 else [],
                "MaximumPower": [max_power] if max_power > 0 else [],
                "IntensityCap": self._policy.intensity_cap(name),
                "NativeScale": "milliwatt" if units == "mW" else "driver value"}

    def wavelength(self, name: str) -> Optional[float]:
        w = self.info(name)["Wavelength"]
        return w[0] if w else None

    def _device(self, name: str):
        devices = {**self._leds(), **self._lasers()}
        if name not in devices:
            raise NotAvailable(f"No light source {name!r}.")
        return devices[name]

    def _range(self, device) -> Tuple[float, float]:
        lo = _num(getattr(device, "valueRangeMin", 0.0))
        hi = _num(getattr(device, "valueRangeMax", 1.0), 1.0)
        return lo, (hi if hi > lo else lo + 1.0)

    def native(self, name: str, percent: float) -> float:
        if name in (RING, DPC):
            return round(255 * percent / 100.0)
        lo, hi = self._range(self._device(name))
        return lo + (hi - lo) * percent / 100.0

    def set(self, name: str, percent: float) -> float:
        """Switch a source on at percent of its range; returns the native value."""
        cap = self._policy.intensity_cap(name)
        if percent > cap:
            raise IlluminationFault(f"{name}: {percent} % is above its cap of {cap} %.")
        native = self.native(name, percent)
        try:
            if name in (RING, DPC):
                self._set_matrix(name, int(native))
            else:
                device = self._device(name)
                device.setValue(native, getReturn=True) if _takes_return(device.setValue) \
                    else device.setValue(native)
                device.setEnabled(True, getReturn=True) if _takes_return(device.setEnabled) \
                    else device.setEnabled(True)
        except NotAvailable:
            raise
        except Exception as e:
            raise IlluminationFault(f"{name}: {type(e).__name__}: {e}") from None
        return native

    def _set_matrix(self, name: str, value: int) -> None:
        exp = self._exp()
        info = getattr(getattr(exp, "ExperimentParams", None), "ledMatrixInfo", None) or {}
        if name == RING:
            exp.set_led_matrix_pattern(kind="ring", radius=int(info.get("maxRingRadius", 4)),
                                       intensity_r=value, intensity_g=value, intensity_b=value)
        else:
            exp.set_led_matrix_pattern(kind="halves", direction="top", intensity_g=value)
        with self._mutex:
            self._matrix_on[name] = value * 100.0 / 255.0

    def off(self, name: str) -> None:
        self.off_at.pop(name, None)
        try:
            if name in (RING, DPC):
                exp = self._exp()
                if exp is not None:
                    exp.set_led_matrix_pattern(kind="off", settle_s=0)
                with self._mutex:
                    self._matrix_on.clear()
                return
            device = self._device(name)
            device.setEnabled(False, getReturn=True) if _takes_return(device.setEnabled) \
                else device.setEnabled(False)
        except NotAvailable:
            raise
        except Exception as e:
            raise IlluminationFault(f"{name}: {type(e).__name__}: {e}") from None

    def all_off(self) -> List[dict]:
        """Every source off; a report per source (never raises)."""
        report = []
        for name in self.names():
            if name == DPC and any(r["Source"] == RING for r in report):
                report.append({"Source": name, "Off": report[-1]["Off"],
                               "Message": "The LED matrix is one device."})
                continue
            try:
                self.off(name)
                report.append({"Source": name, "Off": True, "Message": ""})
            except Exception as e:
                report.append({"Source": name, "Off": False, "Message": str(e)[:1000]})
        return report

    def state(self) -> List[dict]:
        out = []
        for name in self.names():
            if name in (RING, DPC):
                with self._mutex:
                    pct = self._matrix_on.get(name, 0.0)
                on = pct > 0
            else:
                device = self._device(name)
                lo, hi = self._range(device)
                on = bool(getattr(device, "enabled", False))
                value = _num(getattr(device, "power", getattr(device, "value", lo)), lo)
                pct = min(100.0, max(0.0, (value - lo) * 100.0 / (hi - lo))) if on else 0.0
            off_at = self.off_at.get(name)
            out.append({"Source": name, "On": on, "Intensity": round(pct, 3),
                        "OffAt": [off_at] if (on and off_at) else []})
        return out

    def any_on(self) -> bool:
        return any(s["On"] for s in self.state())


def _takes_return(fn) -> bool:
    import inspect
    try:
        return "getReturn" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def wait_s(seconds: float, stop_event=None) -> bool:
    """Sleep; False when stop_event was set meanwhile."""
    end = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < end:
        if stop_event is not None and stop_event.is_set():
            return False
        time.sleep(min(0.05, max(0.0, end - time.monotonic())))
    return not (stop_event is not None and stop_event.is_set())
