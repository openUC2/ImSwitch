"""The acquisition engine of the SiLA imaging commands (IMPLEMENTATION.md step 11).

One software loop for every imaging command: per position Z goes to the safe position, XY
moves, Z goes to the resolved focus (reference + offset, optional autofocus), then for each
channel and plane the camera is set, the light switched on for the exposure only, a fresh
frame taken and written through ``storage.NgffImage`` before its record is indexed and
announced (``on_image``). Stop (StopRun, StopAll) ends the run after the current image; a
deadline ends it with "deadline exceeded". The light is off and the camera settings restored
in every case (review M4: a failed or stopped run reported success; now the final state and
its errors are the result).

Deviation from IMPLEMENTATION.md 11.3 (multi-position runs through
startWellplateExperiment with a frame listener): one loop gives every image a record, a
preview and a defined stop for all commands, without changing ExperimentController. It is
slower than the experiment's hardware-timed modes; a later version can hand plain grids to
the experiment engine once it reports frames.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from . import images
from .devices import wait_s
from .errors import Refused, SilaIOError, Stopped


@dataclass
class Plan:
    positions: List[dict]            # {Label, X, Y, Z (device or None), Well, Field}
    detector: str
    channels: List[dict]             # ChannelSettings
    focus: Optional[dict] = None     # FocusSettings; None: Z stays (AcquireImage)
    zstack: Optional[dict] = None
    settle_ms: float = 0.0
    preview_edge: Optional[int] = None
    deadline: Optional[float] = None   # time.monotonic()
    move_xy: bool = True
    labware_focus: Optional[float] = None   # plate focus for "plate focus"
    objective_focus: Optional[float] = None
    current_z: Optional[float] = None
    extra: dict = field(default_factory=dict)


class DeadlineExceeded(SilaIOError):
    code = "DeadlineExceeded"


def z_planes(center: float, zstack: Optional[dict], sign: int) -> List[float]:
    if not zstack:
        return [center]
    step = max(0.1, float(zstack["Step"]))
    lo = -float(zstack["AwayFromSample"])
    hi = float(zstack["TowardSample"])
    n = int(round((hi - lo) / step)) + 1
    return [center + sign * (lo + i * step) for i in range(max(1, n))]


def image_order(n_channels: int, n_z: int, order: str):
    if order == "z then channel":
        return [(c, z) for c in range(n_channels) for z in range(n_z)]
    return [(c, z) for z in range(n_z) for c in range(n_channels)]


class Engine:
    def __init__(self, micro, runs, policy, plates=None, logger=None):
        self.micro = micro
        self.runs = runs
        self.policy = policy
        self._logger = logger
        self._stop = threading.Event()
        self.running = False
        self.limiter = images.RateLimiter(policy.preview_rate)

    def stop(self) -> bool:
        """End the running run after the current image; True when one ran."""
        self._stop.set()
        return self.running

    def _stopped(self, plan: Plan) -> None:
        if self._stop.is_set() or self.micro.stage.stop_event.is_set():
            raise Stopped("The run was stopped.")
        if plan.deadline is not None and time.monotonic() > plan.deadline:
            raise DeadlineExceeded("MaximumDuration has passed.")

    # -- focus ------------------------------------------------------------------------------------
    def _reference(self, plan: Plan, pos: dict) -> Optional[float]:
        f = plan.focus
        if f is None:
            return None
        kind = f["ZReference"]
        if kind == "given":
            return pos["Z"]
        if kind == "current":
            return plan.current_z
        if kind == "objective focus":
            return plan.objective_focus
        return plan.labware_focus

    def _autofocus(self, plan: Plan) -> bool:
        af = self.micro.master.getController("Autofocus")
        if af is None:
            return False
        f = plan.focus
        ch = (f.get("AutofocusChannel") or [plan.channels[0]])[0]
        self._apply(plan, ch)
        try:
            started = af.autoFocus(rangez=f["Range"], resolutionz=f["Step"])
            if isinstance(started, dict) and started.get("status") == "error":
                return False
            while af.getAutofocusStatus().get("isRunning"):
                self._stopped(plan)
                time.sleep(0.2)
            return af.getAutofocusStatus().get("state") == "finished"
        finally:
            self.micro.light.all_off()

    def _focus(self, plan: Plan, index: int, pos: dict, shift: List[float]) -> tuple:
        """Move Z for a position; (z, outcome). shift[0] carries a first-position AF delta."""
        ref = self._reference(plan, pos)
        if ref is None:
            return self.micro.stage.position()["Z"], "not run"
        target = ref + self.policy.toward_sign * float(plan.focus.get("ZOffset", 0.0)) + shift[0]
        self.micro.stage.move_z(target)
        mode = plan.focus.get("Autofocus", "none")
        if mode == "none" or (mode == "first position" and index > 0):
            return target, "not run" if mode == "none" else "succeeded"
        if self._autofocus(plan):
            z = self.micro.stage.position()["Z"]
            if mode == "first position":
                shift[0] = z - target
            return z, "succeeded"
        policy = plan.focus.get("OnFailure", "fail run")
        if policy == "fail run":
            raise Refused("The autofocus found no focus.", code="AutofocusFailed")
        self.micro.stage.move_z(target)
        return target, "failed"

    # -- images -----------------------------------------------------------------------------------
    def _apply(self, plan: Plan, ch: dict) -> float:
        self.micro.camera.set_exposure(plan.detector, ch["ExposureTime"])
        self.micro.camera.set_gain(plan.detector, ch["Gain"])
        return self.micro.light.native(ch["Illumination"], ch["Intensity"])

    def _snap(self, plan: Plan, ch: dict):
        """Light on for the exposure only."""
        self.micro.light.set(ch["Illumination"], ch["Intensity"])
        try:
            wait_s(plan.settle_ms / 1000.0)
            return self.micro.camera.snap(plan.detector)
        finally:
            self.micro.light.off(ch["Illumination"])

    def _record(self, run, plan, index, pos, c, zi, frame, native, outcome, base) -> dict:
        lo, hi = images.stretch(frame)[1:]
        ch = plan.channels[c]
        return {**base, "RunId": run.id, "PositionIndex": index, "Label": pos.get("Label", ""),
                "Well": [pos["Well"]] if pos.get("Well") else [],
                "Field": [{"Column": pos["Field"][0], "Row": pos["Field"][1]}]
                if pos.get("Field") else [],
                "ChannelIndex": c, "ZIndex": zi,
                "Channel": channel_record(self.micro, ch, native),
                "Position": {k: round(v, 3) for k, v in self.micro.stage.position().items()},
                "FocusOutcome": outcome, "Width": int(frame.shape[1]),
                "Height": int(frame.shape[0]),
                "SamplesPerPixel": 3 if frame.ndim == 3 and frame.shape[-1] == 3 else 1,
                "DisplayMinimum": lo, "DisplayMaximum": hi, "AcquiredAt": time.time()}

    def _preview(self, plan: Plan, frame) -> tuple:
        if not plan.preview_edge:
            return None, "not requested"
        if not self.limiter.allow():
            return None, "rate limited"
        data = images.jpeg(frame, plan.preview_edge, 256 * 1024)[0]
        return data, "included"

    def _position(self, run, plan, index, pos, shift, base, on_image) -> None:
        stage = self.micro.stage
        if plan.move_xy:
            stage.retract()
            stage.move_xy(pos["X"], pos["Y"])
            wait_s(plan.settle_ms / 1000.0)
        z, outcome = self._focus(plan, index, pos, shift)
        planes = z_planes(z, plan.zstack, self.policy.toward_sign)
        order = (plan.zstack or {}).get("Order", "channel then z")
        names = [ch["Illumination"] for ch in plan.channels]
        for c, zi in image_order(len(plan.channels), len(planes), order):
            self._stopped(plan)
            if len(planes) > 1:
                stage.move_z(planes[zi])
            ch = plan.channels[c]
            native = self._apply(plan, ch)
            frame = self._snap(plan, ch)
            rec = self._record(run, plan, index, pos, c, zi, frame, native, outcome, base)
            rec = run.add_image(frame, rec, len(plan.channels), len(planes), names,
                                base["PixelSize"][0] if base["PixelSize"] else None,
                                (pos["X"], pos["Y"], planes[0]), base["BitDepth"])
            preview, status = self._preview(plan, frame)
            on_image(rec, preview, status)
        run.meta["PositionsDone"] = index + 1

    def execute(self, run, plan: Plan, base: dict,
                on_image: Callable[[dict, Optional[bytes], str], None]) -> tuple:
        """Run the plan; (final state, errors). Never raises for the run's own failures."""
        self._stop.clear()
        self.running = True
        camera_state = self.micro.camera.snapshot(plan.detector)
        errors, state, shift = [], "completed", [0.0]
        try:
            for index, pos in enumerate(plan.positions):
                try:
                    self._position(run, plan, index, pos, shift, base, on_image)
                except Refused as e:
                    if e.code == "AutofocusFailed" and \
                            (plan.focus or {}).get("OnFailure") == "skip position":
                        errors.append({"Code": "position skipped", "Message": str(e)})
                        continue
                    raise
        except Stopped as e:
            state = "stopped"
            errors.append({"Code": "stopped", "Message": str(e)})
        except DeadlineExceeded as e:
            state = "failed"
            errors.append({"Code": "deadline exceeded", "Message": str(e)})
        except SilaIOError as e:
            state = "failed"
            errors.append({"Code": _code(e.code), "Message": f"{e.code}: {e}"[:2048]})
        except Exception as e:
            state = "failed"
            errors.append({"Code": "acquisition failed", "Message": f"{type(e).__name__}: {e}"})
        finally:
            self.micro.light.all_off()
            self.micro.camera.restore(plan.detector, camera_state)
            self.running = False
        return state, errors


def channel_record(micro, ch: dict, native: Optional[float]) -> dict:
    """ChannelRecord of a channel as used."""
    wavelength = micro.light.wavelength(ch["Illumination"]) \
        if ch["Illumination"] in micro.light.names() else None
    return {"Illumination": ch["Illumination"][:128], "Intensity": float(ch["Intensity"]),
            "NativeIntensity": float(native or 0.0), "ExposureTime": float(ch["ExposureTime"]),
            "Gain": float(ch["Gain"]), "ExcitationWavelength": [wavelength] if wavelength else []}


def _code(code: str) -> str:
    return {"AutofocusFailed": "autofocus failed", "CameraNotReady": "camera not ready",
            "StorageFull": "storage full"}.get(code, "acquisition failed")
