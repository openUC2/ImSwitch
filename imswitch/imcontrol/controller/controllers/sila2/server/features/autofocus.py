"""AutofocusController: sweeps inside the limits and the reference focus, light off at the end.

Review M9: the old Autofocus reported success when ImSwitch refused or the fit failed; now a
refusal is InstrumentBusy, a sweep without a peak AutofocusFailed, a stop CommandStopped.
"""
import asyncio
import time

from ...io.errors import Busy, Refused, Stopped
from ..binding import FeatureImpl, command, validator
from . import safety
from .channels import apply_channel, check_channel

MAX_PLANES = 400


class AutofocusControllerImpl(FeatureImpl):
    IDENTIFIER = "AutofocusController"
    LOCKED = ("Autofocus", "FindSample")

    @property
    def _af(self):
        af = self.ctx.master.getController("Autofocus")
        if af is None:
            raise Refused("This setup has no autofocus.", code="AutofocusFailed")
        return af

    def _common(self, command, p):
        safety.require_homed(self.ctx)
        self.micro.camera.require_ready(p["Detector"])
        check_channel(self, command, "Channel", p["Detector"], p["Channel"])

    @validator("Autofocus")
    def _check_autofocus(self, p):
        self._common("Autofocus", p)
        if p["Step"] > p["Range"]:
            raise self.invalid("Autofocus", "Step", "Step is larger than Range.")
        if p["Range"] / p["Step"] + 1 > MAX_PLANES:
            raise self.invalid("Autofocus", "Step", f"More than {MAX_PLANES} planes.")
        z = self.micro.stage.position()["Z"]
        half = p["Range"] / 2.0
        for end in (z - half, z + half):
            safety.check_z(self.ctx, end, z)

    @validator("FindSample")
    def _check_find(self, p):
        self._common("FindSample", p)
        lo, hi = self._window(p)
        z = self.micro.stage.position()["Z"]
        for end in (lo, hi):
            safety.check_z(self.ctx, end, z)

    def _window(self, p):
        """Device-frame [lo, hi] around the reference, clipped to the Z target bounds."""
        ref = safety.reference_focus(self.ctx)
        if ref is None:
            ref = self.micro.stage.position()["Z"]
        sign = self.policy.toward_sign
        a, b = ref + sign * p["TowardSample"], ref - sign * p["AwayFromSample"]
        lo, hi = min(a, b), max(a, b)
        bounds = self.micro.stage.z_target_bounds()
        if bounds is not None:
            lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
        return lo, hi

    async def _wait(self, run, expected_s, stream=None):
        t0 = time.monotonic()
        while True:
            st = await self.io(self._af.getAutofocusStatus)
            if stream is not None:
                stream(st)
            if not st.get("isRunning"):
                return st
            if self.micro.stage.stop_event.is_set():
                await self.io(self._af.stopAutofocus)
            run.update(min(0.95, (time.monotonic() - t0) / max(expected_s, 1.0)))
            await asyncio.sleep(0.3)

    @command("Autofocus", motion=True)
    async def autofocus(self, p, run):
        planes = int(round(p["Range"] / p["Step"])) + 1
        try:
            await self.io(apply_channel, self.micro, p["Detector"], p["Channel"])
            started = await self.io(self._af.autoFocus, rangez=p["Range"], resolutionz=p["Step"])
            if isinstance(started, dict) and started.get("status") == "error":
                raise Busy(started.get("message", "ImSwitch refused the autofocus."))
            st = await self._wait(run, planes * (0.3 + p["Channel"]["ExposureTime"] / 1000))
        finally:
            await self.io(self.micro.light.all_off)
        if self.micro.stage.stop_event.is_set() or st.get("state") == "aborted":
            raise Stopped("Stop ended the autofocus.")
        quality = st.get("lastQuality")
        quality = quality if isinstance(quality, dict) else {"contrast": quality or 0.0}
        if st.get("state") != "finished" or quality.get("is_valid") is False:
            warnings = "; ".join(quality.get("warnings") or [])
            raise Refused(f"The focus sweep ended as {st.get('state')}"
                          f"{': ' + warnings if warnings else ''}.", code="AutofocusFailed")
        z = (await self.io(self.micro.stage.position))["Z"]
        return {"Result": {"FocusPosition": round(z, 3),
                           "Metric": float(quality.get("contrast") or 0.0),
                           "PlanesMeasured": max(1, planes)}}

    @command("FindSample", motion=True)
    async def find_sample(self, p, run):
        lo, hi = self._window(p)
        off = self.micro.stage.offset()["Z"]
        seen = [0]

        def stream(st):
            curve = (st.get("findSample") or {}).get("curve") or []
            for point in curve[seen[0]:]:
                if point.get("score") is not None:
                    run.send({"Measurement": {"Z": round(point["z"] + off, 3),
                                              "Metric": float(point["score"])}})
            seen[0] = len(curve)

        try:
            ch = p["Channel"]
            await self.io(self.micro.camera.set_exposure, p["Detector"], ch["ExposureTime"])
            await self.io(self.micro.camera.set_gain, p["Detector"], ch["Gain"])
            native = self.micro.light.native(ch["Illumination"], ch["Intensity"])
            started = await self.io(self._af.findSample, zMin=lo - off, zMax=hi - off,
                                    step=p["Step"], illumination=ch["Illumination"],
                                    intensity=native)
            if started.get("status") != "started":
                raise Busy(started.get("message", "ImSwitch refused the sample search."))
            st = await self._wait(run, (hi - lo) / p["Step"] * 0.5, stream)
        finally:
            await self.io(self.micro.light.all_off)
        result = st.get("findSample") or {}
        if result.get("phase") == "stopped" or self.micro.stage.stop_event.is_set():
            raise Stopped("Stop ended the sample search.")
        if result.get("phase") != "done" or result.get("bestZ") is None:
            raise Refused(result.get("message") or "No clear focus peak.", code="NoSampleFound")
        peaks = result.get("peaks") or [{}]
        return {"Result": {"FocusPosition": round(float(result["bestZ"]) + off, 3),
                           "Metric": float(peaks[0].get("score") or 0.0),
                           "PlanesMeasured": max(1, len(result.get("curve") or []))}}
