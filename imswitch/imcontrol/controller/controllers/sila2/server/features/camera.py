"""CameraController: settings with per-camera validators, health, JPEG preview."""
from ...io import images
from ..binding import FeatureImpl, command, prop, validator
from .channels import not_while_acquiring

MIB = 1024 * 1024


class CameraControllerImpl(FeatureImpl):
    IDENTIFIER = "CameraController"
    LOCKED = ("SetExposureTime", "SetGain", "SetBinning", "SnapPreview")

    def _check(self, command, parameter, detector, **values):
        self.micro.camera.require_ready(detector)
        reason = self.micro.camera.check_settings(detector, **values)
        if reason:
            raise self.invalid(command, parameter, reason)
        not_while_acquiring(self.ctx)

    @validator("SetExposureTime")
    def _v_exposure(self, p):
        self._check("SetExposureTime", "ExposureTime", p["Detector"], exposure=p["ExposureTime"])

    @validator("SetGain")
    def _v_gain(self, p):
        self._check("SetGain", "Gain", p["Detector"], gain=p["Gain"])

    @validator("SetBinning")
    def _v_binning(self, p):
        self._check("SetBinning", "Binning", p["Detector"], binning=p["Binning"])

    @validator("SnapPreview")
    def _v_snap(self, p):
        self.micro.camera.require_ready(p["Detector"])

    @command("SetExposureTime")
    async def set_exposure(self, p):
        await self.io(self.micro.camera.set_exposure, p["Detector"], p["ExposureTime"])
        return {}

    @command("SetGain")
    async def set_gain(self, p):
        await self.io(self.micro.camera.set_gain, p["Detector"], p["Gain"])
        return {}

    @command("SetBinning")
    async def set_binning(self, p):
        await self.io(self.micro.camera.set_binning, p["Detector"], p["Binning"])
        return {}

    @command("SnapPreview", motion=True)
    async def snap_preview(self, p, run):
        run.update(0.1)
        frame = await self.io(self.micro.camera.snap, p["Detector"])
        data, _, _ = await self.io(images.jpeg, frame, p["MaximalEdgeLength"], 2 * MIB)
        return {"Preview": data}

    @prop("Detectors")
    def detectors(self):
        return [self.micro.camera.info(n) for n in self.micro.camera.names()]

    @prop("DetectorSettings", period=1.0)
    def settings(self):
        return [self.micro.camera.settings(n) for n in self.micro.camera.names()]

    @prop("CameraHealth", period=2.0)
    def health(self):
        return [{"Detector": n[:128], "State": self.micro.camera.health(n)}
                for n in self.micro.camera.names()]
