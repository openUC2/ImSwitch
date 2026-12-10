"""ImagingController: runs that write files (AcquireImage, AcquireImageAt, ImagePositions,
ImagePlatePositions, ImageWells) and CaptureImage, which returns one image and writes none
(D4). Every run checks its positions, image count and settings before the first move, has a
RunId from the start (ActiveRun) and ends with its true state (review M4).
"""
import asyncio
import time

from ...io import images
from ...io.acquisition import Plan
from ...io.errors import Refused, SilaIOError
from ..binding import FeatureImpl, command, from_epoch, validator
from . import safety
from .channels import check_channel, record as channel_record
from .runview import budgeted, preview_out, run_summary

RUNS = ("AcquireImage", "AcquireImageAt", "ImagePositions", "ImagePlatePositions", "ImageWells")
KIND = {"AcquireImage": "snapshot", "AcquireImageAt": "snapshot", "ImagePositions": "positions",
        "ImagePlatePositions": "plate positions", "ImageWells": "wells"}
STATE_ERRORS = {"deadline exceeded": "DeadlineExceeded", "stopped": "AcquisitionStopped",
                "autofocus failed": "AutofocusFailed", "camera not ready": "CameraNotReady",
                "storage full": "StorageFull"}


class ImagingControllerImpl(FeatureImpl):
    IDENTIFIER = "ImagingController"
    LOCKED = RUNS + ("CaptureImage",)

    # -- planning -------------------------------------------------------------------------------
    def _labware(self, p) -> str:
        given = p.get("Labware")
        if isinstance(given, str):
            return given
        if given:
            return given[0]
        load = safety.labware_load_name(self.ctx)
        if not load:
            raise Refused("No labware on the stage; give Labware or hand a plate over.",
                          code="NoLabwareOnStage")
        return load

    def _fov(self, detector: str):
        info, px = self.micro.camera.info(detector), self.micro.camera.pixel_size(detector)
        if not px:
            raise Refused("The objective in the beam has no calibrated pixel size.",
                          code="PixelSizeNotCalibrated")
        return info["SensorWidth"] * px, info["SensorHeight"] * px

    def _positions(self, command: str, p) -> list:
        if command == "AcquireImage":
            pos = self.micro.stage.position()
            return [{"Label": "", "X": pos["X"], "Y": pos["Y"], "Z": None}]
        if command == "AcquireImageAt":
            return [_imaging_position(p["Position"])]
        if command == "ImagePositions":
            return [_imaging_position(q) for q in p["Positions"]]
        load = self._labware(p)
        if command == "ImagePlatePositions":
            out = []
            for q in p["Positions"]:
                if p["Labware"] and not self.ctx.plates.inside_footprint(load, (q["X"], q["Y"])):
                    raise self.invalid(command, "Positions",
                                       f"{q['Label'] or (q['X'], q['Y'])} lies outside {load}.")
                x, y = self.ctx.plates.offset_to_device(load, (q["X"], q["Y"]))
                out.append({"Label": q["Label"], "X": x, "Y": y, "Z": None})
            return out
        return self._well_fields(p, load)

    def _well_fields(self, p, load: str) -> list:
        bad = self.ctx.plates.check_wells(load, p["Wells"])
        if bad:
            raise self.invalid("ImageWells", "Wells", f"{load} has no well {', '.join(bad)}.")
        fx, fy = self._fov(p["Detector"])
        overlap = 1.0 - p["Overlap"] / 100.0
        nx, ny = p["FieldsX"], p["FieldsY"]
        out = []
        for well, x, y in self.ctx.plates.well_positions(load, p["Wells"]):
            for iy in range(ny):
                for ix in range(nx):
                    out.append({"Label": f"{well}_{ix}_{iy}" if nx * ny > 1 else well,
                                "X": x + (ix - (nx - 1) / 2) * fx * overlap,
                                "Y": y + (iy - (ny - 1) / 2) * fy * overlap,
                                "Z": None, "Well": well, "Field": (ix, iy)})
        return out

    def _focus_values(self, command: str, p) -> dict:
        focus = p.get("Focus")
        out = {"objective_focus": None, "labware_focus": None}
        index = self.micro.objective.current()
        if index is not None:
            out["objective_focus"] = self.micro.objective.stored_focus(index)
        if focus and focus["ZReference"] == "plate focus":
            load = self._labware(p)
            self.ctx.plates.placement(load)
            z = self.ctx.plates.plate_focus().get(load, {}).get(str((index or 0) + 1))
            if z is None:
                raise Refused(f"{load} has no taught focus for this objective.",
                              code="PlateFocusNotTaught")
            out["labware_focus"] = float(z)
        if focus and focus["ZReference"] == "objective focus" and out["objective_focus"] is None:
            raise Refused("The objective has no stored focus.", code="FocusSafetyLimit")
        return out

    def _check_z(self, p, positions, values) -> None:
        focus = p.get("Focus")
        if not focus:
            return
        sign, zs = self.policy.toward_sign, p.get("ZStack") or []
        toward = zs[0]["TowardSample"] if zs else 0.0
        af = focus["Range"] / 2 if focus["Autofocus"] != "none" else 0.0
        current = self.micro.stage.position()["Z"]
        for pos in positions:
            ref = {"given": pos["Z"], "current": current,
                   "objective focus": values["objective_focus"],
                   "plate focus": values["labware_focus"]}[focus["ZReference"]]
            if ref is None:
                raise self.invalid("ImagePositions", "Focus",
                                   "ZReference Given needs a Z for every position.")
            top = ref + sign * (focus["ZOffset"] + toward + af)
            safety.check_z(self.ctx, top, self.micro.stage.safe_z())

    def _check(self, command: str, p) -> None:
        ctx = self.ctx
        crid = p.get("ClientRequestId") or ""
        earlier = ctx.runs.by_request(crid) if crid else None
        if earlier is not None:
            if earlier.state in ("running", "paused", "stopping"):
                raise Refused(f"Run {earlier.id} of this request is still running.",
                              code="DuplicateRequest")
            return   # the body returns the earlier run
        detector = p["Detector"]
        self.micro.camera.require_ready(detector)
        for ch in p.get("Channels") or [p.get("Channel")]:
            check_channel(self, command, "Channels", detector, ch)
        if ctx.policy.require_plate_for_imaging and not ctx.handover.labware:
            raise Refused("No labware on the stage.", code="NoLabwareOnStage")
        index = self.micro.objective.current()
        needs_px = command == "ImageWells" or ctx.policy.require_pixel_size_calibration
        if needs_px and index is not None and not self.micro.objective.pixel_size(index):
            raise Refused("The objective in the beam has no calibrated pixel size.",
                          code="PixelSizeNotCalibrated")
        if command != "AcquireImage":
            safety.require_homed(ctx)
            safety.require_limits(ctx, "XY")
        positions = self._positions(command, p)
        if len(positions) > ctx.policy.max_positions:
            raise self.invalid(command, "Positions", f"More than {ctx.policy.max_positions} "
                                                     "positions.")
        for pos in positions:
            safety.check_xy(ctx, pos["X"], pos["Y"])
        expected = len(positions) * len(p["Channels"]) * _planes(p)
        if expected > ctx.policy.max_images_per_run:
            raise self.invalid(command, "Channels", f"{expected} images; this microscope takes "
                                                    f"at most {ctx.policy.max_images_per_run}.")
        self._check_z(p, positions, self._focus_values(command, p))

    @validator("AcquireImage")
    def _v_acquire(self, p):
        self._check("AcquireImage", p)

    @validator("AcquireImageAt")
    def _v_acquire_at(self, p):
        self._check("AcquireImageAt", p)

    @validator("ImagePositions")
    def _v_positions(self, p):
        self._check("ImagePositions", p)

    @validator("ImagePlatePositions")
    def _v_plate_positions(self, p):
        self._check("ImagePlatePositions", p)

    @validator("ImageWells")
    def _v_wells(self, p):
        self._check("ImageWells", p)

    # -- running --------------------------------------------------------------------------------
    def _base(self, detector: str) -> dict:
        index = self.micro.objective.current()
        px = self.micro.camera.pixel_size(detector)
        settings = self.micro.camera.settings(detector)
        return {"BitDepth": self.micro.camera.bit_depth(detector),
                "Binning": settings["Binning"], "PixelSize": [px] if px else [],
                "Objective": [index + 1] if index is not None else []}

    async def _acquire(self, command: str, p, run_exec) -> dict:
        ctx = self.ctx
        crid = p.get("ClientRequestId") or ""
        earlier = ctx.runs.by_request(crid) if crid else None
        if earlier is not None:
            return {"Run": run_summary(ctx, earlier), "Images": []}
        positions = await self.io(self._positions, command, p)
        values = await self.io(self._focus_values, command, p)
        base = await self.io(self._base, p["Detector"])
        offset = self.micro.stage.offset()
        load = safety.labware_load_name(ctx)
        lab = ctx.handover.labware or {}
        run = await self.io(
            ctx.runs.create, Kind=KIND[command], ClientRequestId=crid,
            Label=p.get("RunLabel", ""), Retention=p.get("Retention", "keep"),
            PositionsTotal=len(positions),
            ImagesExpected=len(positions) * len(p["Channels"]) * _planes(p),
            Labware=[{"LoadName": load, "LabwareType": lab.get("LabwareType", ""),
                      "LabwareUniqueId": lab.get("LabwareUniqueId", "")}] if lab else [],
            Objective=base["Objective"], PixelSize=base["PixelSize"],
            StageOffset=offset, Request={k: v for k, v in p.items() if k != "Positions"},
            Detector=p["Detector"],
            ZStep=(p.get("ZStack") or [{}])[0].get("Step"))
        plan = Plan(positions=positions, detector=p["Detector"], channels=p["Channels"],
                    focus=p.get("Focus"), zstack=(p.get("ZStack") or [None])[0],
                    settle_ms=p.get("SettleTime", 0.0),
                    preview_edge=(p.get("PreviewEdge") or [None])[0],
                    deadline=time.monotonic() + p["MaximumDuration"]
                    if p.get("MaximumDuration") else None,
                    move_xy=command != "AcquireImage",
                    current_z=self.micro.stage.position()["Z"], **values)
        loop, collected = asyncio.get_running_loop(), []
        expected = max(1, run.meta["ImagesExpected"])

        def on_image(rec, jpeg, status):
            collected.append((rec, jpeg, status))
            loop.call_soon_threadsafe(run_exec.send, {"AcquiredImage": preview_out(rec, jpeg,
                                                                                    status)})
            loop.call_soon_threadsafe(run_exec.update, min(0.99, len(collected) / expected))

        run_exec.update(0.0)
        state, errors = await self.io(ctx.engine.execute, run, plan, base, on_image)
        await self.io(ctx.runs.finish, run, state, errors)
        if state != "completed":
            code = STATE_ERRORS.get(errors[-1]["Code"] if errors else "", "AcquisitionFailed")
            raise SilaIOError(f"Run {run.id} ended {state}: "
                              f"{errors[-1]['Message'] if errors else ''}", code=code)
        return {"Run": run_summary(ctx, run), "Images": budgeted(collected)}

    @command("AcquireImage", motion=True)
    async def acquire_image(self, p, run):
        return await self._acquire("AcquireImage", p, run)

    @command("AcquireImageAt", motion=True)
    async def acquire_image_at(self, p, run):
        return await self._acquire("AcquireImageAt", p, run)

    @command("ImagePositions", motion=True)
    async def image_positions(self, p, run):
        return {"Run": (await self._acquire("ImagePositions", p, run))["Run"]}

    @command("ImagePlatePositions", motion=True)
    async def image_plate_positions(self, p, run):
        return {"Run": (await self._acquire("ImagePlatePositions", p, run))["Run"]}

    @command("ImageWells", motion=True)
    async def image_wells(self, p, run):
        return {"Run": (await self._acquire("ImageWells", p, run))["Run"]}

    @command("StopRun")
    async def stop_run(self, p):
        engine = self.ctx.engine
        return {"WasRunning": bool(engine.stop()) if engine is not None else False}

    # -- CaptureImage ---------------------------------------------------------------------------
    @validator("CaptureImage")
    def _v_capture(self, p):
        detector = p["Detector"]
        self.micro.camera.require_ready(detector)
        check_channel(self, "CaptureImage", "Channel", detector, p["Channel"])
        info = self.micro.camera.info(detector)
        size = images.output_bytes((info["SensorHeight"], info["SensorWidth"]),
                                   p["MaximalEdgeLength"], p["OutputBitDepth"],
                                   3 if info["IsColor"] else 1)
        if size > self.policy.max_binary_bytes:
            raise Refused(f"The image would have {size} bytes, more than "
                          f"sila2.maxBinaryBytes; lower MaximalEdgeLength.",
                          code="ResultTooLarge")
        if p["Position"]:
            safety.require_homed(self.ctx)
            q = p["Position"][0]
            safety.check_xy(self.ctx, q["X"], q["Y"])
            if q["Z"]:
                safety.check_z(self.ctx, q["Z"][0])

    @command("CaptureImage", motion=True)
    async def capture(self, p):
        detector, ch = p["Detector"], p["Channel"]
        stage = self.micro.stage
        if p["Position"]:
            q = p["Position"][0]
            await self.io(stage.move_xy, q["X"], q["Y"])
            if q["Z"]:
                await self.io(stage.move_z, q["Z"][0])
        state = await self.io(self.micro.camera.snapshot, detector)
        try:
            await self.io(self.micro.camera.set_exposure, detector, ch["ExposureTime"])
            await self.io(self.micro.camera.set_gain, detector, ch["Gain"])
            native = await self.io(self.micro.light.set, ch["Illumination"], ch["Intensity"])
            try:
                frame = await self.io(self.micro.camera.snap, detector)
            finally:
                await self.io(self.micro.light.all_off)
        finally:
            await self.io(self.micro.camera.restore, detector, state)
        pos = await self.io(stage.position)
        px = self.micro.camera.pixel_size(detector)
        data, w, h, n = await self.io(
            images.output_image, frame, p["MaximalEdgeLength"], p["OutputBitDepth"],
            self.micro.camera.bit_depth(detector), px, origin_um=(pos["X"], pos["Y"], pos["Z"]),
            channel_names=[ch["Illumination"]], name="capture",
            annotations={"frame": "device", "sila": "CaptureImage"})
        return {"Image": data, "Channel": channel_record(self.micro, ch, native),
                "Position": safety.round_position(pos), "Width": w, "Height": h,
                "PixelSize": [px * n] if px else [], "AcquiredAt": from_epoch(time.time())}


def _imaging_position(q) -> dict:
    return {"Label": q["Label"], "X": q["X"], "Y": q["Y"], "Z": q["Z"][0] if q["Z"] else None}


def _planes(p) -> int:
    zs = p.get("ZStack") or []
    if not zs:
        return 1
    z = zs[0]
    return int(round((z["AwayFromSample"] + z["TowardSample"]) / max(0.1, z["Step"]))) + 1
