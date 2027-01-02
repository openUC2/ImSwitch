"""One way of the stage without a stop: the camera takes its pictures meanwhile, and a flash of some
µs makes each of them sharp. What the performance mode scans with when it is strobed.

The sweep, the flash and its settings are the strobed prescan's (StageMapController): the stage
controller triggers the camera at a fixed pace, flashes the light late in the exposure and notes where
the stage was. Here a sweep is timed so that its flashes fall onto the fields of a scan.
"""
import math
from typing import List, Optional, Tuple

import numpy as np

from imswitch.imcontrol.controller.controllers import StageMapController as stage_map
from imswitch.imcontrol.model.aufgaben import storage

MAX_BLUR_PX = 1.0       # as far as a picture may move during its flash
MOST_FIELDS = 40        # in one sweep: 0.75 GB of colour pictures with 6 MP
WIDEST_GAP = 3          # fields that nobody wants: more of them are not worth a picture
RAMP_RESERVE = 1.5      # so much longer than calculated may the stage take to be at its speed
WAVELENGTH_UM = 0.55


def depth_of_field() -> float:
    """µm of height within which the fields of one sweep must lie: twice the objective's depth of
    field, so that none is further from its focus than that; 2 µm when its NA is not known."""
    lens = (storage.current_objective() if storage.current_objective else None) or {}
    na = float(lens.get("na") or 0)
    return 2 * WAVELENGTH_UM / na ** 2 if na > 0 else 2.0


def split_line(columns: List[int], heights: List[float], most: int = MOST_FIELDS) -> List[List[int]]:
    """The fields of a line (ascending) in parts of one sweep each: not too many, without a wide gap
    and, as the height does not change during a sweep, all of them in focus at the same one."""
    parts, low, high, depth = [], 0.0, 0.0, depth_of_field()
    for column, z in zip(columns, heights):
        if parts and len(parts[-1]) < most and column - parts[-1][-1] <= WIDEST_GAP \
                and max(high, z) - min(low, z) <= depth:
            parts[-1].append(column)
            low, high = min(low, z), max(high, z)
        else:
            parts.append([column])
            low = high = z
    return parts


class StrobedSweep:
    def __init__(self, controller, logger):
        self._c, self._logger, self._strobe = controller, logger, None
        self._late = 0.0        # s: so much later than calculated the stage is at the fields, as measured

    @property
    def _map(self):
        return self._c._master.getController("StageMap")

    def why_not(self, lights: List[str]) -> Optional[str]:
        """Why a scan with these lights cannot be strobed; None: it can."""
        if self._map is None:
            return "this setup has no stage map, whose flash a strobed scan uses"
        if len(lights) != 1:
            return f"a strobed scan flashes one light, this one has {len(lights) or 'none'}"
        return self._map._strobeSetup(lights[0])[1] or None

    def begin(self, light: str, stopped) -> dict:
        """The camera waits for triggers from now on. stopped(): the scan was stopped."""
        laser, why = self._map._strobeSetup(light)
        if laser is None:
            raise RuntimeError(f"The scan cannot be strobed: {why}.")
        self._strobe = self._map._beginStrobe(laser, self._c.mDetector._shape[-2:])
        self._strobe["stopped"] = stopped
        return {key: self._strobe[key] for key in ("widthUs", "delayUs", "windowUs")}

    def end(self) -> None:
        """Light and camera as before."""
        strobe, self._strobe = self._strobe, None
        self._map._exitStrobeMode(strobe)

    def timing(self, step_um: float) -> Tuple[float, float]:
        """(µm/s, s from picture to picture) for fields step_um apart. The stage, the camera and the
        length of the flash each have a limit."""
        c, strobe = self._c, self._strobe
        motor_step = abs(getattr(c.mStage, "stepSizes", {}).get("X", 1)) or 1      # the speeds count these
        shortest = self._map._strobeMinPeriodUs(strobe["windowUs"], strobe) * 1e-6
        speed = min(c.SPEED_X * motor_step, step_um / shortest,
                    MAX_BLUR_PX * float(c.detectorPixelSize[-1]) / (max(strobe["widthUs"], 1) * 1e-6))
        return speed, step_um / speed

    def sweep(self, first: float, last: float, step_um: float, start=lambda x: None) -> List[Tuple[float, np.ndarray]]:
        """The pictures from the field at ``first`` to the one at ``last`` (µm, their centres), step_um
        apart: [(where it was taken, picture)], also some from the ways before and after them.
        ``start(x)`` brings the stage to where the sweep begins. Nothing when it is not clear which
        picture was taken where, or after a stop."""
        c, strobe = self._c, self._strobe
        speed, period = self.timing(step_um)
        motor_step = abs(getattr(c.mStage, "stepSizes", {}).get("X", 1)) or 1
        way, delay = math.copysign(1, last - first), strobe["delayUs"] * 1e-6
        ramp = speed / (c.ACCELERATION * motor_step)        # s until it travels at its speed
        to_first = max(0, math.ceil((RAMP_RESERVE * ramp - delay) / period)) * period + delay
        begin = first - way * speed * (to_first - ramp / 2 - self._late)
        end = last + way * speed * (RAMP_RESERVE * ramp + period / 4)
        start(begin)

        pictures, numbers, triggers, arrivals = [], [], [], []

        def take(frames, ids, trigger_indices, times=None):
            pictures.extend(frames)
            numbers.extend(ids)
            triggers.extend(trigger_indices)
            arrivals.extend(times if times is not None else [float("nan")] * len(frames))

        result = self._map._runStrobeSweep(end, speed / motor_step, period * 1e6, strobe, strobe["delayUs"], 0, take,
                                           timeoutS=3 * abs(end - begin) / speed + 10)
        if result is None:
            if strobe["stopped"]():
                return []
            raise RuntimeError(f"The stage did not travel through the line: {strobe.get('failure')}.")
        places_n, places, done = result
        if not pictures:
            raise RuntimeError(stage_map.NO_TRIGGER)
        keys, _ = stage_map.strobeFrameKeys(triggers, numbers, arrivals, period * 1e6)
        pulses = int(done.get("camera") or len(pictures))
        if int(keys.max() - keys.min()) + 1 != pulses:      # the first or the last one is missing
            self._logger.warning(f"Strobed scan: {len(pictures)} pictures for {pulses} triggers; the line is scanned again")
            strobe["periodScale"] = strobe.get("periodScale", 1.0) * (2 if len(pictures) <= 0.75 * pulses else 1.1)
            return []
        pairs = stage_map.pairStrobeFrames(keys, places_n, places, period * 1e6, strobe["delayUs"], (begin, end, speed))
        # the stage starts a little after the first trigger, and not quite as calculated: next time it is exact
        fields, skipped = round(abs(last - first) / step_um), round((to_first - delay) / period)
        off = [way * (first + way * step_um * (n - 1 - skipped) - x) for _, n, x in pairs if 0 <= n - 1 - skipped <= fields]
        if off:
            self._late += float(np.median(off)) / speed
        return [(x, pictures[i]) for i, _, x in pairs]
