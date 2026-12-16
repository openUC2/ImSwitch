"""IlluminationController: percent of the native range, caps, automatic switch-off.

The switch-off timer runs in a thread of its own, so the light goes off at OffAt also when
the client is gone or the SiLA server stops. Switching off reports failures (review M8: the
old SwitchOffIllumination reported success when a source stayed on).
"""
import threading
import time

from ...io.errors import IlluminationFault
from ..binding import FeatureImpl, command, from_epoch, prop, validator
from .channels import not_while_acquiring


class IlluminationControllerImpl(FeatureImpl):
    IDENTIFIER = "IlluminationController"
    LOCKED = ("SetIllumination",)

    def __init__(self, ctx):
        super().__init__(ctx)
        self._timers = {}
        self._mutex = threading.Lock()

    @validator("SetIllumination")
    def _check(self, p):
        cap = self.policy.intensity_cap(p["Source"])
        if p["Intensity"] > cap:
            raise self.invalid("SetIllumination", "Intensity",
                               f"{p['Source']}: {p['Intensity']} % is above its cap of {cap} %.")
        not_while_acquiring(self.ctx)

    def _arm(self, source: str, seconds: float) -> float:
        off_at = time.time() + seconds
        with self._mutex:
            old = self._timers.pop(source, None)
            if old is not None:
                old.cancel()
            timer = threading.Timer(seconds, self._expire, args=(source, off_at))
            timer.daemon = True
            self._timers[source] = timer
            timer.start()
        self.micro.light.off_at[source] = off_at
        return off_at

    def _expire(self, source: str, off_at: float) -> None:
        if self.micro.light.off_at.get(source) != off_at:
            return
        try:
            self.micro.light.off(source)
        except Exception as e:
            self.ctx.logger.warning(f"SiLA: automatic switch-off of {source} failed: {e}")

    def _disarm(self, source: str) -> None:
        with self._mutex:
            timer = self._timers.pop(source, None)
        if timer is not None:
            timer.cancel()

    @command("SetIllumination")
    async def set_illumination(self, p):
        source = p["Source"]
        await self.io(self.micro.light.set, source, p["Intensity"])
        return {"OffAt": from_epoch(self._arm(source, p["MaximumOnTime"]))}

    @command("SwitchOff")
    async def switch_off(self, p):
        self._disarm(p["Source"])
        await self.io(self.micro.light.off, p["Source"])
        state = {s["Source"]: s["On"] for s in await self.io(self.micro.light.state)}
        if state.get(p["Source"]):
            raise IlluminationFault(f"{p['Source']} reports on after the switch-off.")
        return {}

    @command("SwitchOffAll")
    async def switch_off_all(self, p):
        for source in list(self._timers):
            self._disarm(source)
        return {"Report": await self.io(self.micro.light.all_off)}

    @prop("IlluminationSources")
    def sources(self):
        return [self.micro.light.info(n) for n in self.micro.light.names()]

    @prop("IlluminationState", period=0.5)
    def state(self):
        return [{**s, "Source": s["Source"][:128],
                 "OffAt": [from_epoch(t) for t in s["OffAt"]]}
                for s in self.micro.light.state()]

    def shutdown(self) -> None:
        for source in list(self._timers):
            self._disarm(source)
