"""Motion of a telescope mount: jog, short moves, stop and focus (docs/TELESCOPE.md).

Loaded when the setup has a ``telescope`` block. The mount is the DWARFLAB DWARF 3 smart
telescope over its WebSocket, or a simulated one (``"driver": "mock"``);
imswitch/imcontrol/model/telescope.py. The telescope's pictures come from its RTSP streams
through RTSPCamManager detectors.

Angles are in degrees in the picture of the tele camera: 0 is right, 90 is up,
counter-clockwise. Speeds are fractions (0..1] of the mount's fastest. The mount does not
say where it points, so there are no positions and no limits here.

A refusal is an HTTP error with ``{reason, message}``: 503 ``unreachable`` (no connection)
or ``timeout`` (no reply), 409 ``refused`` (the telescope answered with an error number,
``code``), 422 for a value out of range.
"""
from typing import Any, Dict, Optional

from fastapi import HTTPException

from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.controller.basecontrollers import ImConWidgetController
from imswitch.imcontrol.model import telescope


class TelescopeController(ImConWidgetController):
    """Jog, stop and focus of the telescope in the setup's ``telescope`` block."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._mount = None
        self._configError = None
        try:
            self._mount = telescope.makeMount(getattr(self._setupInfo, "telescope", None),
                                              log=self._logger)
        except (TypeError, ValueError) as e:
            self._configError = str(e)
            self._logger.error(f"telescope block of the setup ignored: {e}")

    def closeEvent(self):
        if self._mount is not None:
            self._mount.close()

    def _do(self, method: str, *args) -> Dict[str, Any]:
        if self._mount is None:
            raise HTTPException(status_code=503, detail={
                "reason": "unreachable", "message": f"No telescope: {self._configError}"})
        try:
            getattr(self._mount, method)(*args)
        except telescope.TelescopeError as e:
            raise HTTPException(status_code=409 if e.reason == "refused" else 503, detail={
                "reason": e.reason, "message": str(e), "code": e.code}) from e
        except ValueError as e:
            raise HTTPException(status_code=422, detail={
                "reason": "bad_request", "message": str(e)}) from e
        return self._mount.status()

    @APIExport()
    def getTelescopeStatus(self) -> Dict[str, Any]:
        """The mount's state; sends nothing to it. ``connected``, ``error`` (why not),
        ``moving`` / ``focusing`` (a jog / focus run that ImSwitch started and has not
        stopped yet), ``holdS``, ``position`` ({az, alt} in degrees for the simulated mount,
        null for a DWARF), ``location`` ({lon, lat} of the setup, or null), ``sky`` (the
        GoTo: ``{phase: autofocus | calibration | goto | tracking, state: idle | running |
        stopping | stopped | plate solving, target}``, null without one). For a DWARF also
        ``control`` (true: this client controls it; false: another one does, e.g. the
        DWARFLAB app, and commands are refused; null: it has not said yet), ``attitude``
        ({pitch, yaw, roll} in degrees as it reports them, or null) and ``focus`` (its
        focus position in its own steps, or null)."""
        if self._mount is None:
            return {"driver": "none", "connected": False, "error": self._configError,
                    "moving": False, "focusing": False, "position": None}
        return self._mount.status()

    @APIExport()
    def jogTelescope(self, angle: float, speed: float = 0.5) -> Dict[str, Any]:
        """Moves the mount at a constant speed. It stops by itself ``holdS`` (1 s, setup
        ``telescope.holdS``) after the last call: call again at least that often to keep it
        moving, and ``stopTelescope`` to end it. Returns once the telescope confirmed.

        angle: degrees in the tele camera's picture, 0 = right, 90 = up, counter-clockwise.
        speed: above 0, at most 1; fraction of the mount's fastest.
        """
        return self._do("jog", angle, speed)

    @APIExport()
    def nudgeTelescope(self, angle: float, speed: float = 0.5) -> Dict[str, Any]:
        """One short move of the mount, as a tap on the telescope app's arrow keys; how far
        is the telescope's choice. Same angle and speed as ``jogTelescope``."""
        return self._do("nudge", angle, speed)

    @APIExport()
    def focusTelescope(self, direction: int, continuous: bool = False) -> Dict[str, Any]:
        """Moves the tele camera's focus: one step, or with ``continuous`` a run that ends by
        itself ``holdS`` after the last call and with ``stopTelescope``.

        direction: 0 or 1, the telescope's two focus directions.
        """
        return self._do("focus", direction, continuous)

    @APIExport()
    def gotoTelescope(self, ra: float, dec: float, name: str = "", lon: Optional[float] = None,
                      lat: Optional[float] = None, nearSun: bool = False) -> Dict[str, Any]:
        """Turns the telescope to a place in the sky and lets it follow that place (the
        DWARF's "one-click GoTo": it focuses and calibrates itself first if it has to, which
        takes minutes and moves the mount all around). Returns once the telescope has taken
        the order; ``getTelescopeStatus`` → ``sky`` says how far it is. It does not end by
        itself: ``stopTelescopeGoto`` ends it.

        ra: right ascension in hours [0, 24); dec: declination in degrees [-90, 90]; both as
        star catalogues give them (J2000). name: shown by the telescope.
        lon, lat: where the telescope stands, degrees, east and north positive; without
        them the setup's ``telescope.longitude`` / ``latitude``.
        nearSun: a place within 20 degrees of the Sun is refused (422) unless this says that
        the solar filters are on.
        """
        return self._do("goto", ra, dec, name, lon, lat, nearSun)

    @APIExport()
    def stopTelescopeGoto(self) -> Dict[str, Any]:
        """Ends a GoTo and the following of its target."""
        return self._do("stopGoto")

    @APIExport()
    def stopTelescope(self) -> Dict[str, Any]:
        """Stops a jog, a focus run and a GoTo that is still on its way (the following of a
        target that was reached goes on: ``stopTelescopeGoto``). Always allowed. 503 when
        the stop did not reach the telescope; that of a jog or focus run is then sent as
        soon as the connection is back."""
        return self._do("stop")
