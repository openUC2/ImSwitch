"""
ESP32-based galvo scanner manager.

This module implements the galvo scanner manager for ESP32/UC2 hardware
using the UC2-REST galvo.py interface.
"""

from typing import Dict, List, Any, Optional
from imswitch.imcommon.model import initLogger
from .GalvoScannerManager import GalvoScannerManager


class ESP32GalvoScannerManager(GalvoScannerManager):
    """
    Galvo scanner manager for ESP32/UC2 hardware.
    
    This manager interfaces with the UC2-REST galvo module to control
    galvo mirror scanners connected to an ESP32 microcontroller.
    
    The galvo scanner uses DAC outputs to drive X and Y galvo mirrors
    for high-speed laser scanning applications.
    
    Configuration in setup JSON:
    {
        "galvoScanners": {
            "ESP32Galvo": {
                "managerName": "ESP32GalvoScannerManager",
                "managerProperties": {
                    "rs232device": "ESP32",
                    "nx": 256,
                    "ny": 256,
                    "x_min": 500,
                    "x_max": 3500,
                    "y_min": 500,
                    "y_max": 3500,
                    "sample_period_us": 25,
                    "frame_count": 0,
                    "bidirectional": false
                }
            }
        }
    }
    """

    def __init__(self, galvoScannerInfo, name: str, **lowLevelManagers):
        """
        Initialize the ESP32 galvo scanner manager.
        
        Args:
            galvoScannerInfo: Configuration from setup file
            name: Unique device name
            **lowLevelManagers: Low-level managers including rs232sManager
        """
        super().__init__(galvoScannerInfo, name)
        
        self.__logger = initLogger(self, instanceName=name)
        
        # Get the RS232/serial manager for ESP32 communication
        try:
            rs232device = galvoScannerInfo.managerProperties.get('rs232device', 'ESP32')
            self._rs232manager = lowLevelManagers['rs232sManager'][rs232device]
            self._galvo = self._rs232manager._esp32.galvo
            self.__logger.info(f"ESP32 Galvo Scanner '{name}' initialized successfully")
        except KeyError as e:
            self.__logger.error(f"Could not find RS232 device: {e}")
            self._galvo = None
        except Exception as e:
            self.__logger.error(f"Failed to initialize ESP32 Galvo Scanner: {e}")
            self._galvo = None

    def start_scan(self, nx: int = None, ny: int = None,
                   x_min: int = None, x_max: int = None,
                   y_min: int = None, y_max: int = None,
                   sample_period_us: int = None, frame_count: int = None,
                   bidirectional: bool = None,
                   pre_samples: int = None, fly_samples: int = None,
                   trig_delay_us: int = None, trig_width_us: int = None,
                   line_settle_samples: int = None, enable_trigger: int = None,
                   apply_x_lut: int = None,
                   overscan_samples: int = None, laser_blanking: int = None,
                   hw_pixel_clock: int = None,
                   timeout: int = 1) -> Dict[str, Any]:
        """
        Start galvo scanning with the specified parameters.
        
        Updates the internal configuration with any provided parameters,
        then starts the scan on the ESP32 hardware.
        
        Args:
            nx: Number of X samples per line
            ny: Number of Y lines
            x_min: Min X position 0-4095
            x_max: Max X position 0-4095
            y_min: Min Y position 0-4095
            y_max: Max Y position 0-4095
            sample_period_us: Microseconds per sample, 0=max speed
            frame_count: Number of frames, 0=infinite
            bidirectional: Enable bidirectional scanning
            pre_samples: Pre-scan samples
            fly_samples: Fly-back samples
            trig_delay_us: Trigger delay in microseconds
            trig_width_us: Trigger width in microseconds
            line_settle_samples: Line settling samples
            enable_trigger: Enable trigger output 0/1
            apply_x_lut: Apply X lookup table 0/1
            overscan_samples: Constant-velocity ramp extension on both sides
                of the imaging window (galvo lag compensation)
            laser_blanking: Gate the laser pin HIGH only during imaging 0/1
            hw_pixel_clock: Hardware RMT pixel clock (ESP32-S3) 0/1
            timeout: Request timeout in seconds
            
        Returns:
            dict: Response from ESP32 hardware
        """
        if self._galvo is None:
            self.__logger.error("Galvo not initialized")
            return {"error": "Galvo not initialized"}
        
        # Update config with provided values
        self.update_config(
            nx=nx, ny=ny,
            x_min=x_min, x_max=x_max,
            y_min=y_min, y_max=y_max,
            sample_period_us=sample_period_us,
            frame_count=frame_count,
            bidirectional=bidirectional,
            pre_samples=pre_samples,
            fly_samples=fly_samples,
            trig_delay_us=trig_delay_us,
            trig_width_us=trig_width_us,
            line_settle_samples=line_settle_samples,
            enable_trigger=enable_trigger,
            apply_x_lut=apply_x_lut,
            overscan_samples=overscan_samples,
            laser_blanking=laser_blanking,
            hw_pixel_clock=hw_pixel_clock
        )
        
        # The window is in nominal counts; the board gets it through the axis scale
        bx_min, by_min = self.to_board(self._config.x_min, self._config.y_min)
        bx_max, by_max = self.to_board(self._config.x_max, self._config.y_max)
        try:
            result = self._galvo.set_galvo_scan(
                nx=self._config.nx,
                ny=self._config.ny,
                x_min=bx_min,
                x_max=bx_max,
                y_min=by_min,
                y_max=by_max,
                sample_period_us=self._config.sample_period_us,
                frame_count=self._config.frame_count,
                bidirectional=self._config.bidirectional,
                pre_samples=self._config.pre_samples,
                fly_samples=self._config.fly_samples,
                trig_delay_us=self._config.trig_delay_us,
                trig_width_us=self._config.trig_width_us,
                line_settle_samples=self._config.line_settle_samples,
                enable_trigger=self._config.enable_trigger,
                apply_x_lut=self._config.apply_x_lut,
                overscan_samples=self._config.overscan_samples,
                laser_blanking=self._config.laser_blanking,
                hw_pixel_clock=self._config.hw_pixel_clock,
                timeout=timeout
            )
            self._is_scanning = True
            self._circle = None
            self.__logger.info(f"Started galvo scan: {self._config.nx}x{self._config.ny}")
            return result or {"status": "started", "config": self.get_config_dict()}
        except Exception as e:
            self.__logger.error(f"Failed to start galvo scan: {e}")
            return {"error": str(e)}

    @staticmethod
    def _nack(result: Any) -> Optional[str]:
        """
        Why a UC2-REST reply is not an acknowledgement, or None when it is one.

        post_json returns a dict, a list of dicts, a failure string ("No response
        received", "communication interrupted ...", "Failed to Send") or a bare qid
        when no reply was awaited. A CAN master answers {"return": 1|0, "qid"}, a
        standalone board {"success": true|false}; either may carry an "error".
        """
        if isinstance(result, str):
            return result
        for reply in (result if isinstance(result, list) else [result]):
            if not isinstance(reply, dict):
                continue
            if reply.get('error'):
                return str(reply['error'])
            if reply.get('return') == 0 or reply.get('success') is False:
                return f"firmware rejected the command: {reply}"
        return None

    def stop_scan(self, timeout: int = 1) -> Dict[str, Any]:
        """
        Stop the galvo scanner, then park the beam if park_on_stop is set.

        Returns:
            dict: {"status": "stopped", ...} or {"error": ...}. Not "stopped" unless
            the board acknowledged the stop; a failed park is reported as an error
            even though the scan did stop.
        """
        if self._galvo is None:
            self.__logger.error("Galvo not initialized")
            return {"error": "Galvo not initialized"}

        try:
            result = self._galvo.stop_galvo_scan(timeout=timeout)
        except Exception as e:
            self.__logger.error(f"Failed to stop galvo scan: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(f"Stop galvo scan not acknowledged: {err}")
            return {"error": f"Stop not acknowledged: {err}"}

        self._is_scanning = False
        self.__logger.info("Stopped galvo scan")
        out = {"status": "stopped", "hardware_response": result}
        # Don't leave the beam wherever the scan happened to stop.
        if self._park_on_stop:
            parked = self.park(timeout=timeout)
            if "error" in parked:
                return {"error": f"Scan stopped, but parking failed: {parked['error']}"}
            out["park"] = parked
        return out

    def park(self, timeout: int = 1) -> Dict[str, Any]:
        """
        Move the beam to the configured park position (DAC counts).

        The firmware's goto stops any running scan first. Returns
        {"status": "parked", ...} only once the board acknowledged it.
        """
        if self._galvo is None:
            return {"error": "Galvo not initialized"}
        try:
            result = self._galvo.set_position(*self.to_board(self._park_x, self._park_y),
                                              timeout=timeout)
        except Exception as e:
            self.__logger.error(f"Failed to park galvo: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(
                f"Park at ({self._park_x}, {self._park_y}) not acknowledged: {err}")
            return {"error": f"Park not acknowledged: {err}"}
        self._is_scanning = False
        self._arb_scan_running = False
        self.__logger.info(f"Parked galvo at ({self._park_x}, {self._park_y})")
        return {"status": "parked", "x": self._park_x, "y": self._park_y,
                "hardware_response": result}

    def goto(self, x: float, y: float, timeout: int = 1) -> Dict[str, Any]:
        """
        Hold the beam at (x, y) nominal DAC counts (axis scale applied), e.g. a static spot
        in the back focal plane for TIRF alignment. The firmware's goto stops any running
        scan first. Returns {"status": "moved", ...} only once the board acknowledged it.
        """
        if self._galvo is None:
            return {"error": "Galvo not initialized"}
        if not (0 <= x <= 4095 and 0 <= y <= 4095):
            return {"error": f"({x}, {y}) is outside 0..4095"}
        try:
            result = self._galvo.set_position(*self.to_board(x, y), timeout=timeout)
        except Exception as e:
            self.__logger.error(f"Failed to move galvo: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(f"Move to ({x}, {y}) not acknowledged: {err}")
            return {"error": f"Move not acknowledged: {err}"}
        self._is_scanning = False
        self._arb_scan_running = False
        self._circle = None
        return {"status": "moved", "x": x, "y": y, "hardware_response": result}

    def get_status(self, timeout: int = 1) -> Dict[str, Any]:
        """
        Get the current galvo scanner status.
        
        Args:
            timeout: Request timeout in seconds
            
        Returns:
            dict: Status including running, current_frame, current_line, config
        """
        if self._galvo is None:
            return {
                "error": "Galvo not initialized",
                "running": False,
                "config": self.get_config_dict()
            }
        
        try:
            result = self._galvo.get_galvo_status(timeout=timeout)

            # post_json may return a single dict, a list of response dicts, or an
            # error string (on timeout / qid mismatch). Normalize to a dict so a
            # non-dict never crashes with "'str' object has no attribute 'get'".
            resp = self._extract_status_dict(result)

            # Update internal state from hardware response
            if resp:
                self._is_scanning = bool(resp.get('running', self._is_scanning))
                self._current_frame = resp.get('current_frame', self._current_frame)
                self._current_line = resp.get('current_line', self._current_line)

            return {
                "running": self._is_scanning,
                "current_frame": self._current_frame,
                "current_line": self._current_line,
                "config": self.get_config_dict(),
                "hardware_response": result
            }
        except Exception as e:
            self.__logger.error(f"Failed to get galvo status: {e}")
            return {
                "error": str(e),
                "running": self._is_scanning,
                "config": self.get_config_dict()
            }

    @staticmethod
    def _extract_status_dict(result: Any) -> Optional[Dict[str, Any]]:
        """
        Normalize a UC2-REST post_json return value into a status dict.

        post_json returns different shapes depending on the transport/timing:
        - dict: use directly
        - list of dicts: pick the entry carrying the galvo status/qid
        - str (e.g. "communication interrupted by timeout ..."): no status
        """
        if isinstance(result, dict):
            return result
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict) and (
                    'running' in item or 'scanActive' in item
                ):
                    return item
            # Fall back to the first dict in the list (may just carry qid)
            for item in result:
                if isinstance(item, dict):
                    return item
        return None

    def set_dac(self, channel: int = 1, frequency: int = 1, offset: int = 0,
                amplitude: float = 1.0, clk_div: int = 0, phase: int = 0,
                invert: int = 1, timeout: int = 1) -> Dict[str, Any]:
        """
        Configure the DAC for analog waveform generation.
        
        This is used for continuous waveform generation mode rather than
        point-by-point scanning.
        
        Args:
            channel: DAC channel (1 or 2)
            frequency: Waveform frequency in Hz
            offset: DC offset
            amplitude: Waveform amplitude
            clk_div: Clock divider
            phase: Phase offset
            invert: Invert output (0 or 1)
            timeout: Request timeout in seconds
            
        Returns:
            dict: Response from hardware
        """
        if self._galvo is None:
            return {"error": "Galvo not initialized"}
        
        try:
            self._galvo.set_dac(
                channel=channel,
                frequency=frequency,
                offset=offset,
                amplitude=amplitude,
                clk_div=clk_div,
                phase=phase,
                invert=invert,
                timeout=timeout
            )
            return {"status": "dac_configured", "channel": channel}
        except Exception as e:
            self.__logger.error(f"Failed to set DAC: {e}")
            return {"error": str(e)}

    # ========================
    # Circle (ring) scan
    # ========================

    def start_circle(self, r: float = None, rx: float = None, ry: float = None,
                     cx: float = None, cy: float = None, points: int = 100,
                     period_us: int = None, freq_hz: float = None, turns: int = 0,
                     trigger_every: int = 0, phase_deg: float = 0.0,
                     r2: float = None, rx2: float = None, ry2: float = None,
                     line_trigger: bool = False, laser_gate: bool = False,
                     trig_width_us: int = 10, timeout: int = 1) -> Dict[str, Any]:
        """
        Turn the beam on a circle around (cx, cy) without pauses (ring TIRF).

        Centre and radii are nominal DAC counts (0-4095); like every other output they
        go through the axis scale (centre about 2048, radius x scale_x / scale_y).
        rx/ry give an ellipse, r2 (rx2/ry2) the radius on every other frame
        (trigger_every turns per frame). Returns {"status": "started", ...} only once
        the board acknowledged, else {"error": ...}.
        """
        if self._galvo is None:
            return {"error": "Galvo not initialized"}
        if not hasattr(self._galvo, "set_circle"):
            return {"error": "UC2-REST has no Galvo.set_circle: update UC2-REST"}
        cx = 2048 if cx is None else cx
        cy = 2048 if cy is None else cy
        rx = r if rx is None else rx
        ry = r if ry is None else ry
        rx2 = r2 if rx2 is None else rx2
        ry2 = r2 if ry2 is None else ry2
        if not rx and not ry:
            return {"error": "give r (or rx and ry) > 0"}
        nominal = dict(cx=cx, cy=cy, rx=rx or 0, ry=ry or 0, rx2=rx2 or 0, ry2=ry2 or 0,
                       points=points, period_us=period_us, freq_hz=freq_hz, turns=turns,
                       trigger_every=trigger_every, phase_deg=phase_deg,
                       line_trigger=line_trigger, laser_gate=laser_gate,
                       trig_width_us=trig_width_us)

        # Sent in 16-bit units so fractions of a count survive: one 12-bit count is about
        # 0.005 NA at 100x, coarse for the TIRF band (NA 1.33..1.49). A 16-bit DAC board uses
        # them; a 12-bit board rounds. Same axis scale as to_board(), without its rounding.
        def fine(v, s):
            return max(0.0, min(4095.0, 2048 + s * (v - 2048))) * 16
        sx, sy = self._scale_x, self._scale_y
        try:
            result = self._galvo.set_circle(
                cx=fine(cx, sx), cy=fine(cy, sy),
                rx=(rx or 0) * sx * 16, ry=(ry or 0) * sy * 16,
                rx2=(rx2 or 0) * sx * 16, ry2=(ry2 or 0) * sy * 16,
                points=points, period_us=period_us, freq_hz=freq_hz, turns=turns,
                trigger_every=trigger_every, phase_deg=phase_deg,
                line_trigger=line_trigger, laser_gate=laser_gate,
                trig_width_us=trig_width_us, bits=16, timeout=timeout)
        except ValueError as e:                 # rejected by UC2-REST before sending
            return {"error": str(e)}
        except Exception as e:
            self.__logger.error(f"Failed to start galvo circle: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(f"Circle not acknowledged: {err}")
            return {"error": f"Circle not acknowledged: {err}"}

        self._circle = nominal
        self._is_scanning = True
        self._arb_scan_running = False
        self.__logger.info(f"Started galvo circle r=({rx}, {ry}) around ({cx}, {cy})")
        return {"status": "started", "circle": nominal, "hardware_response": result}

    def stop_circle(self, timeout: int = 1) -> Dict[str, Any]:
        """Stop the circle (the firmware stop ends every scan mode), park if park_on_stop."""
        out = self.stop_scan(timeout=timeout)
        if "error" not in out:
            self._circle = None
        return out

    # ========================
    # Arbitrary Points Methods
    # ========================

    def set_arbitrary_points(self, points: List[Dict], laser_trigger: str = "AUTO",
                              timeout: int = 1) -> Dict[str, Any]:
        """
        Send arbitrary points to the ESP32 and start looping through them.

        Args:
            points: List of point dicts with 'x', 'y', 'dwell_us' (DAC coordinates
                    0-4095, dwell in us). At most MAX_ARBITRARY_POINTS; the board
                    has no per-point laser intensity, so 'laser_intensity' is ignored.
            laser_trigger: AUTO, HIGH, LOW or CONTINUOUS
            timeout: Request timeout

        Returns:
            dict: {"status": "started", ...} once the board acknowledged, else {"error": ...}
        """
        if self._galvo is None:
            return {"error": "Galvo not initialized"}

        if len(points) > self.MAX_ARBITRARY_POINTS:
            return {"error": f"Maximum {self.MAX_ARBITRARY_POINTS} points supported, "
                             f"got {len(points)}"}
        if len(points) == 0:
            return {"error": "At least 1 point required"}

        board_points = []
        for p in points:
            bx, by = self.to_board(p['x'], p['y'])
            board_points.append({**p, 'x': bx, 'y': by})
        try:
            result = self._galvo.set_arbitrary_points(
                points=board_points, laser_trigger=laser_trigger, timeout=timeout
            )
        except Exception as e:
            self.__logger.error(f"Failed to set arbitrary points: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(f"Arbitrary points not acknowledged: {err}")
            return {"error": f"Points not acknowledged: {err}"}

        self._arbitrary_points = points
        self._arb_laser_trigger = laser_trigger
        self._circle = None
        self._arb_scan_running = True
        self._arb_scan_paused = False
        self.__logger.info(f"Started arbitrary point scan with {len(points)} points")
        return {"status": "started", "num_points": len(points), "hardware_response": result}

    def _halt_arbitrary_scan(self, timeout: int) -> Dict[str, Any]:
        """Stop the scanner task. The firmware's stop works in arbitrary mode too."""
        if self._galvo is None:
            return {"error": "Galvo not initialized"}
        try:
            result = self._galvo.stop_galvo_scan(timeout=timeout)
        except Exception as e:
            self.__logger.error(f"Failed to stop arbitrary scan: {e}")
            return {"error": str(e)}
        err = self._nack(result)
        if err:
            self.__logger.error(f"Stop arbitrary scan not acknowledged: {err}")
            return {"error": f"Stop not acknowledged: {err}"}
        self._arb_scan_running = False
        self._arb_scan_paused = False
        return {"status": "stopped", "hardware_response": result}

    def stop_arbitrary_scan(self, timeout: int = 1) -> Dict[str, Any]:
        """Stop arbitrary point scanning, then park the beam if park_on_stop is set."""
        out = self._halt_arbitrary_scan(timeout)
        if "error" in out:
            return out
        self.__logger.info("Stopped arbitrary point scan")
        if self._park_on_stop:
            parked = self.park(timeout=timeout)
            if "error" in parked:
                return {"error": f"Scan stopped, but parking failed: {parked['error']}"}
            out["park"] = parked
        return out

    def pause_arbitrary_scan(self, timeout: int = 1) -> Dict[str, Any]:
        """
        Pause arbitrary point scanning. The firmware has no pause command, so this
        stops the scanner (beam stays where it is, no park) and keeps the point list
        for resume_arbitrary_scan.
        """
        out = self._halt_arbitrary_scan(timeout)
        if "error" in out:
            return out
        self._arb_scan_paused = True
        self.__logger.info("Paused arbitrary point scan")
        return {"status": "paused", "hardware_response": out["hardware_response"]}

    def resume_arbitrary_scan(self, timeout: int = 1) -> Dict[str, Any]:
        """Resume after a pause by sending the stored points again (restarts at point 0)."""
        if not self._arb_scan_paused or not self._arbitrary_points:
            return {"error": "No paused arbitrary scan to resume"}
        out = self.set_arbitrary_points(self._arbitrary_points, self._arb_laser_trigger,
                                        timeout=timeout)
        if "error" in out:
            return out
        return {"status": "resumed", "hardware_response": out["hardware_response"]}


# Copyright (C) 2020-2025 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
