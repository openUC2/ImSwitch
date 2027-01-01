"""Telescope mounts for TelescopeController: the DWARFLAB DWARF 3 smart telescope and a
simulated one. No ImSwitch imports. docs/TELESCOPE.md.

The DWARF takes protobuf messages in binary WebSocket frames on port 9900. DWARFLAB publishes
no description of this protocol. The numbers and fields used here are those of Dwarfium's
protocol package (github.com/acocalypso/dwarfii_api, src/current_protocol.ts and
dist/src/current_proto/), which took them from github.com/acocalypso/dwarfAlp. Only commands
from that package's list of current ones are sent. The DWARF II and the DWARF mini speak the
same protocol on their current firmware.

Not yet run against a telescope: the tests check the bytes against Dwarfium's own test
values and against a WebSocket server that plays the telescope.

The few messages needed are written and read here by hand, so ImSwitch needs no protobuf
package. The WebSocket comes from `websockets`, which uvicorn[standard] installs.
"""
import inspect
import logging
import math
import struct
import threading
import time
from typing import Any, Dict, Iterable, Optional

# -- protobuf, as much as these messages need ------------------------------------------------


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1   # a negative number as protobuf writes it
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def encode(fields: Dict[Any, Any]) -> bytes:
    """{field number: value} as a protobuf message. The Python type picks the wire type:
    float is a double, int and bool are varints, bytes and str are length-delimited, and a
    dict is a message inside the message. Zero and empty values are left out, as proto3
    does. Field numbers may be strings, as a JSON file has them."""
    out = b""
    for number, value in fields.items():
        number = int(number)
        if isinstance(value, float):
            if value:
                out += _varint(number << 3 | 1) + struct.pack("<d", value)
        elif isinstance(value, (bytes, str, dict)):
            raw = encode(value) if isinstance(value, dict) \
                else value.encode() if isinstance(value, str) else value
            if raw:
                out += _varint(number << 3 | 2) + _varint(len(raw)) + raw
        elif value:
            out += _varint(number << 3) + _varint(int(value))
    return out


def _readVarint(data: bytes, i: int):
    n = 0
    for shift in range(0, 70, 7):
        byte = data[i]   # IndexError on a message that was cut off
        i += 1
        n |= (byte & 0x7F) << shift
        if byte < 0x80:
            return n, i
    raise ValueError("varint longer than 10 bytes")


def decode(data: bytes) -> Dict[int, Any]:
    """A protobuf message as {field number: value}: int for a varint (unsigned), float for
    a double or float, bytes for a length-delimited field. Raises ValueError, IndexError or
    struct.error on bytes that are no message."""
    out, i = {}, 0
    while i < len(data):
        key, i = _readVarint(data, i)
        wire = key & 7
        if wire == 0:
            value, i = _readVarint(data, i)
        elif wire == 1:
            value, i = struct.unpack_from("<d", data, i)[0], i + 8
        elif wire == 2:
            n, i = _readVarint(data, i)
            if i + n > len(data):
                raise ValueError("field longer than the message")
            value, i = data[i:i + n], i + n
        elif wire == 5:
            value, i = struct.unpack_from("<f", data, i)[0], i + 4
        else:
            raise ValueError(f"wire type {wire}")
        out[key >> 3] = value
    return out


def _signed(n: int) -> int:
    return n - (1 << 64) if n >= 1 << 63 else n


# -- the DWARF's commands (module, command) --------------------------------------------------

JOYSTICK = (6, 14006)        # {1: angle in degrees (double), 2: length 0..1 (double)}
JOYSTICK_STEP = (6, 14007)   # the same fields; one short move
JOYSTICK_STOP = (6, 14008)
FOCUS_STEP = (8, 15001)      # {1: direction 0 or 1}
FOCUS_RUN = (8, 15002)       # {1: direction 0 or 1}
FOCUS_STOP = (8, 15003)
DEVICE_STATE = (14, 16405)   # read only; Dwarfium's heartbeat
MASTER_LOCK = (4, 13004)     # {1: lock}: this client takes the control of the telescope
HOST_SLAVE_NOTICE = 15223    # {1: mode, 2: lock}; also the telescope's answer to MASTER_LOCK
# "One-click GoTo": the telescope focuses and calibrates itself if it has to, turns to the
# place and follows it. {1: ra in hours, 2: dec in degrees, 3: name, 4: lon, 5: lat,
# 6: shooting mode, 7: goto only}; the reply has its error number in field 2
GOTO = (3, 11013)
GOTO_STOP = (3, 11015)
# What the telescope says by itself about that: {1: state, 2: name of the target}
SKY_NOTICES = {15210: "calibration", 15211: "goto", 15212: "tracking"}
GOTO_NOTICE = 15233          # one of the four below as a message inside, by field number
GOTO_PHASES = {1: "autofocus", 2: "calibration", 3: "goto", 4: "tracking"}
SKY_STATES = ("idle", "running", "stopping", "stopped", "plate solving")
ATTITUDE_NOTICE = 15295      # {1: pitch, 2: yaw, 3: roll}, doubles
FOCUS_NOTICES = (15257, 15300, 15305)   # {1: position}
SUN_MARGIN_DEG = 20.0        # a GoTo closer to the Sun than this must be asked for by name

CLIENT_ID = "0000DAF3-0000-1000-8000-00805F9B34FB"   # Dwarfium's for the DWARF 3
HEARTBEAT_S = 5.0    # ask for the device state after this long without a frame
RECONNECT_S = 3.0


def packet(module: int, cmd: int, data: bytes = b"", *, minorVersion: int = 20,
           deviceId: int = 4, clientId: str = CLIENT_ID) -> bytes:
    """One request (WsPacket, type 0) for the telescope."""
    return encode({1: 1, 2: minorVersion, 3: deviceId, 4: module, 5: cmd, 7: data, 8: clientId})


def sunPosition(when: Optional[float] = None):
    """Right ascension (hours) and declination (degrees) of the Sun at the Unix time `when`,
    now without it. The Astronomical Almanac's short formula, good to 0.01 degrees."""
    n = (time.time() if when is None else when) / 86400.0 - 10957.5   # days since J2000.0
    g = math.radians(357.528 + 0.9856003 * n)
    lam = math.radians(280.460 + 0.9856474 * n + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))) % 360.0
    return ra / 15.0, math.degrees(math.asin(math.sin(eps) * math.sin(lam)))


def separationDeg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Angle in degrees between two places in the sky (right ascensions in hours)."""
    a1, d1, a2, d2 = (math.radians(x) for x in (ra1 * 15, dec1, ra2 * 15, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class TelescopeError(Exception):
    """The telescope did not do what was asked. reason: "unreachable" (no connection),
    "timeout" (no reply) or "refused" (it answered with the error number `code`). sent: the
    command went out, so the telescope may have started it all the same."""

    def __init__(self, message: str, reason: str, code: Optional[int] = None, sent: bool = True):
        super().__init__(message)
        self.reason = reason
        self.code = code
        self.sent = sent


# -- mounts ----------------------------------------------------------------------------------


class Mount:
    """What TelescopeController drives. Angles are in degrees in the picture of the tele
    camera: 0 is right, 90 is up, counter-clockwise. Speeds are fractions 0..1 of the mount's
    fastest.

    A jog and a continuous focus run end by themselves `holdS` after the last call that
    asked for them: a browser that lost its connection must not leave the mount running.

    A GoTo is the telescope's own work: it turns to a place in the sky and follows it until
    it is told otherwise. It does not end by itself.

    A subclass sends the commands: _jog(angle, speed), _nudge(angle, speed), _stopJog(),
    _focus(direction, continuous), _stopFocus(), _goto(ra, dec, name, lon, lat),
    _stopGoto(); each raises TelescopeError when the telescope does not do it.
    """

    driver = "none"

    def __init__(self, *, holdS: float = 1.0, angleOffsetDeg: float = 0.0, mirror: bool = False,
                 longitude: Optional[float] = None, latitude: Optional[float] = None,
                 log=None):
        self.longitude, self.latitude = longitude, latitude   # degrees, east and north positive
        self._sky: Optional[Dict[str, str]] = None   # {phase, state, target} of a GoTo
        self.holdS = float(holdS)
        self.angleOffsetDeg = float(angleOffsetDeg)
        self.mirror = bool(mirror)
        self._log = log or logging.getLogger(__name__)   # anything with info() and warning()
        self._moving = False     # a jog was asked for and its stop is still owed
        self._focusing = False   # the same for a focus run
        self._timer: Optional[threading.Timer] = None
        self._timerLock = threading.Lock()

    def _state(self) -> Dict[str, Any]:
        """What the subclass adds to status()."""
        return {}

    def close(self):
        self._hold(None)

    def _angle(self, angle: float) -> float:
        return ((-angle if self.mirror else angle) + self.angleOffsetDeg) % 360.0

    @staticmethod
    def _speed(speed: float) -> float:
        if not 0 < speed <= 1:
            raise ValueError("speed must be above 0 and at most 1")
        return float(speed)

    def _hold(self, seconds: Optional[float]):
        """Start the timer that stops everything again, or with None take it away."""
        with self._timerLock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = None
            if seconds is not None:
                self._timer = threading.Timer(seconds, self._expired)
                self._timer.daemon = True
                self._timer.start()

    def _start(self, flag: str, send, *args):
        """Send a command that starts a motion. The motion counts as running before the
        command goes out: a reply that gets lost still means that a stop is owed."""
        setattr(self, flag, True)
        self._hold(self.holdS)
        try:
            send(*args)
        except TelescopeError as e:
            if e.reason == "refused" or not e.sent:   # the telescope did not start it
                setattr(self, flag, False)
                if not (self._moving or self._focusing):
                    self._hold(None)
            raise

    def _expired(self):
        try:
            self.stop()
        except TelescopeError as e:
            self._log.warning(f"Could not stop the telescope {self.holdS:g} s after the last "
                              f"jog: {e}")

    def jog(self, angle: float, speed: float = 0.5):
        """Move at a constant speed until stop(), at most `holdS`; call again to go on."""
        self._start("_moving", self._jog, self._angle(angle), self._speed(speed))

    def nudge(self, angle: float, speed: float = 0.5):
        """One short move; how far is the telescope's own choice."""
        self._nudge(self._angle(angle), self._speed(speed))

    def focus(self, direction: int, continuous: bool = False):
        """One focus step, or with continuous a run until stop(), at most `holdS`."""
        if direction not in (0, 1):
            raise ValueError("direction must be 0 or 1")
        if continuous:
            self._start("_focusing", self._focus, direction, True)
        else:
            self._focus(direction, False)

    def goto(self, ra: float, dec: float, name: str = "", lon: Optional[float] = None,
             lat: Optional[float] = None, nearSun: bool = False):
        """Turn to right ascension `ra` (hours) and declination `dec` (degrees), as star
        catalogues give them, and follow that place. lon and lat (degrees, east and north
        positive) say where the telescope stands; without them the setup's count. A place
        within SUN_MARGIN_DEG of the Sun is refused unless nearSun says the solar filters
        are on. Returns once the telescope has taken the order, not when it has arrived."""
        lon = self.longitude if lon is None else lon
        lat = self.latitude if lat is None else lat
        if lon is None or lat is None:
            raise ValueError("where the telescope stands is missing: lon and lat, or "
                             "longitude and latitude in the setup's telescope block")
        if not (0 <= ra < 24 and -90 <= dec <= 90 and -180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("ra must be in [0, 24) hours, dec and lat in [-90, 90] degrees, "
                             "lon in [-180, 180] degrees")
        fromSun = separationDeg(ra, dec, *sunPosition())
        if fromSun < SUN_MARGIN_DEG and not nearSun:
            raise ValueError(f"This place is {fromSun:.0f} degrees from the Sun. With the "
                             f"solar filters on, say so (nearSun) and ask again.")
        before, self._sky = self._sky, {"phase": "goto", "state": "running", "target": str(name)}
        try:
            self._goto(float(ra), float(dec), str(name), float(lon), float(lat))
        except TelescopeError:
            self._sky = before
            raise

    def stopGoto(self):
        """End a GoTo and the following of its target."""
        self._stopGoto()
        self._sky = None

    def _slewing(self) -> bool:
        sky = self._sky
        return bool(sky) and sky["phase"] != "tracking" \
            and sky["state"] in ("running", "plate solving")

    def stop(self):
        """Stop a jog, a focus run and a GoTo that is still on its way (not the following
        of a target that was reached: stopGoto ends that). Asks the telescope for each,
        also when one fails. A stop of a jog or a focus run that did not reach the
        telescope stays owed and is sent when it is back."""
        self._hold(None)
        error = None
        if self._slewing():
            try:
                self.stopGoto()
            except TelescopeError as e:
                error = e
        for send, flag in ((self._stopJog, "_moving"), (self._stopFocus, "_focusing")):
            try:
                send()
            except TelescopeError as e:
                error = error or e
                if e.reason != "refused":
                    continue
            setattr(self, flag, False)
        if error:
            raise error

    def status(self) -> Dict[str, Any]:
        location = None if self.longitude is None or self.latitude is None \
            else {"lon": self.longitude, "lat": self.latitude}
        return {"driver": self.driver, "connected": True, "error": None, "moving": self._moving,
                "focusing": self._focusing, "holdS": self.holdS, "position": None,
                "location": location, **self._state(), "sky": self._sky}


class MockMount(Mount):
    """Simulated mount for work without a telescope: a jog turns azimuth and altitude at
    `maxSpeedDegS` times the speed, altitude stays between 0 and 90 degrees."""

    driver = "mock"

    def __init__(self, *, maxSpeedDegS: float = 10.0, **kwargs):
        super().__init__(**kwargs)
        self.maxSpeedDegS = float(maxSpeedDegS)
        self._lock = threading.Lock()
        self._az, self._alt, self._focusSteps = 0.0, 45.0, 0
        self._rate = (0.0, 0.0, 0)   # degrees/s in azimuth and altitude, focus steps/s
        self._since = time.monotonic()

    def _advance(self, rate=None):
        with self._lock:
            now = time.monotonic()
            dt, self._since = now - self._since, now
            self._az = (self._az + self._rate[0] * dt) % 360.0
            self._alt = min(90.0, max(0.0, self._alt + self._rate[1] * dt))
            self._focusSteps += round(self._rate[2] * dt)
            if rate is not None:
                self._rate = rate

    def _vector(self, angle, speed):
        self._advance()
        v = self.maxSpeedDegS * speed
        return v * math.cos(math.radians(angle)), v * math.sin(math.radians(angle))

    def _jog(self, angle, speed):
        self._advance((*self._vector(angle, speed), self._rate[2]))

    def _nudge(self, angle, speed):
        daz, dalt = self._vector(angle, speed)
        with self._lock:   # a tenth of a second of jog
            self._az = (self._az + daz * 0.1) % 360.0
            self._alt = min(90.0, max(0.0, self._alt + dalt * 0.1))

    def _stopJog(self):
        self._advance((0.0, 0.0, self._rate[2]))

    def _focus(self, direction, continuous):
        sign = 1 if direction else -1
        if continuous:
            self._advance((self._rate[0], self._rate[1], 20 * sign))
        else:
            with self._lock:
                self._focusSteps += sign

    def _stopFocus(self):
        self._advance((self._rate[0], self._rate[1], 0))

    def _goto(self, ra, dec, name, lon, lat):
        self._arrival = time.monotonic() + 2.0   # it "arrives" after two seconds

    def _stopGoto(self):
        pass

    def _state(self):
        if self._sky and self._sky["phase"] == "goto" and time.monotonic() > self._arrival:
            self._sky = {**self._sky, "phase": "tracking"}
        self._advance()
        return {"position": {"az": round(self._az, 4), "alt": round(self._alt, 4)},
                "focus": self._focusSteps}


class DwarfMount(Mount):
    """DWARF 3 over its WebSocket. A thread keeps the connection, opens it again after a
    loss and reads the replies. The telescope does not say where it points.

    onConnect: commands sent after every connect, one after the other, each {"module": m,
    "cmd": c, "fields": {"1": value}} (a dict as a value is a message inside). One that the
    telescope refuses or does not answer is logged and the next one follows. For what the
    telescope needs before it obeys and streams: taking control, starting the previews.
    """

    driver = "dwarf"

    def __init__(self, host: str, port: int = 9900, *, onConnect: Iterable[dict] = (),
                 minorVersion: int = 20, deviceId: int = 4, clientId: str = CLIENT_ID,
                 timeoutS: float = 5.0, shootingMode: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.shootingMode = int(shootingMode)   # Dwarfium's value for a GoTo
        self._attitude: Optional[Dict[str, float]] = None
        self._focusPosition: Optional[int] = None
        self.host = host
        self.url = f"ws://{host}:{int(port)}"
        self.timeoutS = float(timeoutS)
        self._envelope = {"minorVersion": int(minorVersion), "deviceId": int(deviceId),
                          "clientId": str(clientId)}
        self._onConnect = [((int(c["module"]), int(c["cmd"])), dict(c.get("fields") or {}))
                           for c in onConnect]
        self._ws = None
        self._error: Optional[str] = "not connected yet"
        self._control: Optional[bool] = None
        self._waiting: Dict[tuple, list] = {}   # (module, cmd) -> waiters, oldest first
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="DwarfMount")
        self._thread.start()

    # -- connection --------------------------------------------------------------------------
    def _run(self):
        from websockets.sync.client import connect
        # websockets pings by itself from version 15 on; nobody knows whether the telescope
        # answers pings (a browser cannot send any), so the heartbeat below does that job
        options = {"ping_interval": None} \
            if "ping_interval" in inspect.signature(connect).parameters else {}
        while not self._closed.is_set():
            try:
                with connect(self.url, open_timeout=self.timeoutS, **options) as ws:
                    self._ws, self._error = ws, None
                    self._log.info(f"Connected to the telescope at {self.url}")
                    if self._moving or self._focusing:   # the connection was lost while it ran
                        ws.send(self._packet(JOYSTICK_STOP))
                        ws.send(self._packet(FOCUS_STOP))
                        self._moving = self._focusing = False
                    threading.Thread(target=self._startUp, daemon=True,
                                     name="DwarfMount-start").start()
                    self._serve(ws)
            except Exception as e:   # refused, timed out, closed, DNS: all mean "try again"
                if not self._closed.is_set():
                    message = f"{type(e).__name__}: {e}"
                    if message != self._error:
                        self._log.warning(f"No connection to the telescope at {self.url} "
                                          f"({message}); trying again every {RECONNECT_S:g} s")
                    self._error = message
            finally:
                self._ws = self._control = None
                with self._lock:
                    waiters = [w for queue in self._waiting.values() for w in queue]
                    self._waiting.clear()
                for waiter in waiters:   # reply stays None: connection lost
                    waiter["event"].set()
            self._closed.wait(RECONNECT_S)

    def _startUp(self):
        for command, fields in self._onConnect:
            try:
                self.request(command, fields)
            except TelescopeError as e:
                self._log.warning(f"onConnect command {command}: {e}")
                if e.reason == "unreachable":
                    return

    def _serve(self, ws):
        lastFrame = time.monotonic()
        while not self._closed.is_set():
            try:
                frame = ws.recv(timeout=HEARTBEAT_S)
            except TimeoutError:
                if time.monotonic() - lastFrame > 3 * HEARTBEAT_S:
                    raise ConnectionError(f"nothing from the telescope for {3 * HEARTBEAT_S:g} s")
                ws.send(self._packet(DEVICE_STATE))
                continue
            lastFrame = time.monotonic()
            if isinstance(frame, bytes):
                self._onFrame(frame)

    def _onFrame(self, frame: bytes):
        try:
            envelope = decode(frame)
            module, cmd, kind = envelope.get(4), envelope.get(5), envelope.get(6, 0)
            body = decode(envelope.get(7, b""))
            self._onNotice(cmd, body)
        except (ValueError, IndexError, struct.error, AttributeError, TypeError):
            return   # not a packet of this protocol
        if cmd == HOST_SLAVE_NOTICE:   # Dwarfium: mode 0 with the lock is control
            self._control = body.get(1, 0) == 0 and bool(body.get(2, 0))
            module, cmd, body = *MASTER_LOCK, {}   # it can come in place of that reply
        elif kind not in (1, 3):
            return
        with self._lock:   # a reply; there is no request number, so the oldest waiter
            queue = self._waiting.get((module, cmd))
            waiter = queue.pop(0) if queue else None
        if waiter is not None:
            waiter["reply"] = body
            waiter["event"].set()

    def _onNotice(self, cmd: int, body: Dict[int, Any]):
        """What the telescope says by itself: how far a GoTo is, its attitude, its focus."""
        if cmd == GOTO_NOTICE:
            for field, phase in GOTO_PHASES.items():
                if field in body:
                    self._skyNotice(phase, decode(body[field]))
        elif cmd in SKY_NOTICES:
            self._skyNotice(SKY_NOTICES[cmd], body)
        elif cmd == ATTITUDE_NOTICE:
            self._attitude = {"pitch": float(body.get(1, 0.0)), "yaw": float(body.get(2, 0.0)),
                              "roll": float(body.get(3, 0.0))}
        elif cmd in FOCUS_NOTICES:
            self._focusPosition = _signed(body.get(1, 0))

    def _skyNotice(self, phase: str, inner: Dict[int, Any]):
        state = inner.get(1, 0)
        target = inner.get(2, b"") if phase in ("goto", "tracking") else b""
        if not isinstance(target, bytes):
            target = b""
        if not target and self._sky:   # calibration and autofocus do not name the target
            target = self._sky["target"].encode()
        self._sky = {"phase": phase, "target": target.decode(errors="replace"),
                     "state": SKY_STATES[state] if state < len(SKY_STATES) else str(state)}

    def _packet(self, command: tuple, fields: Optional[Dict[int, Any]] = None) -> bytes:
        return packet(*command, encode(fields or {}), **self._envelope)

    def request(self, command: tuple, fields: Optional[Dict[int, Any]] = None,
                codeField: int = 1) -> Dict[int, Any]:
        """Send one command and wait for the telescope's reply, whose error number is in
        `codeField` (0: done). Raises TelescopeError."""
        ws = self._ws
        if ws is None:
            raise TelescopeError(f"No connection to the telescope at {self.url}"
                                 + (f" ({self._error})" if self._error else ""), "unreachable",
                                 sent=False)
        waiter = {"event": threading.Event(), "reply": None}
        with self._lock:
            self._waiting.setdefault(command, []).append(waiter)
        try:
            ws.send(self._packet(command, fields))
        except Exception as e:
            raise TelescopeError(f"Could not send to the telescope: {e}", "unreachable",
                                 sent=False) from e
        if not waiter["event"].wait(self.timeoutS):
            with self._lock:
                if waiter in self._waiting.get(command, []):
                    self._waiting[command].remove(waiter)
            raise TelescopeError(f"The telescope did not answer command {command[1]} within "
                                 f"{self.timeoutS:g} s", "timeout")
        if waiter["reply"] is None:
            raise TelescopeError("The connection to the telescope was lost", "unreachable")
        code = _signed(waiter["reply"].get(codeField, 0))
        if code:
            raise TelescopeError(f"The telescope refused command {command[1]} with error "
                                 f"{code}", "refused", code)
        return waiter["reply"]

    def close(self):
        super().close()
        self._closed.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        self._thread.join(timeout=self.timeoutS + 1)

    # -- commands ----------------------------------------------------------------------------
    def _jog(self, angle, speed):
        self.request(JOYSTICK, {1: float(angle), 2: float(speed)})

    def _nudge(self, angle, speed):
        self.request(JOYSTICK_STEP, {1: float(angle), 2: float(speed)})

    def _stopJog(self):
        self.request(JOYSTICK_STOP)

    def _focus(self, direction, continuous):
        self.request(FOCUS_RUN if continuous else FOCUS_STEP, {1: int(direction)})

    def _stopFocus(self):
        self.request(FOCUS_STOP)

    def _goto(self, ra, dec, name, lon, lat):
        self.request(GOTO, {1: ra, 2: dec, 3: name, 4: lon, 5: lat, 6: self.shootingMode},
                     codeField=2)

    def _stopGoto(self):
        self.request(GOTO_STOP)

    def _state(self):
        return {"host": self.host, "connected": self._ws is not None, "error": self._error,
                "control": self._control, "attitude": self._attitude,
                "focus": self._focusPosition}


_MOUNT_KEYS = {"holdS", "angleOffsetDeg", "mirror", "longitude", "latitude"}
_DRIVERS = {
    "dwarf": (DwarfMount, _MOUNT_KEYS | {"host", "port", "onConnect", "minorVersion",
                                         "deviceId", "clientId", "timeoutS", "shootingMode"}),
    "mock": (MockMount, _MOUNT_KEYS | {"maxSpeedDegS"}),
}


def makeMount(config: Dict[str, Any], log=None) -> Mount:
    """The mount a setup's ``telescope`` block describes. Raises ValueError on a driver or a
    key it does not know, so that a typing error in the setup is not passed over."""
    config = dict(config or {})
    driver = config.pop("driver", "dwarf")
    if driver not in _DRIVERS:
        raise ValueError(f"telescope.driver {driver!r} is not one of {sorted(_DRIVERS)}")
    cls, keys = _DRIVERS[driver]
    unknown = sorted(set(config) - keys)
    if unknown:
        raise ValueError(f"telescope: unknown keys {unknown} for driver {driver!r}; "
                         f"known are {sorted(keys)}")
    if driver == "dwarf" and not config.get("host"):
        raise ValueError("telescope.host is missing: the telescope's IP address")
    return cls(log=log, **config)
