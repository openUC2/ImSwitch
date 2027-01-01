"""Telescope mounts: the message bytes, the simulated mount, and the DWARF client against a
WebSocket server that plays the telescope."""
import threading
import time

import pytest
from websockets.sync.server import serve

from imswitch.imcontrol.model import telescope as t


def _wait(condition, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


# -- bytes -----------------------------------------------------------------------------------

def test_joystick_message_is_dwarfiums():
    # dwarfii_api src/__tests__/current_schema.test.js: vectorAngle 45, vectorLength 0.5
    assert t.encode({1: 45.0, 2: 0.5}).hex() == "09000000000080464011000000000000e03f"


def test_packets_are_what_google_protobuf_writes():
    # WsPacket 1.20, device 4, Dwarfium's client id; written once with google.protobuf 7.37
    client = "422430303030444146332d303030302d313030302d383030302d303038303546394233344642"
    assert t.packet(*t.JOYSTICK_STOP).hex() == "080110141804200628b86d" + client
    assert t.packet(*t.FOCUS_STEP, t.encode({1: 1})).hex() \
        == "08011014180420082899753a020801" + client
    assert t.packet(*t.FOCUS_STEP, t.encode({1: 0})).hex() == "0801101418042008289975" + client


def test_decode_reads_back_and_refuses_what_is_no_message():
    envelope = t.decode(t.packet(6, 14006, t.encode({1: 45.0, 2: 0.5})))
    assert (envelope[1], envelope[2], envelope[3], envelope[4], envelope[5]) == (1, 20, 4, 6, 14006)
    assert t.decode(envelope[7]) == {1: 45.0, 2: 0.5}
    assert t._signed(t.decode(t.encode({1: -11501}))[1]) == -11501
    for junk in (b"\xff\xff\xff", b"\x0a\x05ab", b"\x09\x00", b"\x0b"):
        with pytest.raises((ValueError, IndexError, t.struct.error)):
            t.decode(junk)


# -- the simulated mount ---------------------------------------------------------------------

def test_mock_jog_moves_and_stops_by_itself():
    mount = t.MockMount(holdS=0.2, maxSpeedDegS=100)
    mount.jog(0, 1.0)   # right: azimuth
    time.sleep(0.1)
    moving = mount.status()
    assert moving["moving"] and moving["position"]["az"] > 5
    assert _wait(lambda: not mount.status()["moving"], 2)   # nobody asked again
    az = mount.status()["position"]["az"]
    time.sleep(0.1)
    assert mount.status()["position"]["az"] == az
    assert moving["position"]["alt"] == pytest.approx(45, abs=0.01)


def test_jog_directions_can_be_turned_into_the_pictures():
    up = t.MockMount(maxSpeedDegS=100)
    up.nudge(90, 1.0)
    assert up.status()["position"]["alt"] > 45 and up.status()["position"]["az"] == 0
    turned = t.MockMount(maxSpeedDegS=100, angleOffsetDeg=90)
    turned.nudge(0, 1.0)   # "right" is the mount's "up"
    assert turned.status()["position"]["alt"] > 45
    mirrored = t.MockMount(maxSpeedDegS=100, mirror=True)
    mirrored.nudge(90, 1.0)
    assert mirrored.status()["position"]["alt"] < 45


def test_values_out_of_range_are_refused():
    mount = t.MockMount()
    for speed in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            mount.jog(0, speed)
    with pytest.raises(ValueError):
        mount.focus(2)
    assert not mount.status()["moving"]


def test_setup_block():
    assert isinstance(t.makeMount({"driver": "mock", "holdS": 2}), t.MockMount)
    for block, word in (({"driver": "dwarf"}, "host"), ({"driver": "meade"}, "driver"),
                        ({"driver": "mock", "hots": "1.2.3.4"}, "hots")):
        with pytest.raises(ValueError, match=word):
            t.makeMount(block)


# -- the sky ---------------------------------------------------------------------------------

def _nightSide():
    """A place opposite the Sun, so that the Sun guard lets the GoTo through."""
    ra, dec = t.sunPosition()
    return (ra + 12) % 24, -dec


def test_sun_position_at_solstice_and_equinox():
    ra, dec = t.sunPosition(1782030240)   # 2026-06-21 08:24 UTC, June solstice
    assert ra == pytest.approx(6.0, abs=0.02) and dec == pytest.approx(23.44, abs=0.02)
    ra, dec = t.sunPosition(1774017960)   # 2026-03-20 14:46 UTC, March equinox
    assert min(ra, 24 - ra) < 0.02 and abs(dec) < 0.05
    assert t.separationDeg(0, 0, 6, 0) == pytest.approx(90)
    assert t.separationDeg(3, 20, 3, 20) == pytest.approx(0, abs=1e-5)


def test_goto_needs_a_place_and_keeps_away_from_the_sun():
    ra, dec = _nightSide()
    with pytest.raises(ValueError, match="stands"):
        t.MockMount().goto(ra, dec, "Night")
    mount = t.MockMount(longitude=11.6, latitude=50.9)
    for badRa, badDec in ((24, 0), (-1, 0), (5, 91)):
        with pytest.raises(ValueError):
            mount.goto(badRa, badDec)
    sunRa, sunDec = t.sunPosition()
    with pytest.raises(ValueError, match="Sun"):
        mount.goto(sunRa, sunDec, "Sun")
    assert mount.status()["sky"] is None
    mount.goto(sunRa, sunDec, "Sun", nearSun=True)   # the filters are on
    assert mount.status()["sky"]["target"] == "Sun"
    assert mount.status()["location"] == {"lon": 11.6, "lat": 50.9}


def test_mock_goto_arrives_and_follows_until_told_otherwise():
    mount = t.MockMount()
    mount.goto(*_nightSide(), "M31", lon=11.6, lat=50.9)
    assert mount.status()["sky"] == {"phase": "goto", "state": "running", "target": "M31"}
    mount._arrival = 0   # it has arrived
    assert mount.status()["sky"]["phase"] == "tracking"
    mount.stop()         # a stop of the motion does not end the following
    assert mount.status()["sky"]["phase"] == "tracking"
    mount.stopGoto()
    assert mount.status()["sky"] is None
    mount.goto(*_nightSide(), "M13", lon=11.6, lat=50.9)
    mount.stop()         # but it ends a GoTo that is still on its way
    assert mount.status()["sky"] is None


# -- the DWARF client ------------------------------------------------------------------------

class FakeDwarf:
    """Answers every request like the telescope: a reply (type 1) with an error number, 0
    unless `refuse` names one for the command. `drop` closes the connection on a command
    instead of answering it."""

    def __init__(self):
        self.received = []   # (module, cmd, fields)
        self.refuse = {}
        self.drop = set()
        self.notice = None   # fields of the host/slave notice that answers a master lock
        self.reply = {}      # cmd -> fields of its reply, where it is no plain error number
        self.ws = None
        self._server = serve(self._handle, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def push(self, cmd, fields, module=9):
        """Something the telescope says by itself (a notification, type 2)."""
        self.ws.send(t.encode({1: 1, 2: 20, 3: 4, 4: module, 5: cmd, 6: 2, 7: t.encode(fields)}))

    def _handle(self, ws):
        self.ws = ws
        for frame in ws:
            envelope = t.decode(frame)
            assert (envelope[1], envelope[2], envelope[3]) == (1, 20, 4)
            assert envelope[8].decode() == t.CLIENT_ID
            module, cmd = envelope[4], envelope[5]
            self.received.append((module, cmd, t.decode(envelope.get(7, b""))))
            if cmd in self.drop:
                self.drop.discard(cmd)
                return   # closes
            if cmd == 13004 and self.notice is not None:
                ws.send(t.encode({1: 1, 2: 20, 3: 4, 4: 4, 5: t.HOST_SLAVE_NOTICE, 6: 2,
                                  7: t.encode(self.notice)}))
                continue
            ws.send(t.encode({1: 1, 2: 20, 3: 4, 4: module, 5: cmd, 6: 1,
                              7: t.encode(self.reply.get(cmd, {1: self.refuse.get(cmd, 0)}))}))

    def commands(self):
        return [cmd for _, cmd, _ in self.received]

    def close(self):
        self._server.shutdown()


@pytest.fixture
def dwarf(monkeypatch):
    monkeypatch.setattr(t, "RECONNECT_S", 0.1)
    fake = FakeDwarf()
    mounts = []

    def connect(**kwargs):
        mount = t.DwarfMount("127.0.0.1", fake.port, timeoutS=2, **kwargs)
        mounts.append(mount)
        assert _wait(lambda: mount.status()["connected"])
        return mount

    yield fake, connect
    for mount in mounts:
        mount.close()
    fake.close()


def test_dwarf_jog_is_a_joystick_command_that_ends_by_itself(dwarf):
    fake, connect = dwarf
    mount = connect(holdS=0.3)
    mount.jog(45, 0.5)
    assert fake.received == [(6, 14006, {1: 45.0, 2: 0.5})]
    assert mount.status()["moving"]
    assert _wait(lambda: fake.commands()[1:] == [14008, 15003], 3)   # joystick stop, focus stop
    assert _wait(lambda: not mount.status()["moving"])


def test_dwarf_jog_that_is_renewed_keeps_running(dwarf):
    fake, connect = dwarf
    mount = connect(holdS=0.3)
    for _ in range(4):
        mount.jog(180, 1.0)
        time.sleep(0.15)
    assert fake.commands() == [14006] * 4
    mount.stop()
    assert fake.commands()[-2:] == [14008, 15003] and not mount.status()["moving"]


def test_dwarf_focus_and_nudge(dwarf):
    fake, connect = dwarf
    mount = connect()
    mount.focus(1)
    mount.nudge(90, 0.25)
    assert fake.received == [(8, 15001, {1: 1}), (6, 14007, {1: 90.0, 2: 0.25})]
    assert not mount.status()["moving"] and not mount.status()["focusing"]


def test_dwarf_refusal_carries_the_telescopes_error_number(dwarf):
    fake, connect = dwarf
    fake.refuse[15001] = -11501
    mount = connect()
    with pytest.raises(t.TelescopeError) as refused:
        mount.focus(0)
    assert refused.value.reason == "refused" and refused.value.code == -11501
    fake.refuse[14006] = 3
    with pytest.raises(t.TelescopeError):
        mount.jog(0, 0.5)
    assert not mount.status()["moving"]   # it said no: nothing to stop


def test_dwarf_commands_after_connect_go_one_after_the_other(dwarf):
    fake, connect = dwarf
    fake.refuse[16404] = 7   # a refusal is logged, the next command still goes out
    connect(onConnect=[{"module": 14, "cmd": 16404, "fields": {"3": {"1": 1}}},
                       {"module": 1, "cmd": 10050, "fields": {"1": 1}}])
    assert _wait(lambda: len(fake.received) == 2)
    assert fake.received[0][:2] == (14, 16404) and t.decode(fake.received[0][2][3]) == {1: 1}
    assert fake.received[1] == (1, 10050, {1: 1})


def test_dwarf_says_who_controls_it(dwarf):
    fake, connect = dwarf
    fake.notice = {1: 0, 2: 1}   # host mode with the lock, in place of the reply
    mount = connect(onConnect=[{"module": 4, "cmd": 13004, "fields": {"1": True}}])
    assert _wait(lambda: mount.status()["control"] is True)
    assert fake.received == [(4, 13004, {1: 1})]
    fake.notice = {1: 1}         # the app took over
    mount.request(t.MASTER_LOCK, {1: True})
    assert mount.status()["control"] is False


def test_dwarf_stop_that_was_owed_is_sent_when_the_connection_is_back(dwarf):
    fake, connect = dwarf
    mount = connect(holdS=30)
    fake.drop.add(14006)
    with pytest.raises(t.TelescopeError) as lost:
        mount.jog(0, 1.0)
    assert lost.value.reason == "unreachable"
    assert _wait(lambda: fake.commands()[1:3] == [14008, 15003], 3)
    assert _wait(lambda: mount.status()["connected"] and not mount.status()["moving"])


def test_dwarf_goto_is_the_one_click_goto(dwarf):
    fake, connect = dwarf
    mount = connect(longitude=11.5, latitude=50.25)
    ra, dec = _nightSide()
    fake.reply[11013] = {1: 3}           # step 3, error number (field 2) 0: taken
    mount.goto(ra, dec, "M31")
    module, cmd, fields = fake.received[0]
    assert (module, cmd) == (3, 11013)
    assert fields == {1: ra, 2: dec, 3: b"M31", 4: 11.5, 5: 50.25, 6: 2}
    assert mount.status()["sky"] == {"phase": "goto", "state": "running", "target": "M31"}

    fake.push(15233, {2: {1: 4, 2: 3}})             # calibration: plate solving, third try
    assert _wait(lambda: mount.status()["sky"] == {
        "phase": "calibration", "state": "plate solving", "target": "M31"})
    fake.push(15233, {4: {1: 1, 2: "M31"}})         # tracking: running
    assert _wait(lambda: mount.status()["sky"]["phase"] == "tracking")
    mount.stop()                                    # following goes on
    assert 11015 not in fake.commands()
    mount.stopGoto()
    assert fake.commands()[-1] == 11015 and mount.status()["sky"] is None

    fake.reply[11013] = {1: 1, 2: -11501}           # refused: the error number is field 2
    with pytest.raises(t.TelescopeError) as refused:
        mount.goto(ra, dec, "M13")
    assert refused.value.code == -11501 and mount.status()["sky"] is None


def test_dwarf_reports_attitude_and_focus(dwarf):
    fake, connect = dwarf
    mount = connect()
    assert mount.status()["attitude"] is None and mount.status()["focus"] is None
    fake.push(15295, {1: 12.5, 2: 181.25, 3: -0.5})
    fake.push(15257, {1: 1432})
    fake.push(15211, {1: 1, 2: "Vega"})             # a GoTo somebody else started
    assert _wait(lambda: mount.status()["focus"] == 1432)
    status = mount.status()
    assert status["attitude"] == {"pitch": 12.5, "yaw": 181.25, "roll": -0.5}
    assert _wait(lambda: mount.status()["sky"] == {
        "phase": "goto", "state": "running", "target": "Vega"})


def test_dwarf_that_is_not_there(monkeypatch):
    monkeypatch.setattr(t, "RECONNECT_S", 0.1)
    mount = t.DwarfMount("127.0.0.1", 9, timeoutS=0.5)   # nothing listens on the discard port
    try:
        with pytest.raises(t.TelescopeError) as away:
            mount.jog(0, 0.5)
        assert away.value.reason == "unreachable"
        status = mount.status()
        assert status["connected"] is False and status["error"]
        assert not status["moving"]   # the jog never went out: no stop is owed
        with pytest.raises(t.TelescopeError):
            mount.stop()
    finally:
        mount.close()
