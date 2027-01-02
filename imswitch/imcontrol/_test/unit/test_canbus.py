"""imswitch.imcontrol.model.canbus without hardware or network.

The firmware server is a fake requests.get, the master a fake uc2rest client.
These pin the rules the update relies on: which image a board gets, that
downloads are verified, that a failed attempt is not a terminal error, that
"done" means the rebooted board reports the new version, and that one writer
at a time uses the master's serial port.
"""
import hashlib
import io
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

import uc2rest
from uc2rest.simulated import SimulatedBoard

from imswitch.imcontrol.model.canbus import (CanNetwork, FirmwareServer, UpdateHooks,
                                             board_identity, device_mapping,
                                             recommend_image, update_status)
from imswitch.imcontrol.model.canbus import bus as bus_module
from imswitch.imcontrol.model.canbus import firmware_server as server_module
from imswitch.imcontrol.model.canbus.images import image_protocol

OLD = "UC2-ESP v2.0"
NEW = "v2026.0.0-beta.4-7-gbd08544-t20260930125929"
MASTER = "esp32_UC2_canopen_master_release.bin"
MOTOR_Y = "esp32_UC2_canopen_slave_motor_release_motY.bin"
LED = "esp32_UC2_canopen_slave_led_release.bin"
IMAGE = b"\xe9" + bytes(99)
URL = "http://fw/firmware"


class FakeServer:
    """requests.get for the firmware server: listing, version.json, files."""

    def __init__(self, files=None, version=NEW, manifest=True):
        self.files = dict(files or {MASTER: IMAGE, MOTOR_Y: IMAGE, LED: IMAGE})
        self.manifest = {"version": version, "commit_time": "2026-09-30T12:59:29Z", "files": {
            n: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
            for n, b in self.files.items()}} if manifest else None
        self.downloads = []
        self.down = False

    def get(self, url, headers=None, timeout=None, stream=False):
        if self.down:
            raise server_module.requests.exceptions.ConnectionError("server down")
        path = url[len(URL):].strip("/")
        if path == "":
            body = [{"name": n, "size": len(b), "mod_time": "t"} for n, b in self.files.items()]
        elif path == "version.json" and self.manifest is not None:
            body = self.manifest
        elif path in self.files:
            self.downloads.append(path)
            return Response(raw=self.files[path])
        else:
            return Response(status=404)
        return Response(body=body)


REPO = "youseetoo/uc2-esp32"
RELEASE_TAG = "v2026.0.0-beta.4"


class FakeGitHub:
    """requests.get for the GitHub API and release downloads. The newest
    release only has web-flasher images; the pre-release before it has the
    esp32_* images (LED uploaded before GitHub published digests)."""

    def __init__(self):
        self.files = {MASTER: IMAGE, MOTOR_Y: IMAGE, LED: IMAGE}
        web = [self._asset("can-hat-master-v2.bin", IMAGE),
               {"name": "can-hat-master-v2-manifest.json", "size": 10}]
        images = [self._asset(n, b, digest=n != LED) for n, b in self.files.items()]
        self.releases = [
            {"tag_name": "v2026.01.19-3", "draft": False, "prerelease": False, "assets": web},
            {"tag_name": RELEASE_TAG, "draft": False, "prerelease": True, "assets": images},
            {"tag_name": "v9-draft", "draft": True, "prerelease": False, "assets": images}]
        for r in self.releases:
            r["html_url"] = f"https://github.com/{REPO}/releases/tag/{r['tag_name']}"
        self.api_calls, self.downloads, self.rate_limited = 0, [], False

    @staticmethod
    def _asset(name, data, digest=True):
        return {"name": name, "size": len(data), "updated_at": "t",
                "digest": f"sha256:{hashlib.sha256(data).hexdigest()}" if digest else None}

    def get(self, url, headers=None, timeout=None, stream=False):
        api = f"{server_module.GITHUB_API}/repos/{REPO}/releases"
        download = f"https://github.com/{REPO}/releases/download/{RELEASE_TAG}/"
        if url.startswith(download):
            self.downloads.append(url[len(download):])
            return Response(raw=self.files[url[len(download):]])
        self.api_calls += 1
        if self.rate_limited:
            return Response(status=403, headers={"X-RateLimit-Remaining": "0"})
        if url.startswith(f"{api}?"):
            return Response(body=self.releases)
        tag = url[len(f"{api}/tags/"):]
        found = next((r for r in self.releases if r["tag_name"] == tag), None)
        return Response(body=found) if found else Response(status=404)


class Response:
    def __init__(self, body=None, raw=b"", status=200, headers=None):
        self._body, self.raw, self.status = body, io.BytesIO(raw), status
        self.status_code, self.headers = status, headers or {}

    def json(self):
        return json.loads(json.dumps(self._body))

    def raise_for_status(self):
        if self.status != 200:
            raise server_module.requests.exceptions.HTTPError(str(self.status))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeCanOta:
    """uc2rest canota: an attempt reports failure via status_callback unless its outcome is True."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self._cancel_event = threading.Event()

    def start_can_streaming_ota_blocking(self, can_id, firmware_path, progress_callback,
                                         status_callback):
        ok = self.outcomes.pop(0)
        if ok:
            progress_callback(1, 1, 100, 20.0)
        else:
            status_callback("Master reported error at chunk #1: size_write_failed", False)
        return ok

    def cancel_streaming_ota(self):
        self._cancel_event.set()


def scan_result(*nodes, master_version=OLD, master_image=None):
    return {"master": {"canId": 1, "fwVersion": master_version, "fwImage": master_image},
            "scan": list(nodes)}


def node(can_id, kind, version=OLD, image=None, reachable=True):
    return {"canId": can_id, "deviceTypeStr": kind, "fwVersion": version, "fwImage": image,
            "statusStr": "idle" if reachable else "unreachable"}


class FakeCan:
    def __init__(self, *scans):
        self.scans = list(scans)

    def scan(self, timeout=5, probe_range=False):
        return self.scans.pop(0) if len(self.scans) > 1 else self.scans[0]


class Link:
    def __init__(self):
        self.calls = []

    def release(self):
        self.calls.append("release")

    def restore(self):
        self.calls.append("restore")

    def current_port(self):
        return "/dev/ttyUSB0"


@pytest.fixture
def server(monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(server_module.requests, "get", fake.get)
    return fake


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: real_sleep(0) if s else None)


def network(tmp_path, *scans, outcomes=(True,), usb=None, hooks=None):
    client = SimpleNamespace(can=FakeCan(*(scans or [scan_result()])), canota=FakeCanOta(outcomes))
    emitted = []
    hooks = hooks or UpdateHooks(usb_info=lambda: usb if usb is not None else {
        "connected": True, "pindef": "UC2_canopen_master", "isMaster": True,
        "fwVersion": OLD, "serialport": "/dev/ttyUSB0"})
    net = CanNetwork(lambda: client, URL, tmp_path, Link(), hooks, emit_ota=emitted.append,
                     logger=logging.getLogger("test"))
    return net, client, emitted


# ── versions and images ─────────────────────────────────────────────────────

@pytest.mark.parametrize("installed, available, expected", [
    (NEW, NEW, "up_to_date"),
    (OLD, NEW, "update_available"),          # firmware before version reporting
    (None, NEW, "update_available"),
    ("v2026.0.0-beta.4-5-gaaaaaaa-t20260901000000", NEW, "update_available"),
    ("v2026.0.0-beta.4-8-gbbbbbbb-t20261001000000-dirty", NEW, "device_newer"),
    ("v2026.1.0", NEW, "update_available"),  # tag build: no timestamp to order by
    (NEW, None, "unknown"),                  # server has no version.json
])
def test_update_status(installed, available, expected):
    assert update_status(installed, available) == expected


def test_device_mapping_comes_from_the_one_can_table():
    mapping = device_mapping()
    assert mapping["master"] == 1
    assert mapping["motors"]["Y"] == 12 and mapping["laser"]["laser_0"] == 20


@pytest.mark.parametrize("identity, on_server, filename, source", [
    # a board that reports its image gets exactly that image
    ({"fwImage": MOTOR_Y, "pindef": "UC2_canopen_slave_motor", "canId": 11},
     {MOTOR_Y, "esp32_UC2_canopen_slave_motor_release_motX.bin"}, MOTOR_Y, "reported"),
    # old motor firmware: the CAN id picks the axis, the shared pindef cannot
    ({"pindef": "UC2_canopen_slave_motor", "canId": 12},
     {MOTOR_Y, "esp32_UC2_canopen_slave_motor_release.bin"}, MOTOR_Y, "can_id"),
    # several boards act as master: the pindef outranks the CAN-HAT master image
    ({"pindef": "UC2_4", "canId": 1}, {MASTER, "esp32_UC2_4.bin"}, "esp32_UC2_4.bin", "pindef"),
    ({"pindef": "UC2_canopen_master", "canId": 1}, {MASTER}, MASTER, "pindef"),
    # pindef and env differ for some XIAO builds
    ({"pindef": "UC2_esp32s3_xiao"}, {"esp32_seeed_xiao_esp32s3.bin"},
     "esp32_seeed_xiao_esp32s3.bin", "pindef"),
    # the reported image is missing on this server: fall back, say so
    ({"fwImage": "esp32_UC2_3_custom.bin", "pindef": "UC2_3"}, {"esp32_UC2_3.bin"},
     "esp32_UC2_3.bin", "pindef"),
    ({"pindef": "UC2_3"}, {MASTER}, None, None),
    ({}, {MASTER}, None, None),
])
def test_recommend_image(identity, on_server, filename, source):
    recommended = recommend_image(identity, on_server)
    assert recommended["filename"] == filename and recommended["source"] == source
    assert recommended["reason"]


def test_recommend_image_offers_the_merged_twin_and_lists_candidates():
    recommended = recommend_image({"fwImage": "esp32_UC2_3.bin", "pindef": "UC2_3"},
                                  {"esp32_UC2_3.bin", "esp32_UC2_3_merged.bin"})
    assert recommended["merged"] == "esp32_UC2_3_merged.bin"
    assert [c["filename"] for c in recommended["candidates"]] == [
        "esp32_UC2_3.bin", "esp32_UC2_3_release.bin"]  # deduplicated, best reason kept
    assert recommended["candidates"][0]["source"] == "reported"


def test_server_recommend_attaches_the_listing_entry(server, tmp_path):
    result = FirmwareServer(URL, tmp_path).recommend({"pindef": "UC2_canopen_master",
                                                      "isMaster": True, "canId": 1})
    assert result["status"] == "success" and result["server_version"] == NEW
    assert result["recommended"]["filename"] == MASTER
    assert result["recommended"]["file"]["sha256"] == hashlib.sha256(IMAGE).hexdigest()
    server.down = True
    assert FirmwareServer(URL, tmp_path).recommend({"pindef": "x"})["status"] == "error"


def test_board_identity():
    motor = board_identity({"uc2": 3, "firmware": NEW, "image": MOTOR_Y, "role": "node", "node": 12,
                            "board": "UC2_canopen_slave_motor", "mac": "aa:bb"})
    assert motor == {"fwVersion": NEW, "fwImage": MOTOR_Y, "pindef": "UC2_canopen_slave_motor",
                     "isMaster": False, "canId": 12, "mac": "aa:bb", "protocol": 3}
    # the firmware before this protocol does not tell its role
    old = board_identity({"board": "UC2_canopen_master", "firmware": OLD, "node": 1})
    assert old["isMaster"] and old["protocol"] == 1
    assert board_identity({"board": "UC2_3", "role": "standalone", "node": 0})["canId"] is None


@pytest.fixture
def usb_board(tmp_path, monkeypatch):
    """The UsbFlasher, and a simulated node on /dev/ttyACM0."""
    board, client = SimulatedBoard(role="node"), uc2rest.UC2Client
    monkeypatch.setattr(uc2rest, "UC2Client", lambda port, baud: client(board, baud))
    net, _, _ = network(tmp_path)
    monkeypatch.setattr(net.usb, "detect_chip", lambda port: "esp32s3")
    return net, board


def test_a_board_on_its_own_port(usb_board):
    net, board = usb_board
    found = net.usb.identify("/dev/ttyACM0")
    assert found["status"] == "success" and found["chip"] == "esp32s3"
    assert found["identity"]["isMaster"] is False
    assert net.usb.probe_state("/dev/ttyACM0")["firmware_ok"] is True
    board.answers["/can_act"] = {}
    assert net.usb.send_can_address("/dev/ttyACM0", address=12)["status"] == "success"
    assert [r["nodeId"] for r in board.requests if r["task"] == "/can_act"] == [12]
    before = board.axes[1].position
    done = net.usb.test_action("/dev/ttyACM0", "motor", stepperid=1, position=100, speed=100000)
    assert done["status"] == "success" and board.axes[1].position == before + 100
    assert net.usb.test_action("/dev/ttyACM0", "toaster")["status"] == "error"
    net.guard.usb.acquire()  # a flash owns the serial port: do not open another
    assert net.usb.identify("/dev/ttyACM0")["status"] == "busy"
    net.guard.usb.release()


def test_a_board_on_its_own_port_whose_firmware_does_not_fit(usb_board):
    net, board = usb_board
    board.protocol = None
    assert net.usb.identify("/dev/ttyACM0")["identity"]["pindef"]     # to find its image
    probe = net.usb.probe_state("/dev/ttyACM0")
    assert probe["status"] == "error" and probe["firmware_ok"] is False
    failed = net.usb.send_can_address("/dev/ttyACM0", address=12)
    assert failed["status"] == "error" and "firmware" in failed["message"]


# ── firmware server ─────────────────────────────────────────────────────────

def test_files_carry_version_and_sha256(server, tmp_path):
    files = FirmwareServer(URL, tmp_path).files()
    assert files["server_version"] == NEW
    motor = next(f for f in files["files"] if f["filename"] == MOTOR_Y)
    assert motor["version"] == NEW and motor["sha256"] == hashlib.sha256(IMAGE).hexdigest()
    by_id = FirmwareServer(URL, tmp_path).images_by_can_id([12])["firmware"]
    assert by_id[12]["filename"] == MOTOR_Y


def test_download_is_verified_and_reused_from_cache(server, tmp_path):
    fw = FirmwareServer(URL, tmp_path)
    assert fw.download(MOTOR_Y).read_bytes() == IMAGE
    assert fw.download(MOTOR_Y) is not None
    assert server.downloads == [MOTOR_Y]  # second time: cached copy matched version.json
    server.files[LED] = IMAGE[:-1] + b"\x01"  # served bytes no longer match version.json
    assert fw.download(LED) is None
    assert not (tmp_path / LED).exists()     # never flash a corrupted image


def test_image_choice(server, tmp_path):
    fw = FirmwareServer(URL, tmp_path)
    assert fw.can_image(12) == MOTOR_Y
    assert fw.can_image(13) is None            # motZ is not on this server
    server.files["id_12_custom.bin"] = IMAGE
    assert fw.can_image(12) == "id_12_custom.bin"
    assert fw.master_image() == MASTER         # the CANopen master before the old HAT names


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(server_module.requests, "get", fake.get)
    return fake


def test_github_release_listing_skips_drafts_and_web_flasher_images(github, tmp_path):
    releases = FirmwareServer(URL, tmp_path).releases()["releases"]
    assert [(r["tag"], r["image_count"]) for r in releases] == [("v2026.01.19-3", 0),
                                                                (RELEASE_TAG, 3)]
    fw = FirmwareServer(URL, tmp_path)
    refused = fw.set_release("v2026.01.19-3")  # web-flasher images only
    assert refused["status"] == "error" and "web-flasher" in refused["message"]
    assert fw.source()["source"] == "local"   # a refused release changes nothing


def test_github_latest_is_the_newest_release_with_images(github, tmp_path):
    fw = FirmwareServer(URL, tmp_path)
    result = fw.set_release("latest")
    assert result["status"] == "success" and result["release_tag"] == RELEASE_TAG
    assert fw.source() == {"source": "github", "firmware_server_url": URL,
                           "github_repo": REPO, "github_release": "latest"}
    files = fw.files()
    assert files["server_version"] == RELEASE_TAG and files["firmware_server"].endswith(RELEASE_TAG)
    motor = next(f for f in files["files"] if f["filename"] == MOTOR_Y)
    assert motor["version"] == RELEASE_TAG
    assert motor["url"].startswith(f"https://github.com/{REPO}/releases/download/{RELEASE_TAG}/")
    assert fw.set_url(URL)["status"] == "error" and fw.source()["source"] == "github"


def test_github_download_is_verified_and_api_answers_are_cached(github, tmp_path):
    fw = FirmwareServer(URL, tmp_path, release=RELEASE_TAG)
    assert fw.download(MOTOR_Y).read_bytes() == IMAGE
    assert fw.download(MOTOR_Y) is not None and github.downloads == [MOTOR_Y]  # cached
    assert fw.download(LED) is not None        # no digest: the size is still checked
    github.files[LED] = IMAGE + b"\x00"
    assert fw.download(LED) is None
    assert github.api_calls == 1               # one release read for all of it


def test_github_rate_limit_is_reported(github, tmp_path):
    github.rate_limited = True
    fw = FirmwareServer(URL, tmp_path)
    assert "rate limit" in fw.releases()["message"]
    assert "rate limit" in fw.set_release(RELEASE_TAG)["message"]
    assert fw.manifest() == {}                 # the local server is unchanged (and absent)


def test_update_check_against_a_github_release(github, tmp_path):
    net, _, _ = network(tmp_path, scan_result(node(12, "motor", RELEASE_TAG, MOTOR_Y),
                                              node(30, "led")))
    net.server.set_release(RELEASE_TAG)
    check = net.updater.check()
    devices = {d["canId"]: d for d in check["devices"]}
    assert check["server_reachable"] and check["server_version"] == RELEASE_TAG
    assert devices[12]["update_status"] == "up_to_date"
    assert devices[30]["update_status"] == "update_available"


# ── CAN OTA ─────────────────────────────────────────────────────────────────

def test_failed_attempt_then_success_is_not_an_error(server, tmp_path, monkeypatch):
    net, client, emitted = network(tmp_path, scan_result(node(12, "motor", NEW, MOTOR_Y)),
                                   outcomes=(False, True))
    monkeypatch.setattr(net.bus, "wait_for_version", lambda *a, **k: (True, NEW))
    result = net.ota.start(12)
    statuses = [e["status"] for e in emitted]
    assert result["status"] == "success"
    assert "error" not in statuses
    assert {"attempt_failed", "retrying", "verifying"} <= set(statuses)
    assert statuses[-1] == "success"


def test_flashed_but_old_version_is_an_error(server, tmp_path, monkeypatch):
    net, _, emitted = network(tmp_path)
    monkeypatch.setattr(net.bus, "wait_for_version", lambda *a, **k: (False, OLD))
    result = net.ota.start(12)
    assert result["status"] == "error" and "reports" in result["message"]
    assert [e["status"] for e in emitted].count("error") == 1


def test_wait_for_version_ignores_the_old_version_until_reboot(tmp_path):
    answers = [scan_result(node(12, "motor", OLD)), scan_result(node(12, "motor", reachable=False)),
               scan_result(node(12, "motor", NEW, MOTOR_Y))]
    net, client, _ = network(tmp_path, *answers)
    assert net.bus.wait_for_version(12, NEW, settle=0) == (True, NEW)


def test_one_writer_on_the_serial_port(server, tmp_path):
    net, _, _ = network(tmp_path)
    net.guard.usb.acquire()
    assert net.ota.start(12)["status"] == "busy"
    net.guard.usb.release()
    net.guard.can.acquire()
    assert net.usb.flash()["status"] == "busy"
    assert net.ota.start_many([12])["status"] == "busy"


def test_merged_image_with_wrong_boot_address_is_rejected(tmp_path):
    net, _, _ = network(tmp_path)
    bad = tmp_path / "x_merged.bin"
    bad.write_bytes(b"\xff" * 0x1000 + b"\xe9\x00\x02\x20")
    assert not net.usb.validate(bad, is_merged=True, chip="esp32s3")["valid"]
    # 0x1000 is the classic ESP32's boot address
    assert net.usb.validate(bad, is_merged=True, chip="esp32")["valid"]


# ── check and update ────────────────────────────────────────────────────────

def test_check_prefers_the_reported_image(server, tmp_path):
    net, _, _ = network(tmp_path, scan_result(node(14, "motor", image=MOTOR_Y), node(30, "led"),
                                              node(20, "laser", reachable=False)))
    devices = {d["canId"]: d for d in net.updater.check()["devices"]}
    assert devices[14]["filename"] == MOTOR_Y and devices[14]["image_source"] == "reported"
    assert devices[30]["filename"] == LED and devices[30]["image_source"] == "mapping"
    assert devices[20]["update_status"] == "unreachable"
    assert devices[1]["filename"] == MASTER and devices[1]["connection"] == "usb"


def test_a_master_whose_firmware_does_not_fit_is_listed(server, tmp_path):
    usb = {"connected": False, "pindef": "UC2_canopen_master", "isMaster": True, "fwVersion": OLD,
           "canId": 1, "mac": "aa:bb"}
    net, client, _ = network(tmp_path, usb=usb)
    client.can = None                       # there is no connection to scan its bus with
    [master] = net.updater.check()["devices"]
    assert master["filename"] == MASTER and master["update_status"] == "update_available"
    assert master["connection"] == "usb" and master["mac"] == "aa:bb"


def test_standalone_board_is_not_can_scanned(server, tmp_path):
    usb = {"connected": True, "pindef": "UC2_3", "isMaster": False, "fwVersion": OLD}
    net, client, _ = network(tmp_path, usb=usb)
    client.can = None  # a scan would fail loudly
    [board] = net.updater.check()["devices"]
    assert board["filename"] == "esp32_UC2_3_release.bin"


def test_update_refusals(server, tmp_path):
    net, _, _ = network(tmp_path, scan_result(node(12, "motor"),
                                              node(20, "laser", reachable=False)))
    assert "CAN node 20 is not on the bus." in net.updater.start(can_ids=[12, 20])["reasons"]
    net.updater.hooks.blockers = lambda: ["An experiment is running."]
    assert net.updater.start()["reasons"] == ["An experiment is running."]
    server.down = True
    net.updater.hooks.blockers = list
    assert "not reachable" in net.updater.start(can_ids=[12])["reasons"][0]
    assert not net.guard.can.locked()


def test_without_version_json_boards_are_chosen_by_hand_and_not_verified(server, tmp_path,
                                                                        monkeypatch):
    server.manifest = None  # an older firmware server: only the file listing
    net, _, _ = network(tmp_path, scan_result(node(12, "motor"), node(13, "motor")))
    devices = {d["canId"]: d for d in net.updater.check()["devices"]}
    assert devices[12]["update_status"] == "unknown"      # image there, no version to compare
    assert devices[13]["update_status"] == "no_firmware"  # motZ is not on the server
    assert net.updater.start()["reasons"] == ["Nothing to update."]  # nothing preselected
    monkeypatch.setattr(net.ota, "upload", lambda can_id, filename, expected_version, cancel: (
        {"status": "success", "message": f"expected {expected_version}"}))
    monkeypatch.setattr(net.usb, "run", lambda **kw: {"status": "success"})
    _, state = run(net, can_ids=[12], include_master=True)
    assert state["state"] == "success"
    assert state["steps"][0]["message"] == "expected None"  # the OTA cannot verify
    assert "not verified" in state["steps"][1]["message"]


def run(net, **kwargs):
    started = net.updater.start(**kwargs)
    if started["status"] == "started":
        net.updater.thread.join(timeout=5)
    return started, net.updater.state


def test_update_runs_nodes_then_master_last(server, tmp_path, monkeypatch):
    calls = []
    usb = {"connected": True, "pindef": "UC2_canopen_master", "isMaster": True, "fwVersion": OLD,
           "fwImage": MASTER, "serialport": "/dev/ttyUSB0"}
    hooks = UpdateHooks(usb_info=lambda: usb, before_update=lambda: calls.append("lasers off"),
                        motor_restarted=lambda: calls.append("homing"))
    net, _, _ = network(tmp_path, scan_result(node(12, "motor", image=MOTOR_Y),
                                              node(30, "led", NEW, LED)), hooks=hooks)
    monkeypatch.setattr(net.ota, "upload", lambda can_id, filename, expected_version, cancel: (
        calls.append((can_id, filename)) or {"status": "success", "message": "ok"}))

    def usb_run(**kw):
        calls.append(("usb", kw["firmware_filename"], kw["port"]))
        usb["fwVersion"] = NEW
        return {"status": "success"}
    monkeypatch.setattr(net.usb, "run", usb_run)

    started, state = run(net, include_master=True)

    assert started["status"] == "started"
    # the LED is up to date, so: lasers off, node 12, homing, then the master
    assert calls == ["lasers off", (12, MOTOR_Y), "homing", ("usb", MASTER, "/dev/ttyUSB0")]
    assert state["state"] == "success" and state["homing_required"]
    assert [s["status"] for s in state["steps"]] == ["done", "done"]
    assert not net.guard.can.locked() and not net.guard.usb.locked()


def test_update_stops_at_the_first_failure(server, tmp_path, monkeypatch):
    net, _, _ = network(tmp_path, scan_result(node(12, "motor", image=MOTOR_Y), node(30, "led")))
    monkeypatch.setattr(net.ota, "upload", lambda *a, **k: {"status": "error", "message": "boom"})
    monkeypatch.setattr(net.usb, "run", lambda **kw: pytest.fail("master flashed after a failure"))
    _, state = run(net, include_master=True)
    assert state["state"] == "failed"
    assert [s["status"] for s in state["steps"]] == ["failed", "skipped", "skipped"]
    assert not state["homing_required"] and not net.guard.can.locked()


def test_master_counts_as_done_only_with_the_new_version(server, tmp_path, monkeypatch):
    net, _, _ = network(tmp_path)
    monkeypatch.setattr(net.usb, "run", lambda **kw: {"status": "success"})
    _, state = run(net, can_ids=[], include_master=True)
    assert state["state"] == "failed" and "reports" in state["steps"][0]["message"]


def image(name, protocol):
    """An app image as uc2-esp32 builds it: its name and its protocol at 0x120."""
    return bytes(0x120) + name.encode().ljust(63, b"\0") + bytes([protocol]) + bytes(500)


def test_image_protocol():
    assert image_protocol(image(MASTER, 3)) == 3
    assert image_protocol(image(MASTER, 0)) is None     # built before this byte
    assert image_protocol(IMAGE) is None and image_protocol(bytes(1000)) is None


@pytest.fixture
def old_stand(server, tmp_path, monkeypatch):
    """(net, usb, bus, flashed): a master and two nodes with an old firmware, a third that fits, and a
    server whose images fit. The bus can only be scanned once the master fits."""
    server.__init__({name: image(name, 3) for name in (MASTER, MOTOR_Y, LED)})
    usb = {"connected": False, "pindef": "UC2_canopen_master", "isMaster": True, "fwVersion": OLD,
           "canId": 1, "serialport": "/dev/ttyUSB0", "protocol": 1}
    bus = {12: dict(node(12, "motor"), uc2=1), 30: dict(node(30, "led"), uc2=1), 14: dict(node(14, "motor"), uc2=3),
           20: dict(node(20, "laser", reachable=False), uc2=0)}
    net = CanNetwork(lambda: SimpleNamespace(can=can if usb["protocol"] == 3 else None), URL, tmp_path, Link(),
                     UpdateHooks(usb_info=lambda: usb), logger=logging.getLogger("test"), protocol=3)
    can = SimpleNamespace(scan=lambda timeout, probe_range=False: scan_result(*bus.values()))
    flashed = []

    def usb_run(**kw):
        flashed.append(kw["firmware_filename"])
        usb.update(fwVersion=NEW, protocol=3)
        return {"status": "success"}

    def upload(can_id, filename, expected_version, cancel):
        flashed.append(can_id)
        bus[can_id].update(fwVersion=NEW, uc2=3)
        return {"status": "success", "message": "ok"}
    monkeypatch.setattr(net.usb, "run", usb_run)
    monkeypatch.setattr(net.ota, "upload", upload)
    return net, usb, bus, flashed


def test_boards_that_do_not_fit_are_updated_the_master_first(old_stand):
    net, usb, bus, flashed = old_stand
    [master] = net.updater.check()["devices"]
    assert master["update_status"] == "misfit"
    _, state = run(net, only_misfits=True)
    assert state["state"] == "success", state
    assert flashed == [MASTER, 12, 30]          # node 14 fits, although its version is old; 20 is not there
    assert [step["status"] for step in state["steps"]] == ["done"] * 3 and state["homing_required"]
    assert net.updater.start(only_misfits=True)["reasons"] == ["Nothing to update."]
    bus[30]["uc2"] = 1                          # one board exchanged for an old one
    assert run(net)[1]["state"] == "success" and flashed[3:] == [30]    # also when somebody starts it by hand


def test_a_board_with_a_debug_image_gets_the_release_image(old_stand):
    net, _, bus, flashed = old_stand
    bus[30]["fwImage"] = LED.replace("_release", "_debug")
    _, state = run(net, only_misfits=True)
    assert state["state"] == "success" and flashed == [MASTER, 12, 30], state
    assert state["steps"][2]["filename"] == LED


def test_images_that_do_not_fit_are_not_flashed(old_stand, server):
    net, usb, _, flashed = old_stand
    server.__init__({name: image(name, 0) for name in (MASTER, MOTOR_Y, LED)})
    for how in ({"only_misfits": True}, {"include_master": True}):
        _, state = run(net, **how)
        assert state["state"] == "failed" and "does not fit" in state["message"], state
        assert URL in state["message"] and state["steps"][0]["status"] == "skipped"
    server.files.pop(MASTER), server.manifest["files"].pop(MASTER)
    assert "No image" in net.updater.start(only_misfits=True)["reasons"][0]
    assert flashed == [] and not net.guard.can.locked()


def test_a_board_newer_than_the_program_is_left_alone(old_stand):
    net, usb, _, flashed = old_stand
    usb["protocol"] = 4
    assert "Update the program" in net.updater.start(only_misfits=True)["reasons"][0]
    assert flashed == []


def test_bus_module_has_no_imswitch_dependency():
    import ast
    import inspect
    from imswitch.imcontrol.model import canbus
    for module in (bus_module, server_module, canbus.ota, canbus.usb, canbus.updater,
                   canbus.images, canbus.guard, canbus.network):
        imports = [n for n in ast.walk(ast.parse(inspect.getsource(module)))
                   if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [a.name for n in imports for a in n.names] + [n.module or "" for n in imports
                                                               if isinstance(n, ast.ImportFrom)]
        assert not any(name.startswith("imswitch") for name in names), module.__name__
