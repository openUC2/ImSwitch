"""SiLa2Manager configuration: UUID, discovery, cloud endpoint (no server started)."""
import pytest

pytest.importorskip("unitelabs.cdk")

from imswitch.imcontrol.model.SetupInfo import SiLA2Info  # noqa: E402
from imswitch.imcontrol.model.managers.SiLa2Manager import SiLa2Manager  # noqa: E402


def test_uuid_is_stable_per_port_and_overridable():
    a, b = SiLa2Manager(SiLA2Info(serverPort=50052)), SiLa2Manager(SiLA2Info(serverPort=50052))
    assert a.server_uuid == b.server_uuid
    assert SiLa2Manager(SiLA2Info(serverPort=50053)).server_uuid != a.server_uuid
    fixed = "11111111-2222-4333-8444-555555555555"
    assert SiLa2Manager(SiLA2Info(serverUUID=fixed)).server_uuid == fixed


def test_connector_config():
    manager = SiLa2Manager(SiLA2Info(discovery=False))
    config = manager._connector_config()
    assert config.discovery is None
    assert not config.cloud_servers.enabled
    manager = SiLa2Manager(SiLA2Info(cloudEndpoint="abc.unitelabs.io"))
    config = manager._connector_config()
    assert config.cloud_servers.enabled
    assert config.cloud_servers.endpoints[0].hostname == "abc.unitelabs.io"
    assert config.sila_server.uuid == manager.server_uuid
    # A URL (the tenant's web address) never connects as a gRPC target: host and port only.
    config = SiLa2Manager(SiLA2Info(cloudEndpoint="https://abc.unitelabs.io/"))._connector_config()
    endpoint = config.cloud_servers.endpoints[0]
    assert (endpoint.hostname, endpoint.port) == ("abc.unitelabs.io", 443)


@pytest.mark.parametrize("endpoint, target", [
    ("abc.unitelabs.io", ("abc.unitelabs.io", 443)),
    (" abc.unitelabs.io:8443 ", ("abc.unitelabs.io", 8443)),
    ("https://abc.unitelabs.io/", ("abc.unitelabs.io", 443)),
    ("grpcs://abc.unitelabs.io:50000/x", ("abc.unitelabs.io", 50000)),
])
def test_cloud_target(endpoint, target):
    from imswitch.imcontrol.model.managers.SiLa2Manager import cloud_target
    assert cloud_target(endpoint, 443) == target


def test_discovery_announces_network_addresses():
    """Without interfaces the library announced 127.0.0.1, and GroundControl on another
    computer connected to itself; every interface now announces its own address."""
    from imswitch.imcontrol.model.managers.SiLa2Manager import lan_addresses
    config = SiLa2Manager(SiLA2Info())._connector_config().discovery
    assert config.network_interfaces == lan_addresses()
    assert not any(a.startswith("127.") for a in config.network_interfaces)


def test_disabled_without_setup_block():
    manager = SiLa2Manager(None)
    assert not manager.is_enabled()
    assert manager.get_config() == {"enabled": False}
    manager.start_server()  # no-op
    assert not manager.is_running()


def test_workcell_lock_http_rule():
    from imswitch.imcontrol.model import workcell_lock as wl
    api = "/imswitch/api/PositionerController/"
    wl.set_lock_state(lambda: "SiLA client lock")
    try:
        assert wl.http_refusal(api + "movePositioner")                      # moves: refused
        assert wl.http_refusal("/imswitch/api/LaserController/setLaserValue")
        for open_path in (api + "getPositionerPositions", api + "stopAllAxes",
                          "/imswitch/api/SiLa2Controller/releaseWorkcellLock",
                          "/imswitch/api/FileManager/upload", "/imswitch/ui/index.html"):
            assert wl.http_refusal(open_path) == "", open_path
        token = wl.sila_call.set(True)   # a call made on the workcell's behalf
        assert wl.http_refusal(api + "movePositioner") == ""
        wl.sila_call.reset(token)
        wl.set_lock_state(lambda: "")
        assert wl.http_refusal(api + "movePositioner") == ""
    finally:
        wl.set_lock_state(None)



def test_settings_panel_values_are_checked_and_named():
    from fastapi import HTTPException
    from imswitch.imcontrol.controller.controllers.SiLa2Controller import (
        SiLA2SettingsRequest, _checked_settings)
    info = SiLA2Info()
    ok = _checked_settings(SiLA2SettingsRequest(
        serverName=" FRAME 12 ", serverPort=50060, serverUUID="",
        cloudEndpoint="https://abc.unitelabs.io/"), info)
    assert ok == {"serverName": "FRAME 12", "serverPort": 50060, "serverUUID": None,
                  "cloudEndpoint": "abc.unitelabs.io"}
    cleared = _checked_settings(SiLA2SettingsRequest(cloudEndpoint=""), info)
    assert cleared == {"cloudEndpoint": None}
    for bad, key in ((dict(serverPort=70000), "serverPort"), (dict(serverUUID="x"), "serverUUID"),
                     (dict(serverName=" "), "serverName"), (dict(tls=True), "tls"),
                     (dict(cloudEndpoint="a b"), "cloudEndpoint")):
        with pytest.raises(HTTPException) as e:
            _checked_settings(SiLA2SettingsRequest(**bad), info)
        assert e.value.status_code == 422 and e.value.detail.startswith(f"sila2.{key}")


def test_the_server_runs_only_when_listed_and_enabled():
    assert not SiLa2Manager(SiLA2Info(), listed=False).is_enabled()
    assert not SiLa2Manager(SiLA2Info(enabled=False), listed=True).is_enabled()
    assert not SiLa2Manager(None, listed=True).is_enabled()
    m = SiLa2Manager(SiLA2Info(), listed=True)
    assert m.is_enabled()
    m.set_info(SiLA2Info(), listed=False)
    assert not m.is_enabled()
