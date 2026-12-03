"""The SiLA server in-process against a fake stage: contract, constraints, reservation, lock.

Covers review findings M1 (lock), M5 (moves observable, exclusive), M6 (StopAll), M7
(execution lifetime) and the DP3 constraint refresh.
"""
import asyncio

import pytest

pytest.importorskip("sila")

from imswitch.imcontrol._test.unit.sila2_fakes import FakeMaster, ServerThread  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.io.config import load_policy  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.server.app import (  # noqa: E402
    build_features, refresh_travel_constraints)
from imswitch.imcontrol.controller.controllers.sila2.server.context import (  # noqa: E402
    ServerContext)
from imswitch.imcontrol.model.SetupInfo import SiLA2Info  # noqa: E402

ONLY = ["DeviceInformationProvider", "InstrumentController", "StageController",
        "SimulationController", "CancelController"]
STAGE = "com.openuc2/microscopy.stage/StageController/v1"


def make(move_time=0.0, **policy):
    master = FakeMaster(move_time)
    ctx = ServerContext(master, load_policy(SiLA2Info(**policy), virtual_stage=True))
    features = build_features(ctx, only=ONLY)
    return master, ctx, features


async def _client(port):
    """A client that, like the SiLA Browser, sends no lock identifier unless told to (the
    unitelabs client itself always sends the metadata a server declares)."""
    from sila.client import Client, ClientConfig
    client = Client(ClientConfig(hostname="127.0.0.1", port=port, tls=False))
    await client.__aenter__()
    feat(client, "LockController").metadata["LockIdentifier"].affects = []
    return client


def feat(client, name):
    return next(v for k, v in client.features.items() if f"/{name}/" in k)


async def _run(execution, timeout=10):
    for _ in range(int(timeout / 0.02)):
        if execution.done:
            break
        await asyncio.sleep(0.02)
    return await execution.get_responses()


def run(coro):
    return asyncio.run(coro)


def test_every_element_has_a_handler_and_the_lock_is_last():
    _, ctx, features = make()
    assert list(features)[-1] == "LockController"
    affects = features["LockController"].metadata["LockIdentifier"].affects
    assert f"{STAGE}/Command/MoveTo" in affects
    assert f"{STAGE}/Command/Stop" not in affects


def test_startup_constraints_follow_the_setup():
    master, ctx, features = make()
    x = features["StageController"].commands["MoveTo"].parameters["X"].data_type
    lo, hi = (c.value.value for c in x.constraints[:2])
    # device frame: the fake stage's limits 0..50000
    assert (lo, hi) == (0.0, 50000.0)


def test_move_constraint_validation_and_device_frame():
    master, ctx, features = make()

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            stage = feat(c, "StageController")
            with pytest.raises(Exception) as e:
                await stage.commands["MoveTo"].execute(
                    parameters={"X": 60000.0, "Y": 0.0, "RetractFocus": False})
            assert type(e.value).__name__ == "ValidationError", str(e.value)
            r = await _run(await stage.commands["MoveTo"].execute(
                parameters={"X": 1100.0, "Y": 200.0, "RetractFocus": False}))
            assert r["Position"]["X"] == 1100.0          # device frame
            assert master.stage.getPosition()["X"] == 1000.0   # user = device - offset 100
            await c.__aexit__(None, None, None)
    run(go())


def test_second_motion_command_is_busy_at_initiation():
    master, ctx, features = make(move_time=1.0)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            stage = feat(c, "StageController")
            first = await stage.commands["MoveTo"].execute(
                parameters={"X": 2000.0, "Y": 0.0, "RetractFocus": False})
            await asyncio.sleep(0.1)
            with pytest.raises(Exception) as e:
                await stage.commands["MoveTo"].execute(
                    parameters={"X": 3000.0, "Y": 0.0, "RetractFocus": False})
            assert type(e.value).__name__ == "InstrumentBusy"
            await _run(first)
            assert ctx.motion.holder() is None                     # released
            await c.__aexit__(None, None, None)
    run(go())


def test_parameter_refusal_does_not_leak_the_reservation():
    master, ctx, features = make()

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            stage = feat(c, "StageController")
            with pytest.raises(Exception):   # no stored focus for slot 2 ... use far Z
                await stage.commands["MoveFocusTo"].execute(parameters={"Z": 2400.0})
            assert ctx.motion.holder() is None
            await c.__aexit__(None, None, None)
    run(go())


def test_stop_ends_a_move_with_command_stopped_and_stop_all_reports():
    master, ctx, features = make(move_time=2.0)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            stage, inst = feat(c, "StageController"), feat(c, "InstrumentController")
            ex = await stage.commands["MoveTo"].execute(
                parameters={"X": 9000.0, "Y": 0.0, "RetractFocus": False})
            await asyncio.sleep(0.2)
            report = (await inst.commands["StopAll"].execute(parameters={}))["Report"]
            subsystems = {r["Subsystem"]: r["Outcome"] for r in report}
            assert subsystems["sila commands"] == "stopped"
            assert subsystems["illumination"] == "stopped"
            with pytest.raises(Exception) as e:
                await _run(ex)
            assert type(e.value).__name__ == "CommandStopped"
            assert (await stage.commands["Stop"].execute(parameters={}))["WasMoving"] is False
            await c.__aexit__(None, None, None)
    run(go())


def test_lock_optional_while_unlocked_enforced_while_locked():
    master, ctx, features = make()

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            stage = feat(c, "StageController")
            lock = feat(c, "LockController")
            move = {"X": 1000.0, "Y": 0.0, "RetractFocus": False}
            await _run(await stage.commands["MoveTo"].execute(parameters=move))   # no lock: ok
            await lock.commands["LockServer"].execute(
                parameters={"LockIdentifier": "wc", "Timeout": 60})
            with pytest.raises(Exception):   # locked, no identifier
                await stage.commands["MoveTo"].execute(parameters=move)
            wrong = await lock.metadata["LockIdentifier"].from_native(c, "intruder")
            with pytest.raises(Exception):
                await stage.commands["MoveTo"].execute(parameters=move, metadata=[wrong])
            right = await lock.metadata["LockIdentifier"].from_native(c, "wc")
            await _run(await stage.commands["MoveTo"].execute(parameters=move, metadata=[right]))
            # stops stay open to everybody
            await stage.commands["Stop"].execute(parameters={})
            assert ctx.lock.locked and ctx.lock.remaining() > 50
            await lock.commands["UnlockServer"].execute(parameters={"LockIdentifier": "wc"})
            await c.__aexit__(None, None, None)
    run(go())


def test_travel_refresh_replaces_bounds_on_every_copy():
    master, ctx, features = make()
    before = ctx.constraint_revision
    master.stage.setTravelLimits("X", 10.0, 30000.0, True)
    assert refresh_travel_constraints(ctx, timeout=1)
    assert ctx.constraint_revision == before + 1
    assert refresh_travel_constraints(ctx, timeout=1)       # idempotent
    for constrained in ctx.registry.entries["travel.X"]:
        mins = [c for c in constrained.constraints if type(c).__name__ == "MinimalInclusive"]
        maxs = [c for c in constrained.constraints if type(c).__name__ == "MaximalInclusive"]
        assert len(mins) == 1 and len(maxs) == 1
        assert (mins[0].value.value, maxs[0].value.value) == (10.0, 30000.0)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            svc = feat(c, "SiLAService")
            xml = (await svc.commands["GetFeatureDefinition"].execute(
                parameters={"FeatureIdentifier": STAGE}))["FeatureDefinition"]
            assert "<MaximalInclusive>30000</MaximalInclusive>" in xml.replace(".0<", "<")
            stage = feat(c, "StageController")
            with pytest.raises(Exception) as e:   # decoder uses the new bound
                await stage.commands["MoveTo"].execute(
                    parameters={"X": 40000.0, "Y": 0.0, "RetractFocus": False})
            assert type(e.value).__name__ == "ValidationError"
            await c.__aexit__(None, None, None)
    run(go())


def test_observable_commands_keep_their_result_long():
    _, ctx, features = make()
    lifetime = features["StageController"].commands["MoveTo"].lifetime
    assert lifetime.total_seconds() == ctx.policy.execution_lifetime > 3600


def test_simulation_mode_is_fixed_by_the_setup():
    master, ctx, features = make()

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            sim = feat(c, "SimulationController")
            # the fake devices are no "Virtual*" classes: a real-mode setup
            assert await sim.properties["SimulationMode"].read() is False
            await sim.commands["StartRealMode"].execute(parameters={})
            with pytest.raises(Exception) as e:
                await sim.commands["StartSimulationMode"].execute(parameters={})
            assert type(e.value).__name__ == "StartSimulationModeFailed"
            await c.__aexit__(None, None, None)
    run(go())
