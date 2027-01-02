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


MORE = ONLY + ["ObjectiveController", "IlluminationController", "PlateController",
               "TeachingService", "HandoverController", "LabwareTransferSiteController",
               "CameraController", "AutofocusController"]
HP = {"Position": "Stage", "SubPosition": 1}


def make_more(tmp_path):
    master = FakeMaster()
    ctx = ServerContext(master, load_policy(SiLA2Info(), virtual_stage=True),
                        config_dir=str(tmp_path))
    return master, ctx, build_features(ctx, only=MORE)


def test_handover_sequence_blocks_motion_and_moves_z_first(tmp_path):
    master, ctx, features = make_more(tmp_path)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            lts, stage = feat(c, "LabwareTransferSiteController"), feat(c, "StageController")
            await _run(await lts.commands["PrepareForInput"].execute(parameters={
                "HandoverPosition": HP, "InternalPosition": 1, "LabwareType": "plate",
                "LabwareUniqueID": "P1"}))
            # Z away first (device -3000 = safe), then XY, then Z to the loading height
            assert [m[0] for m in master.stage.moves] == ["Z", "XY", "Z"]
            assert master.stage.moves[0][1] == (-3000.0,)
            assert ctx.handover.state == "ready for input"
            with pytest.raises(Exception) as e:
                await stage.commands["MoveTo"].execute(
                    parameters={"X": 1000.0, "Y": 0.0, "RetractFocus": False})
            assert type(e.value).__name__ == "HandoverInProgress"
            await _run(await lts.commands["LabwareDelivered"].execute(
                parameters={"HandoverPosition": HP}))
            assert ctx.handover.state == "idle" and ctx.handover.labware["LabwareUniqueId"] == "P1"
            with pytest.raises(Exception) as e:   # plate still on the stage
                await lts.commands["PrepareForInput"].execute(parameters={
                    "HandoverPosition": HP, "InternalPosition": 1, "LabwareType": "plate",
                    "LabwareUniqueID": "P2"})
            assert type(e.value).__name__ == "InvalidCommandSequence"
            assert "stage occupied" in str(e.value)
            assert ctx.handover.last_error["Reason"] == "stage occupied"
            await c.__aexit__(None, None, None)
    run(go())


def test_open_handover_comes_back_as_recovery(tmp_path):
    master, ctx, _ = make_more(tmp_path)
    ctx.handover.set("ready for output")
    again = ServerContext(master, ctx.policy, config_dir=str(tmp_path))
    assert again.handover.state == "recovery required"


def test_illumination_cap_and_switch_off(tmp_path):
    master, ctx, features = make_more(tmp_path)
    ctx.policy.max_intensity_percent["LED"] = 50.0

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            ill = feat(c, "IlluminationController")
            with pytest.raises(Exception) as e:
                await ill.commands["SetIllumination"].execute(
                    parameters={"Source": "LED", "Intensity": 80.0, "MaximumOnTime": 5.0})
            assert type(e.value).__name__ == "ValidationError"
            r = await ill.commands["SetIllumination"].execute(
                parameters={"Source": "LED", "Intensity": 40.0, "MaximumOnTime": 0.3})
            assert master.lasersManager["LED"].enabled
            assert master.lasersManager["LED"].power == pytest.approx(0.4 * 1023)
            assert r["OffAt"] is not None
            await asyncio.sleep(0.6)
            assert not master.lasersManager["LED"].enabled   # timer switched it off
            report = (await ill.commands["SwitchOffAll"].execute(parameters={}))["Report"]
            assert report == [{"Source": "LED", "Off": True, "Message": ""}]
            await c.__aexit__(None, None, None)
    run(go())


def test_focus_correction_needs_both_foci_taught(tmp_path):
    master, ctx, features = make_more(tmp_path)

    async def go():
        with ServerThread(features) as s:
            c = await _client(s.port)
            obj = feat(c, "ObjectiveController")
            with pytest.raises(Exception) as e:
                await obj.commands["MoveToObjective"].execute(
                    parameters={"Objective": "20x", "FocusCorrection": True})
            assert type(e.value).__name__ == "ObjectiveFocusNotTaught"
            assert ctx.motion.holder() is None
            r = await _run(await obj.commands["MoveToObjective"].execute(
                parameters={"Objective": "20x", "FocusCorrection": False}))
            assert r["Slot"] == 2 and r["FocusCorrected"] is False
            assert master.stage.getPosition()["Z"] == -3000.0     # left at the safe Z
            await c.__aexit__(None, None, None)
    run(go())


def test_a_frame_calibration_reaches_the_sila_constraints():
    """The FRAME calibration sets travel limits and the Z direction on the stage
    (setTravelLimits, setZTowardSample -> sigTravelLimitsChanged); SiLa2Controller's handler
    updates the validators at once and replaces the served bounds."""
    import time
    from imswitch.imcontrol.controller.controllers.SiLa2Controller import SiLa2Controller
    master, ctx, features = make()
    before = ctx.constraint_revision
    controller = object.__new__(SiLa2Controller)
    controller._ctx, controller._master = ctx, master
    master.stage.setTravelLimits("X", 100.0, 20000.0, True)
    master.stage.zTowardSign, master.stage.zTowardSampleKnown = 1, True
    controller._onTravelLimitsChanged({"axis": "Z"})
    assert ctx.policy.direction_measured
    deadline = time.monotonic() + 5
    while ctx.constraint_revision == before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ctx.constraint_revision == before + 1
    z = features["StageController"].commands["MoveFocusTo"].parameters["Z"].data_type
    x = features["StageController"].commands["MoveTo"].parameters["X"].data_type
    assert [c.value.value for c in z.constraints[:2]] == [-3000.0, 2500.0]
    assert [c.value.value for c in x.constraints[:2]] == [100.0, 20000.0]


def test_z_ends_at_the_limit_of_the_present_place():
    """The stage works out its Z limit for the place where it stands: SiLA asks for it before every
    Z move, and shows it. A real stage that has none takes no move towards the sample."""
    from imswitch.imcontrol.controller.controllers.sila2.io.errors import FocusGuardMissing, LimitReached
    from imswitch.imcontrol.controller.controllers.sila2.server.features import safety
    master, ctx, _ = make()
    ceiling = ctx.impls["StageController"].focus_ceiling
    assert ceiling() == [] and ctx._guard_issues() == []
    ctx.policy.virtual_stage = False
    with pytest.raises(FocusGuardMissing, match="store the focus of the objectives"):
        safety.check_z(ctx, 10.0)
    safety.check_z(ctx, -10.0)                      # away from the sample
    assert "Z direction" in ctx._guard_issues()[0]["Message"]
    master.stage.limit = 800.0
    assert ceiling() == [800.0] and ctx._guard_issues() == []
    with pytest.raises(LimitReached, match="outside \\[-3000.0, 800.0\\] µm"):
        safety.check_z(ctx, 801.0)
