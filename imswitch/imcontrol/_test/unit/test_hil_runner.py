"""The runner of the Acceptance Test app, with a small fake HIL instead of a microscope."""
import builtins
import importlib.util
import time
from pathlib import Path

import pytest

IMCONTROL = Path(__file__).parents[2]
# From its file: importing imswitch.imcontrol.model would load every device driver.
spec = importlib.util.spec_from_file_location("hil_runner", IMCONTROL / "model" / "hil_runner.py")
hil_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hil_runner)

FAKE_MAIN = '''
import os, sys, time
from pathlib import Path
folder, test = Path(sys.argv[1]), sys.argv[2]
print("url", os.environ["IMSWITCH_URL"])
if test == "crashes":
    raise RuntimeError("died on the way")
if test in ("waits", "reads", "stage_homing"):
    try:
        time.sleep(60)
    except KeyboardInterrupt:
        print("put back")
(folder / "hil-report.pdf").write_bytes(b"%PDF")
(folder / "summary.md").write_text("done")
sys.exit(1 if test == "fails" else 0)
'''


@pytest.fixture
def made_safe():
    return []


@pytest.fixture
def runner(tmp_path, made_safe):
    hil = tmp_path / "hil"
    hil.mkdir()
    (hil / "__main__.py").write_text(FAKE_MAIN)
    (hil / "conftest.py").write_text('ORDER = ["waits", "passes"]')
    (hil / "test_passes.py").write_text('"""Reads\na value.\n\nOnly reads.\n"""')
    (hil / "test_waits.py").write_text('"""Moves.\n\nMOVES REAL HARDWARE (10 um).\n"""')
    (hil / "test_fails.py").write_text('"""Says nothing about the rig."""')
    (hil / "test_crashes.py").write_text('"""Crashes.\n\nOnly reads.\n"""')
    return hil_runner.HilRunner(lambda: made_safe.append(True), lambda: tmp_path / "reports", hil)


def wait_for(runner, check, seconds=20):
    deadline = time.monotonic() + seconds
    while not check(runner.status()):
        assert time.monotonic() < deadline, runner.status()
        time.sleep(0.05)
    return runner.status()


def finish(runner):
    return wait_for(runner, lambda status: status["state"] not in hil_runner.ACTIVE)


def test_tests_are_listed_in_order_with_what_they_do(runner):
    tests = hil_runner.list_tests(runner._hil_dir)
    assert [test["name"] for test in tests] == ["waits", "passes", "crashes", "fails"]
    assert tests[0]["effects"] == ["MOVES REAL HARDWARE (10 um)."]
    assert tests[1] == {"name": "passes", "checks": "Reads a value.", "effects": []}
    assert tests[3]["effects"] is None


def test_every_real_hardware_test_says_what_it_does():
    tests = hil_runner.list_tests()
    assert tests and [test["name"] for test in tests if test["effects"] is None] == []
    (calibration,) = [test for test in tests if test["name"] == "frame_calibration"]
    assert calibration["effects"][0].startswith("NEEDS the openUC2 pinhole slides")


@pytest.mark.parametrize("name, state, has_report, safe", [
    ("passes", "passed", True, []),
    ("fails", "failed", True, []),
    ("crashes", "could_not_run", False, []),  # read-only, even on a crash
])
def test_a_run_ends_with_its_result(runner, made_safe, name, state, has_report, safe):
    runner.start([name], "http://rig")
    status = finish(runner)
    assert (status["state"], status["hasReport"], made_safe) == (state, has_report, safe)
    assert status["log"][0] == "url http://rig"


def test_the_folder_of_a_run_holds_only_what_users_need(runner, tmp_path):
    assert runner.status()["reportsFolder"] == ""
    runner.start(["passes"], "http://rig")
    assert finish(runner)["reportsFolder"] == "/reports"
    (run,) = (tmp_path / "reports").iterdir()
    assert sorted(file.name for file in run.iterdir()) == [
        "log.txt", f"test-report_{run.name}.pdf"]
    assert runner.report().parent == run


def test_the_report_is_the_one_of_the_last_run(runner, tmp_path):
    def old_run(name):
        folder = tmp_path / "reports" / name
        folder.mkdir(parents=True)
        (folder / f"test-report_{name}.pdf").write_bytes(b"%PDF")
    old_run("2020-01-02_000000")
    old_run("2020-01-01_000000")
    # After a restart nothing is in memory: the newest on disk.
    assert runner.report().parent.name == "2020-01-02_000000"
    # A run without a report must not show an older one as its own.
    runner.start(["crashes"], "http://rig")
    assert not finish(runner)["hasReport"]


def test_stop_lets_the_tests_put_things_back(runner, made_safe):
    runner.start(["waits"], "http://rig")
    wait_for(runner, lambda status: status["log"])
    with pytest.raises(ValueError, match="already running"):
        runner.start(["passes"], "http://rig")
    assert runner.stop()
    status = finish(runner)
    assert status["state"] == "stopped" and "put back" in status["log"] and made_safe
    assert not runner.stop()


def test_stopping_a_read_only_run_leaves_other_devices_alone(runner, made_safe):
    (runner._hil_dir / "test_reads.py").write_text('"""Only reads."""')
    runner.start(["reads"], "http://rig")
    wait_for(runner, lambda status: status["log"])
    assert runner.stop()
    assert finish(runner)["state"] == "stopped"
    assert made_safe == []


def test_stop_cancels_server_homing_before_the_process_exits(runner):
    (runner._hil_dir / "test_stage_homing.py").write_text('"""MOVES REAL HARDWARE"""')
    runner.start(["stage_homing"], "http://rig")
    wait_for(runner, lambda s: s["log"])
    cancelled = []
    assert runner.stop(cancel_homing=lambda: cancelled.append(True))
    assert cancelled
    assert finish(runner)["state"] == "stopped"


@pytest.mark.parametrize("operation", ["open", "rename", "unlink"])
def test_file_errors_do_not_prevent_cleanup_or_the_next_run(
        runner, made_safe, monkeypatch, operation):
    owner = builtins if operation == "open" else Path
    original = getattr(owner, operation)

    def fail(path, *args, **kwargs):
        if Path(path).name in ("log.txt", "hil-report.pdf", "summary.md"):
            raise PermissionError("file in use")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, operation, fail)
        runner.start(["waits"], "http://rig")
        wait_for(runner, lambda s: "url http://rig" in s["log"])
        assert runner.stop()
        status = finish(runner)
        assert status["state"] == "stopped" and made_safe
        assert any("file in use" in line for line in status["log"])
    runner.start(["passes"], "http://rig")
    assert finish(runner)["state"] == "passed"


@pytest.mark.parametrize("line, shown", [
    (r"imswitch\imcontrol\_test\hil\test_a.py::test_x[Stage-X] PASSED [1/6]",
     "test_a.py::test_x[Stage-X] PASSED [1/6]"),
    ("SKIPPED [1] /opt/imswitch/imcontrol/_test/hil/test_a.py:81: no server",
     "SKIPPED [1] test_a.py:81: no server"),
    ("/opt/imswitch/imcontrol/_test/hil/hil_client.py:48: in post", "client.py:48: in post"),
    ("[hil] 1 failed, 5 passed", "1 failed, 5 passed"),
    ("E   assert False is True", "E   assert False is True"),
])
def test_the_app_shows_the_log_without_internal_names(line, shown):
    assert hil_runner.INTERNAL.sub("", line) == shown


@pytest.mark.parametrize("names", [[], ["nope"], ["passes", "--sync-firmware"]])
def test_only_known_tests_start(runner, names):
    """No name would run every test, and --sync-firmware would flash every board."""
    with pytest.raises(ValueError):
        runner.start(names, "http://rig")
    assert runner.status()["state"] == "idle"
