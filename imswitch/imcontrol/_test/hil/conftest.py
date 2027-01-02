"""What applies to every HIL test: the order they run in, and when they do not run at all.

Nothing here knows what a test checks.
"""
import os
from pathlib import Path

import pytest

import hil_client as client

# The order the test files run in. A test file that is not listed runs after these.
ORDER = [
    "board_link", "firmware_server",                 # 1. the boards and their firmware versions
    "camera_capture",                                # 2. the cameras
    "motor_axis_move",                               # 3. the motors: 10 µm steps,
    "motor_state", "motor_stop", "stage_scan",       #    what the board says of moves, Stops and scans,
    "motor_ends",                                    #    the end switch of X,
    "stage_homing",                                  #    homing, ending at the transport position,
    "z_limit", "lens_change",                        #    the lenses close to where the sample would be
    "lightsource", "ledmatrix",                      # 4. the lights, at the transport position
    "performance_mode", "focus_map",                 # 5. stage, light and camera together
    "frame_calibration",                             # 6. the calibration
]
# A test does not start when one of these failed before it.
# firmware_server is in no list: a board on another firmware version fails that test,
# but can still move and be calibrated.
# Only --sync-firmware stops every test, when flashing fails (__main__.py).
NEEDS = {
    "motor_state": ["motor_axis_move"],
    "motor_stop": ["motor_axis_move"],
    "stage_scan": ["motor_axis_move"],
    "motor_ends": ["motor_axis_move"],
    "stage_homing": ["motor_axis_move"],
    "z_limit": ["motor_axis_move", "stage_homing"],
    "lens_change": ["motor_axis_move", "stage_homing", "z_limit"],
    "performance_mode": ["camera_capture", "motor_axis_move", "stage_scan", "lightsource"],
    "focus_map": ["camera_capture", "motor_axis_move", "z_limit", "lens_change", "lightsource"],
    "frame_calibration": ["board_link", "camera_capture", "motor_axis_move", "stage_homing",
                          "z_limit", "lens_change", "lightsource", "ledmatrix"],
}
# These bring a lens past its focus: only when somebody said that nothing is there (--sample-out).
SAMPLE_OUT = ["z_limit", "lens_change"]
# These focus on a slide: only when somebody said that one is there, and in focus (--sample-in).
SAMPLE_IN = ["focus_map"]

_failed = []  # the names of the tests that failed so far in this run


def name_of(item_or_report):
    """ "board_link" for a test of test_board_link.py."""
    file = item_or_report.nodeid.split("::")[0]  # "test_board_link.py::test_uc2_board_connected"
    return Path(file).stem[len("test_"):]


def pytest_collection_modifyitems(items):
    """Put the tests in ORDER, and mark every HIL test ``hardware``.

    The mark lets ``pytest -m "not hardware"`` leave the suite out.
    """
    # The sort keeps the order of the tests inside a file.
    items.sort(key=lambda item: ORDER.index(name_of(item)) if name_of(item) in ORDER
               else len(ORDER))
    for item in items:
        if Path(__file__).parent in Path(item.fspath).parents:
            item.add_marker(pytest.mark.hardware)


def pytest_runtest_logreport(report):
    """Called with every test's result: remember the tests that failed."""
    if report.failed:
        _failed.append(name_of(report))


def pytest_runtest_setup(item):
    """Called before a test and its fixtures start: skip it when a test it needs failed, or when
    a sample may be in its way or missing."""
    failed = [name for name in NEEDS.get(name_of(item), []) if name in _failed]
    if failed:
        pytest.skip(f"not started, because {failed[0]} failed")
    if name_of(item) in SAMPLE_OUT and not os.environ.get("HIL_SAMPLE_OUT"):
        pytest.skip("it brings a lens past its focus: take the sample out and run it with --sample-out")
    if name_of(item) in SAMPLE_IN and not os.environ.get("HIL_SAMPLE_IN"):
        pytest.skip("it focuses on a slide: put one in that is in focus and run it with --sample-in")


@pytest.fixture(scope="session", autouse=True)
def imswitch_reachable():
    """Without a server the whole suite skips."""
    if not client.reachable():
        pytest.skip(f"ImSwitch not reachable at {client.IMSWITCH_URL}")


@pytest.fixture(scope="session")
def live(request):
    """``live("step 4/10 ...")`` prints a line at once, for a test that runs for minutes.

    pytest keeps what a test prints and shows it only when the test fails.
    This switches that off for the one line.
    """
    capture = request.config.pluginmanager.getplugin("capturemanager")
    reporter = request.config.pluginmanager.getplugin("terminalreporter")

    def show(text):
        with capture.global_and_fixture_disabled():
            reporter.ensure_newline()  # pytest has written the test's name without a line end
            reporter.write_line(text)
    return show
