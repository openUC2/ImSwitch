"""Run the hardware-in-the-loop (HIL) tests against a live ImSwitch and write a report.

    python -m imswitch.imcontrol._test.hil REPORT_DIR [TEST ...] [--sync-firmware]

    python -m imswitch.imcontrol._test.hil out                           # everything
    python -m imswitch.imcontrol._test.hil out board_link camera_capture # only these tests
    python -m imswitch.imcontrol._test.hil out --sync-firmware           # FLASHES every board first

TEST is the name of a test file without "test_" and ".py": board_link is test_board_link.py.
Without TEST every test runs, which MOVES THE STAGE AND SWITCHES LIGHT.
REPORT_DIR receives hil-report.pdf and summary.md;
both name the ImSwitch setup file (ImSwitchConfig/imcontrol_setups/<name>.json) the rig ran with.
Use a new folder for every run: only these two files are replaced,
a file a test saved there in an older run stays.

Exit code: 0 all passed, 1 a test failed, 2 the tests could not run.
The test rig (os-rpi) runs exactly this command inside the ImSwitch container.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))  # so the modules of this folder import as they do under pytest

import pytest  # noqa: E402
import requests  # noqa: E402

import firmware_sync  # noqa: E402
import hil_client as client  # noqa: E402
import hil_report  # noqa: E402

PASSED, FAILED, COULD_NOT_RUN = 0, 1, 2

READY_API_TIMEOUT = 180       # seconds ImSwitch may take to answer
READY_DETECTOR_TIMEOUT = 30  # seconds per camera, including live view startup


def can_snap(detector, for_acquisition, timeout):
    """Whether the camera gives a frame yet; right after a start its driver may still load."""
    try:
        if for_acquisition:
            return client.get("/RecordingController/snapNumpyToFastAPI", timeout=timeout, params={
                "detectorName": detector, "resizeFactor": 0.1}).status_code == 200
        # 400: no observation camera is connected.
        # Waiting does not change that, and the tests that need it skip.
        return client.post("/ExperimentController/snapOverviewImage", timeout=timeout, params={
            "slot_id": "1", "camera_name": "test_ready_check"}).status_code in (200, 400)
    except requests.RequestException:
        return False


def wait_for_imswitch():
    """Wait until ImSwitch answers and its setup can be read; the tests are collected from it."""
    assert client.wait_until(client.reachable, READY_API_TIMEOUT, interval=5), (
        f"ImSwitch did not answer at {client.IMSWITCH_URL} within {READY_API_TIMEOUT}s")
    client.setup()


def prepare_cameras():
    """Give the cameras time to start. Returns {camera: what went wrong}, empty when all run."""
    problems = {}
    for name, detector in client.setup()["detectors"].items():
        print(f"[hil] preparing {name} (timeout {READY_DETECTOR_TIMEOUT}s)", flush=True)
        deadline = time.monotonic() + READY_DETECTOR_TIMEOUT
        try:
            acquisition = detector["forAcquisition"]
            if acquisition:
                result = client.post_json("/LiveViewController/startLiveView",
                                          {"detectorName": name}, timeout=READY_DETECTOR_TIMEOUT)
                assert result.get("status") in ("success", "already_running"), result
            while (remaining := deadline - time.monotonic()) > 0:
                if can_snap(name, acquisition, remaining):
                    break
                time.sleep(max(0, min(5, deadline - time.monotonic())))
            else:
                raise AssertionError(f"no frame within {READY_DETECTOR_TIMEOUT}s")
        except (requests.RequestException, AssertionError) as error:
            problems[name] = str(error)
            print(f"[hil] {name}: {error}", flush=True)
    return problems


def give_up(report_dir, problem):
    """Write a report that only says why the tests did not run."""
    print(f"[hil] not running the tests: {problem}")
    hil_report.record_problem("startup", problem)
    hil_report.write_reports(report_dir, "unavailable")
    return COULD_NOT_RUN


def main():
    parser = argparse.ArgumentParser(prog="python -m imswitch.imcontrol._test.hil")
    parser.add_argument("report_dir", help="folder for hil-report.pdf and summary.md")
    parser.add_argument("tests", nargs="*",
                        help="tests, e.g. board_link camera_capture; default all")
    parser.add_argument("--sync-firmware", action="store_true",
                        help="FLASH every board to the firmware server's version first")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HIL_REPORT_DIR"] = str(report_dir.resolve())
    hil_report.reset()
    # A run that dies must not leave the report of an older run behind.
    for name in ("hil-report.pdf", "summary.md"):
        (report_dir / name).unlink(missing_ok=True)
    files = [HERE / f"test_{name}.py" for name in args.tests]
    unknown = [name for name, file in zip(args.tests, files) if not file.is_file()]
    if unknown:
        known = " ".join(sorted(file.stem[len("test_"):] for file in HERE.glob("test_*.py")))
        return give_up(report_dir, f"no such test: {' '.join(unknown)}. There are: {known}")

    try:
        wait_for_imswitch()
        print(f"[hil] setup: {client.setup_file()}", flush=True)
        if args.sync_firmware:
            firmware_sync.sync()
    except (requests.RequestException, AssertionError, firmware_sync.SyncFailed) as error:
        return give_up(report_dir, str(error))

    # A camera that does not start is a problem in the report; the tests run anyway.
    if not args.tests or not set(args.tests) <= {"board_link", "firmware_server"}:
        for name, error in prepare_cameras().items():
            hil_report.record_problem(f"camera preparation: {name}", error)

    code = pytest.main(
        [*[str(file) for file in files or [HERE]],
         "-c", str(HERE / "pytest.ini"), "-ra"],
        plugins=[hil_report.ReportPlugin(report_dir, client.setup_file(), client.setup())])

    counts = hil_report.counts()
    print("[hil] " + " · ".join(f"{n} {status}" for status, n in counts.items()))
    if hil_report.report_error or code == pytest.ExitCode.INTERRUPTED:
        return COULD_NOT_RUN
    if counts["failed"] or counts["error"]:
        return FAILED
    if code != pytest.ExitCode.OK:
        return COULD_NOT_RUN  # e.g. a test file that does not import
    if not counts["passed"]:
        print("[hil] every test skipped: nothing on this rig was actually tested")
        return COULD_NOT_RUN
    return PASSED


if __name__ == "__main__":
    sys.exit(main())
