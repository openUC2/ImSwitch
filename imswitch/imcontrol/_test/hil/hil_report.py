"""The report of a run: hil-report.pdf and summary.md.

hil-report.pdf holds the results, the photos and the PDFs of the tests. It always ends with what
was tested: the versions of the computer (``environment``) and the setup at a glance
(``hil_setup``).

summary.md is the short form for the CI step summary: a table with one row per test file.

A test adds to its part of the report with:

    attach("dark", image)                    a photo
    note("The calibration ended as ...")     a line of text
    append_pdf("FRAME calibration", data)    a whole PDF, after the pages of the tests

``__main__.py`` passes ``ReportPlugin`` to pytest,
which collects every result and writes the two files at the end.
Under plain pytest nothing is written.
"""
import io
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import os_rpi

PHOTO_WIDTH = 640  # photos are scaled down to this, so a report with dozens of them stays small
STATUSES = ["failed", "error", "skipped", "passed"]  # the order in the summary

_started = time.time()
_results = {}       # test id -> {"status", "duration", "details"}
_descriptions = {}  # test file -> the first paragraph of its docstring: what it checks
_photos = {}        # test id -> [(label, PNG bytes)]
_notes = {}         # test file -> [lines of text]
_appended = []      # [(title, PDF bytes)]
report_error = None  # why hil-report.pdf could not be written


def reset():
    global _started, report_error
    _started = time.time()
    report_error = None
    _results.clear()
    _descriptions.clear()
    _photos.clear()
    _notes.clear()
    _appended.clear()


def current_test():
    """The id of the test that runs now, "test_x.py::test_y[cam]"; None outside pytest."""
    test = os.environ.get("PYTEST_CURRENT_TEST")  # "test_x.py::test_y[cam] (call)"
    return test.rsplit(" (", 1)[0] if test else None


def attach(label, image):
    """Add a photo to the test that is running. ``image`` is a PIL image or a numpy array."""
    test = current_test()
    if not test:
        return
    if isinstance(image, np.ndarray):
        image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    if image.width > PHOTO_WIDTH:
        image = image.resize((PHOTO_WIDTH, round(image.height * PHOTO_WIDTH / image.width)))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    _photos.setdefault(test, []).append((str(label), buffer.getvalue()))


def note(text):
    """Add a line of text to the part of the test file that is running."""
    test = current_test()
    if test:
        _notes.setdefault(test.split("::")[0], []).append(str(text))


def append_pdf(title, data):
    """Append a PDF (its bytes) to the report, after the pages of the tests."""
    _appended.append((str(title), data))


def environment():
    """What the computer runs: ([(label, value), ...], [container image, ...]).

    The test rig (os-rpi) also passes the images of the pallet in HIL_IMAGES.
    They are shown when the computer does not tell its containers.
    """
    pallet = os_rpi.pallet_version()
    images = os_rpi.container_images() or os.environ.get("HIL_IMAGES", "").split()
    if pallet is None and not images:
        return [("Environment", "Non-openUC2 os-rpi environment")], []
    return [("Environment", "openUC2 os-rpi"),
            ("Pallet", pallet or "Could not be read from the OS page /admin/panel/"),
            ("Containers", f"{len(images)} images" if images
             else "Could not be read from the OS page /admin/dozzle/")], images


def record_problem(name, message):
    """Add a problem outside the tests to the results, e.g. a camera that did not start."""
    _results[name] = {"status": "error", "duration": 0.0, "details": str(message)}


def counts():
    """``{"failed": 0, "error": 0, "skipped": 1, "passed": 29}``"""
    statuses = [result["status"] for result in _results.values()]
    return {status: statuses.count(status) for status in STATUSES}


def by_file(results):
    """``{"test_board_link.py": {"test_uc2_board_connected": result, ...}, ...}``, in run order.

    A problem outside the tests (``record_problem``) is an entry without cases.
    """
    files = {}
    for test, result in results.items():
        file, _, case = test.partition("::")
        files.setdefault(file, {})[case] = result
    return files


def verdict_of(statuses):
    """One status for several: failed when one failed, passed when one ran, else skipped."""
    if "failed" in statuses or "error" in statuses:
        return "failed"
    return "passed" if "passed" in statuses else "skipped"


def name_of(file):
    """ "board_link" for "test_board_link.py"; a problem outside the tests keeps its name."""
    return file[len("test_"):-len(".py")] if file.endswith(".py") else file


def summary(setup_file, machine):
    """Markdown for the CI step summary: one row per test file, then one line per failure."""
    totals = " · ".join(f"{n} {status}" for status, n in counts().items())
    if report_error:
        report = f"The PDF was not written: {report_error}"
    else:
        report = "Report: `hil-report.pdf` in the artifact `hil-report`."
    lines = ["### Hardware tests", "", f"setup `{setup_file}` · {totals}", "",
             " · ".join(f"{label}: {value}" for label, value in machine), "", report, "",
             "| No. | Test | Result | Cases | Time |", "|---|---|---|---|---|"]
    for number, (file, cases) in enumerate(by_file(_results).items(), 1):
        statuses = [result["status"] for result in cases.values()]
        cases_counted = ", ".join(f"{statuses.count(status)} {status}"
                                  for status in STATUSES if status in statuses)
        verdict = verdict_of(statuses)
        if verdict == "failed":
            verdict = f"**{verdict}**"  # bold, so a failure stands out in the table
        seconds = sum(result["duration"] for result in cases.values())
        lines.append(f"| {number} | {name_of(file)} | {verdict} | {cases_counted} | "
                     f"{seconds:.0f} s |")
    lines.append("")
    for test, result in _results.items():
        if result["status"] in ("failed", "error"):
            # The first "E   ..." line of a pytest traceback is the assertion's message;
            # a problem outside the tests has no such line, there the last line says it.
            details = result["details"].strip().splitlines() or [""]
            errors = [line[1:].strip() for line in details if line.startswith("E ")]
            lines.append(f"- **{result['status']}** `{test}`: {(errors or details[-1:])[0][:300]}")
    for file, notes in _notes.items():
        for text in notes:
            lines.append(f"- `{file}`: {text}")
    return "\n".join(lines) + "\n"


def write_reports(report_dir, setup_file, setup=None):
    """Write hil-report.pdf and summary.md. A PDF that fails is a problem in the summary.

    ``setup`` is the content of the setup file; None when ImSwitch did not answer.
    """
    global report_error
    machine, images = environment()
    try:
        # Imported here, so that a missing ReportLab also ends as a problem in the summary.
        from hil_pdf import write_pdf
        write_pdf(report_dir / "hil-report.pdf", setup_file, _started, _results, _descriptions,
                  _photos, _notes, _appended, machine, images, setup)
    except Exception as error:
        report_error = str(error)
        record_problem("PDF generation", report_error)
        print(f"[hil] PDF generation failed: {error}", flush=True)
    (report_dir / "summary.md").write_text(summary(setup_file, machine), encoding="utf-8")


class ReportPlugin:
    """Collects the results while pytest runs and writes the report files into ``report_dir``.

    ``setup_file`` is the ImSwitch setup the rig ran with; both files name it at the top.
    ``setup`` is its content before the tests, for the setup at a glance.
    """

    def __init__(self, report_dir, setup_file, setup=None):
        self.report_dir = Path(report_dir)
        self.setup_file = setup_file
        self.setup = setup
        self.active = None

    def pytest_itemcollected(self, item):
        """Called for every test pytest finds: keep what its file says it checks.

        That is the first paragraph of the file's docstring, its lines joined into one.
        """
        file = item.nodeid.split("::")[0]
        first_paragraph = (item.module.__doc__ or "").strip().split("\n\n")[0]
        _descriptions[file] = " ".join(first_paragraph.split())

    def pytest_runtest_logstart(self, nodeid):
        self.active = nodeid
        _results[nodeid] = {"status": None, "duration": 0.0, "details": ""}

    def pytest_runtest_logreport(self, report):
        """Called three times per test: for its setup, the test itself (call) and its teardown."""
        result = _results[report.nodeid]
        result["duration"] += report.duration
        if report.failed and result["status"] != "failed":
            # A failure outside the test itself is a broken fixture, not a failed assertion.
            result["status"] = "failed" if report.when == "call" else "error"
            result["details"] = str(report.longrepr)
        elif report.skipped and result["status"] is None:
            result["status"] = "skipped"
            result["details"] = report.longrepr[2]  # (file, line, reason)

    def pytest_runtest_logfinish(self, nodeid):
        # A successful setup alone says nothing about the test or its teardown.
        result = _results[nodeid]
        if result["status"] is None:
            result["status"] = "passed"
        self.active = None

    def pytest_sessionfinish(self, exitstatus):
        # Ctrl+C can arrive during setup, the test itself, teardown or between cases.
        if self.active is not None:
            result = _results[self.active]
            result["status"] = "error"
            result["details"] += "\nInterrupted before the test finished"
        elif exitstatus == pytest.ExitCode.INTERRUPTED:
            record_problem("run", "Interrupted before the run finished")
        write_reports(self.report_dir, self.setup_file, self.setup)
