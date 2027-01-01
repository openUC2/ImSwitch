"""Runs the hardware tests of ``_test/hil`` for the Acceptance Test app.

The tests run in a process of their own and reach ImSwitch over HTTP, as on the test rig.
So a test that hangs or crashes does not take ImSwitch with it.
Only the standard library is imported here: this file is also the program of that process.
"""
import ast
import os
import re
import runpy
import signal
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

HIL_DIR = Path(__file__).parents[1] / "_test" / "hil"
CLEAN_UP_S = 90   # time the tests get after a stop to put back what they changed
LOG_LINES = 500   # the last lines the app shows; log.txt in the run's folder has all
# A test's docstring says with one of these, at the start of a line, what it does to the rig:
EFFECTS = ("NEEDS", "MOVES REAL HARDWARE", "SWITCHES LIGHT", "WRITES THE SETUP")
ACTIVE = ("running", "stopping")
# What users do not see in the log: the folder of the tests, and the name they have in-house
INTERNAL = re.compile(r"^\[hil\] |\S*[\\/]_test[\\/]hil[\\/]?(hil_(?=\w+\.py))?")


def list_tests(hil_dir=HIL_DIR):
    """The tests in the order they run. The files are only read, not imported.

    ``effects`` is None for a test that does not say whether it only reads.
    """
    order = []
    for node in _parse(hil_dir / "conftest.py").body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "ORDER":
            order = ast.literal_eval(node.value)
    tests = []
    for file in hil_dir.glob("test_*.py"):
        doc = ast.get_docstring(_parse(file)) or ""
        effects = [line for line in doc.splitlines() if line.startswith(EFFECTS)]
        says_it = effects or any(line.startswith("Only reads") for line in doc.splitlines())
        tests.append({"name": file.stem.removeprefix("test_"),
                      "checks": " ".join(doc.split("\n\n")[0].split()),
                      "effects": effects if says_it else None})
    return sorted(tests, key=lambda test: (
        order.index(test["name"]) if test["name"] in order else len(order), test["name"]))


def _parse(file):
    return ast.parse(file.read_text(encoding="utf-8"))


class HilRunner:
    """At most one run at a time; the last one stays readable until the next starts.

    ``reports_dir()`` is the folder that gets one folder per run, named after its start.
    It is asked every time, because the user can change the data folder.
    """

    def __init__(self, make_safe, reports_dir, hil_dir=HIL_DIR):
        self._make_safe = make_safe  # called after a run that was stopped or that died
        self._reports_dir, self._hil_dir = reports_dir, hil_dir
        self._lock = threading.Lock()
        self._process = None
        self._folder = None
        self._log = []
        self._state = "idle"  # running, stopping, passed, failed, stopped, could_not_run

    def start(self, names, url, target=""):
        """Start these tests against the ImSwitch at ``url``. Raises ValueError if it cannot."""
        unknown = set(names) - {test["name"] for test in list_tests(self._hil_dir)}
        if unknown or not names:  # without a name the HIL would run every test
            raise ValueError(f"No such test: {', '.join(sorted(unknown))}" if unknown
                             else "No test chosen")
        with self._lock:
            if self._state in ACTIVE:
                raise ValueError("The hardware tests are already running")
            self._folder = self._reports_dir() / f"{datetime.now():%Y-%m-%d_%H%M%S}"
            self._folder.mkdir(parents=True, exist_ok=True)
            self._log = []
            self._process = subprocess.Popen(
                # -P: the modules next to this file must not hide those of the tests
                [sys.executable, "-P", __file__, str(self._hil_dir), str(self._folder), *names],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "IMSWITCH_URL": url, "HIL_TARGET": target,
                     "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
            self._state = "running"
            threading.Thread(target=self._follow, daemon=True).start()

    def stop(self):
        """Ask the tests to end; they still put back what they changed. Not an emergency stop."""
        with self._lock:
            if self._state != "running":
                return False
            self._state = "stopping"
            self._process.stdin.close()  # _run_tests takes this as Ctrl+C
            last_resort = threading.Timer(CLEAN_UP_S, self._process.kill)
            last_resort.daemon = True
            last_resort.start()
            return True

    def status(self):
        reports = self._reports_dir()
        return {"state": self._state, "log": self._log[-LOG_LINES:],
                "hasReport": self.report() is not None,
                "reportsFolder": f"/{reports.name}" if reports.is_dir() else ""}

    def report(self):
        """The PDF of the last run, None while there is none.

        After a restart of ImSwitch the last run is the newest folder that has a PDF.
        """
        if self._state in ACTIVE:
            return None
        folder = self._folder.name if self._folder else "*"
        return max(self._reports_dir().glob(f"{folder}/test-report_*.pdf"), default=None)

    def _follow(self):
        with open(self._folder / "log.txt", "w", encoding="utf-8") as file:
            for line in self._process.stdout:
                line = INTERNAL.sub("", line.rstrip())
                self._log.append(line)
                file.write(f"{line}\n")
        code = self._process.wait()
        # summary.md is the last file the HIL writes; without it the process died on the way.
        # It is for the page of a CI run, so it does not stay in the user's folder.
        summary, pdf = self._folder / "summary.md", self._folder / "hil-report.pdf"
        finished = summary.is_file()
        summary.unlink(missing_ok=True)
        if pdf.is_file():
            pdf.rename(pdf.with_name(f"test-report_{self._folder.name}.pdf"))
        stopped = self._state == "stopping"
        if stopped or not finished:
            self._make_safe()
        with self._lock:
            self._state = ("stopped" if stopped else "passed" if code == 0
                           else "failed" if code == 1 and finished else "could_not_run")


def _run_tests():
    """The process of the tests: hil_runner.py HIL_DIR REPORT_DIR TEST ...

    When its standard input closes, the tests end as after Ctrl+C. ``HilRunner.stop`` closes it,
    and the operating system does when ImSwitch dies. Windows cannot send Ctrl+C to one process.
    """
    signal.signal(signal.SIGINT, signal.default_int_handler)  # ImSwitch may run with it ignored
    pipe = os.dup(0)
    with open(os.devnull) as nothing:
        os.dup2(nothing.fileno(), 0)  # so only the thread below waits for the pipe

    def interrupt_when_closed():
        while os.read(pipe, 1):
            pass
        if os.name == "nt":
            signal.raise_signal(signal.SIGINT)
        else:  # to the main thread, so that it also ends a sleep or a request there
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    threading.Thread(target=interrupt_when_closed, daemon=True).start()
    del sys.argv[0]  # the HIL reads the rest as its own command line
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    _run_tests()
