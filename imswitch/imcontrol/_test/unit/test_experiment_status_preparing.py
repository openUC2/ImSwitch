"""While the focus map and the shading reference are measured, the run is running.

They run before the workflow starts; the status said "idle" then, and the UI (and
a script waiting for the run to end) took the run for finished.
"""
import types

from imswitch.imcontrol.controller.controllers.ExperimentController import ExperimentController


def _controller(starting, workflow="idle"):
    c = ExperimentController.__new__(ExperimentController)
    c.ExperimentParams = types.SimpleNamespace(performanceMode=False)
    c.workflow_manager = types.SimpleNamespace(get_status=lambda: {"status": workflow})
    c._experiment_starting = starting
    c._af_successes = c._af_failures = 0
    c._experiment_af_offsets = {}
    return c


def test_running_while_the_run_is_being_prepared():
    status = _controller(starting=True).getExperimentStatus()
    assert status["status"] == "running" and status["phase"] == "preparing"


def test_idle_when_nothing_runs():
    status = _controller(starting=False).getExperimentStatus()
    assert status["status"] == "idle" and "phase" not in status


def test_the_workflow_state_wins_once_it_runs():
    assert _controller(starting=True, workflow="paused").getExperimentStatus()["status"] == "paused"
