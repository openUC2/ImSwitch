"""While the focus map and the shading reference are measured, the run is running.

They run before the workflow starts; the status said "idle" then, and the UI (and
a script waiting for the run to end) took the run for finished.
"""
import types

from imswitch.imcontrol.controller.controllers.ExperimentController import ExperimentController
from imswitch.imcontrol.model.managers.WorkflowManager import Workflow, WorkflowContext, WorkflowStep


def _controller(starting, workflow="idle"):
    c = ExperimentController.__new__(ExperimentController)
    c.ExperimentParams = types.SimpleNamespace(performanceMode=False)
    c.workflow_manager = types.SimpleNamespace(get_status=lambda: {"status": workflow})
    c.performance_mode = types.SimpleNamespace(is_scan_running=lambda: False)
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


def test_a_run_that_ended_early_says_why():
    c = _controller(starting=False)
    assert c.getExperimentStatus()["error"] is None
    c._runError = "Move stage: no answer"
    assert c.getExperimentStatus()["error"] == "Move stage: no answer"


def test_a_sentence_is_shown_without_its_step():
    why = _controller(starting=False)._whyItEnded
    assert why("Move stage", "no answer") == "Move stage: no answer"
    assert why("Move stage", None) == "Move stage"
    assert why("Acquire frame", "The camera sends no pictures.") == "The camera sends no pictures."


def test_a_failing_step_names_itself_and_its_error():
    events, context = [], WorkflowContext()
    context.on("progress", events.append)

    def move():
        raise RuntimeError("no answer")

    Workflow([WorkflowStep("Move stage", move, {}, "0"), WorkflowStep("Next", move, {}, "1")]).run(context)
    failed = [e for e in events if e["status"] == "failed"]
    assert [(e["name"], e["error"]) for e in failed] == [("Move stage", "no answer")]
