"""A move or a homing that did not get where it should ends what waits for it: a step of an
experiment, a job, a SiLA command, the homing endpoint. On uc2rest's simulated board."""
import logging
import threading
import types
from types import SimpleNamespace

import pytest

from imswitch.imcommon.model import initLogger
from imswitch.imcontrol.controller.controllers.PositionerController import PositionerController
from imswitch.imcontrol.controller.controllers.aufgaben.host import ImSwitchMicroscope
from imswitch.imcontrol.controller.controllers.experiment_controller.hardware_api import HardwareMixin
from imswitch.imcontrol.controller.controllers.sila2.io.errors import (HomingFailed, LimitReached, MotionFailed,
                                                                       Stopped)
from imswitch.imcontrol.controller.controllers.sila2.io.stage import StageIO
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError, mustArrive

from .simulated_stage import make_stage


class Stages(dict):
    def getAllDeviceNames(self):
        return list(self)


@pytest.fixture
def rig():
    """X has an end switch at 4000, and Y none in reach of its homing."""
    stage, board = make_stage(homeXenabled=True, homeYenabled=True, homeTimeoutY=100, homeSpeedY=1000)
    board.axes[1].switches[1] = 4000
    experiment = SimpleNamespace(_logger=logging.getLogger("test"), SPEED_X=1e9, SPEED_Y=1e9, SPEED_Z=1e9,
                                 ACCELERATION=None, ACCELERATION_Z=None, _experiment_af_offsets={}, mStage=stage)
    for name in ("move_stage_xyz", "move_stage_xy", "move_stage_z", "home_axis"):
        setattr(experiment, name, types.MethodType(getattr(HardwareMixin, name), experiment))
    master = SimpleNamespace(positionersManager=Stages(Stage=stage), getController=lambda name: experiment)
    return SimpleNamespace(stage=stage, board=board, experiment=experiment, master=master,
                           job=ImSwitchMicroscope(master, experiment._logger), sila=StageIO(master, policy=None))


def test_a_step_of_an_experiment_fails(rig):
    with pytest.raises(StageLimitError, match="The move of X/Y ended with 'limit'"):
        rig.experiment.move_stage_xy(9000, 100)
    rig.experiment.move_stage_xy(100, 100)
    assert (rig.board.at("X"), rig.board.at("Y")) == (100, 100)

    with pytest.raises(StageLimitError, match="Homing Y ended with 'timeout'"):
        rig.experiment.home_axis("Y")
    rig.experiment.home_axis("X")

    rig.experiment.SPEED_Y = 1000
    threading.Timer(0.1, rig.stage.stopAll).start()     # the Stop of the web app
    with pytest.raises(StageLimitError, match="ended with 'stopped'"):
        rig.experiment.move_stage_xyz(100, 90000, 0)


def test_a_job_fails(rig):
    with pytest.raises(StageLimitError, match="The move of X ended with 'limit'"):
        rig.job.move({"X": 9000})
    assert rig.job.move({"X": 200})["X"] == 200
    with pytest.raises(StageLimitError, match="Homing Y ended with 'timeout'"):
        rig.job.home("Y")


def test_a_sila_client_gets_the_error_that_fits(rig):
    with pytest.raises(LimitReached):
        rig.sila._move({"X": 9000.0})
    threading.Timer(0.1, rig.stage.stopAll).start()
    with pytest.raises(Stopped):
        rig.sila._move({"Y": 90000.0}, speed=1000)
    with pytest.raises(HomingFailed, match="Y: it ended with 'timeout'"):
        rig.sila._home_axis("Y")
    rig.board.nodes[12] = 0             # the motor board of Y is gone
    with pytest.raises(MotionFailed):
        rig.sila._move({"Y": 100.0})
    rig.sila._move({"X": 100.0})


def test_the_homing_endpoint_does_not_say_that_all_is_well(rig):
    ctrl = PositionerController.__new__(PositionerController)
    ctrl._PositionerController__logger = initLogger(ctrl)
    ctrl._master, ctrl._hasHomedSinceStartup = rig.master, False
    with pytest.raises(StageLimitError) as failed:
        ctrl.homeAxis(axis="Y", isBlocking=True)
    assert failed.value.reason == "timeout" and not ctrl._hasHomedSinceStartup
    ctrl.homeAxis(axis="X", isBlocking=True)
    assert ctrl._hasHomedSinceStartup


def test_a_stage_that_does_not_say_how_a_move_ended_is_believed():
    mustArrive("The move", None)
    mustArrive("The move", "reached")
