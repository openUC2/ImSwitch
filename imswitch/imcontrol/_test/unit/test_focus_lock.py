"""The hardware focus lock: a Z step that is refused ends it, visibly."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

from imswitch.imcontrol.controller.controllers.FocusLockController import (
    FocusLockController, FocusLockParams, PIControllerParams)
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError


def locked(move, steps=3):
    """A lock whose measured value asks for a Z step every time; it measures ``steps`` times."""
    ctrl = FocusLockController.__new__(FocusLockController)
    ctrl._focus_metric, ctrl._stop_event, ctrl._motion_lock = Mock(), Mock(), threading.Lock()
    ctrl._stop_event.wait.side_effect = [False] * steps + [True]
    ctrl.pollingFrameUpdatePeriode, ctrl._FocusLockController__isPollingFramesActive = 0, True
    ctrl._state = SimpleNamespace(is_measuring=True, to_dict=dict)
    ctrl.locked, ctrl.aboutToLock, ctrl.is_debug, ctrl._csv_logger = True, False, False, None
    ctrl.current_focus_value, ctrl._travel_used_um, ctrl._current_calibration = 5.0, 0.0, None
    ctrl.currentZPosition = 0.0
    ctrl._focus_params, ctrl._pi_params = FocusLockParams(), PIControllerParams()
    ctrl._captureAndComputeFocus = Mock(return_value={"valid": True, "timestamp": 0.0})
    ctrl.pi, ctrl._logger = Mock(), Mock()
    ctrl.pi.update.return_value = 3.0
    ctrl.stage = Mock()
    ctrl.stage.move.side_effect = move
    ctrl.sigFocusValueUpdate, ctrl.sigFocusLockStateChanged = Mock(), Mock()
    return ctrl


def test_a_step_that_is_refused_ends_the_lock_and_not_the_measurement():
    ctrl = locked(StageLimitError("Move refused: the 20x would come too close.", "objectiveGuard"))
    ctrl._pollFrames()
    assert not ctrl.locked and ctrl.stage.move.call_count == 1 and ctrl.sigFocusLockStateChanged.emit.called
    assert "the 20x would come too close" in ctrl._logger.error.call_args[0][0]
    assert ctrl._captureAndComputeFocus.call_count == 3          # it goes on measuring


def test_the_lock_follows_the_focus():
    ctrl = locked(None)
    ctrl._pollFrames()
    assert ctrl.locked and ctrl.stage.move.call_count == 3 and ctrl._travel_used_um == 9.0
