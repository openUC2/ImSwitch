"""Neutral refusals and failures of the io layer.

Each exception names the defined execution error it becomes (``code``). A feature that does
not declare that error for the command raises its closest declared one (see
``server.binding.raise_defined``). ``code`` values are the error identifiers of the feature
definitions in ``fdl/``.
"""


class SilaIOError(Exception):
    """Base: ``code`` is the defined execution error identifier."""

    code = "Other"

    def __init__(self, message: str = "", code: str = None):
        super().__init__(message or self.__doc__ or self.code)
        if code:
            self.code = code


class Busy(SilaIOError):
    """Another operation uses the microscope."""
    code = "InstrumentBusy"


class HandoverOpen(SilaIOError):
    """A labware hand-over is open or needs recovery."""
    code = "HandoverInProgress"


class NotHomed(SilaIOError):
    """The stage was not homed since ImSwitch started."""
    code = "NotHomed"


class TravelLimitsMissing(SilaIOError):
    """An axis of the move has no enabled travel limit."""
    code = "TravelLimitsNotSet"


class LimitReached(SilaIOError):
    """ImSwitch refused the target: travel limit or focus ceiling."""
    code = "StageLimitReached"


class FocusSafety(SilaIOError):
    """The Z target lies beyond the reference focus plus the margin."""
    code = "FocusSafetyLimit"


class FocusGuardMissing(SilaIOError):
    """No focus ceiling on a real stage."""
    code = "FocusGuardNotSet"


class CollisionNotArmed(SilaIOError):
    code = "CollisionProtectionNotArmed"


class Collision(SilaIOError):
    code = "CollisionDetected"


class MotionFailed(SilaIOError):
    code = "MotionFailed"


class Stopped(SilaIOError):
    """Stop or StopAll ended the command."""
    code = "CommandStopped"


class HomingFailed(SilaIOError):
    code = "HomingFailed"


class StopIncomplete(SilaIOError):
    code = "StopIncomplete"


class ObjectiveFailed(SilaIOError):
    code = "ObjectiveChangeFailed"


class CameraNotReady(SilaIOError):
    code = "CameraNotReady"


class IlluminationFault(SilaIOError):
    code = "IlluminationFault"


class NotAvailable(SilaIOError):
    """The setup has no hardware for this; mapped to the feature's closest error."""
    code = "NotAvailable"


class Refused(SilaIOError):
    """A precondition with its own code (ObjectiveFocusNotTaught, PlateNotPlaced, ...)."""
