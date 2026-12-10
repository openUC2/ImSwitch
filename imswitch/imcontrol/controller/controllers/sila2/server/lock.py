"""The SiLA LockController v2 (standard definition, unchanged) with DP7 semantics.

- The lock identifier is optional (UniteLabs D2): while no client holds the lock, a call
  without the ``LockIdentifier`` metadata (or with empty bytes) is accepted. While a client
  holds it, every protected call must carry the identifier, else InvalidLockIdentifier.
- The protected calls are the "Lock" table of DECISIONS.md (``affects``); stops, reads,
  fetches, CancelController and SimulationController stay open.
- Expiry and renewal use ``time.monotonic()``: a Raspberry Pi without a real-time clock
  jumps its wall clock at the first time sync.
- A held lock is renewed by every call with the identifier and by the progress of a run the
  holder started (``Execution.update``), so a long scan does not lose it.
- While locked, HTTP motion and light return 423 (``model/workcell_lock.py``) and busy.py
  reports "WorkcellLock".

Internal API of unitelabs-sila 0.14 (this module only): the parsed metadata class is patched
(``affects``, ``function``, ``from_buffer``) instead of subclassed, because the feature
registered its gRPC service with that class.
"""
import threading
import time
from typing import Iterable, Optional

from .binding import FeatureImpl, command, prop


class LockState:
    """Who holds the lock and until when; thread-safe (HTTP middleware reads it)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._mutex = threading.Lock()
        self._identifier: Optional[str] = None
        self._timeout = 0.0
        self._last_use = 0.0

    def _expire(self) -> None:
        if (self._identifier is not None and self._timeout > 0
                and self._clock() - self._last_use > self._timeout):
            self._identifier = None

    @property
    def locked(self) -> bool:
        with self._mutex:
            self._expire()
            return self._identifier is not None

    def remaining(self) -> Optional[float]:
        """Seconds until the lock expires; None when unlocked or without timeout."""
        with self._mutex:
            self._expire()
            if self._identifier is None or self._timeout <= 0:
                return None
            return max(0.0, self._timeout - (self._clock() - self._last_use))

    def lock(self, identifier: str, timeout: float) -> bool:
        with self._mutex:
            self._expire()
            if self._identifier is not None:
                return False
            self._identifier, self._timeout = identifier, max(0.0, float(timeout))
            self._last_use = self._clock()
            return True

    def unlock(self, identifier: Optional[str] = None) -> str:
        """"" when unlocked; "not locked" or "invalid" otherwise. None forces it."""
        with self._mutex:
            self._expire()
            if self._identifier is None:
                return "not locked"
            if identifier is not None and identifier != self._identifier:
                return "invalid"
            self._identifier = None
            return ""

    def check(self, identifier: str) -> bool:
        """A protected call: True when allowed; renews a held lock."""
        with self._mutex:
            self._expire()
            if self._identifier is None:
                return True
            if identifier != self._identifier:
                return False
            self._last_use = self._clock()
            return True

    def renew(self) -> None:
        with self._mutex:
            self._expire()
            if self._identifier is not None:
                self._last_use = self._clock()


def install_lock_metadata(lock_feature, state: LockState, affects: Iterable[str]) -> None:
    """Make the parsed LockIdentifier metadata enforce ``state`` on the ``affects`` calls."""
    from sila.framework import InvalidMetadata
    metadata = lock_feature.metadata["LockIdentifier"]
    invalid = lock_feature.errors["InvalidLockIdentifier"]
    metadata.affects = sorted(set(affects))
    original = metadata.from_buffer.__func__

    @classmethod
    async def from_buffer(cls, context, buffer=None, /):
        buffer = buffer or {}
        if not buffer.get(cls.rpc_header()):
            if state.locked:
                raise InvalidMetadata(
                    "The server is locked: send the LockIdentifier metadata.",
                    metadata=cls.error_identifier())
            return cls()
        return await original(cls, context, buffer)

    def check(native, context):
        value = native if isinstance(native, str) else getattr(native, "value", "") or ""
        if not state.check(value):
            raise invalid("The lock identifier does not match the lock of this server.")

    metadata.from_buffer = from_buffer
    metadata.function = staticmethod(check)


class LockControllerImpl(FeatureImpl):
    IDENTIFIER = "LockController"

    @command("LockServer")
    async def lock_server(self, p):
        if not self.ctx.lock.lock(p["LockIdentifier"], p["Timeout"]):
            raise self.error("ServerAlreadyLocked", "Another client holds the lock.")
        self.ctx.on_lock_changed()
        return {}

    @command("UnlockServer")
    async def unlock_server(self, p):
        outcome = self.ctx.lock.unlock(p["LockIdentifier"])
        if outcome == "not locked":
            raise self.error("ServerNotLocked", "The server is not locked.")
        if outcome == "invalid":
            raise self.error("InvalidLockIdentifier", "The lock identifier does not match.")
        self.ctx.on_lock_changed()
        return {}

    @prop("IsLocked", period=0.5)
    def is_locked(self):
        return self.ctx.lock.locked
