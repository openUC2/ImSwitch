"""The server-wide motion reservation (DECISIONS.md DP6).

One owner at a time may move the stage, the turret, switch light for an acquisition or
change camera exposure. A command takes the reservation in its last validator (``reserve``),
so a second motion command, also a repeat of the same one, is refused at initiation. The
command body ``claim``s the token first and ``release``s it in ``finally`` after the hardware
stands still. A token no body claims within ``claim_timeout`` seconds (a command refused
between validator and body) is released by the watchdog check in ``reserve`` and ``holder``.

``reserve`` also asks ``busy_check`` (busy.py reasons, the hand-over state) so HTTP, UI and
job activity refuse a SiLA command too. Thread-safe: validators run on the SiLA event loop,
the io calls in worker threads.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .errors import Busy


@dataclass
class Token:
    owner: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created: float = field(default_factory=time.monotonic)
    claimed: bool = False


class MotionReservation:
    def __init__(self, busy_check: Optional[Callable[[], List[str]]] = None,
                 claim_timeout: float = 5.0, clock=time.monotonic):
        self._lock = threading.Lock()
        self._token: Optional[Token] = None
        self._busy_check = busy_check
        self._claim_timeout = claim_timeout
        self._clock = clock
        self._waiters = threading.Condition(self._lock)

    def _expire_unclaimed(self) -> None:
        t = self._token
        if t is not None and not t.claimed and self._clock() - t.created > self._claim_timeout:
            self._token = None
            self._waiters.notify_all()

    def reserve(self, owner: str, check_busy: bool = True) -> Token:
        """Take the reservation or raise Busy naming who holds it or what runs."""
        reasons = list(self._busy_check() or []) if (check_busy and self._busy_check) else []
        with self._lock:
            self._expire_unclaimed()
            if self._token is not None:
                raise Busy(f"Refused: the SiLA command {self._token.owner} uses the microscope.")
            if reasons:
                raise Busy(f"Refused: {', '.join(reasons)}.")
            self._token = Token(owner=owner, created=self._clock())
            return self._token

    def claim(self, token: Token) -> None:
        with self._lock:
            if self._token is not token:
                raise Busy("The motion reservation of this command expired before it started.")
            token.claimed = True

    def release(self, token: Optional[Token]) -> None:
        with self._lock:
            if token is not None and self._token is token:
                self._token = None
                self._waiters.notify_all()

    def current(self, owner: str) -> Optional[Token]:
        """The token ``owner`` reserved and has not released (the body's view)."""
        with self._lock:
            t = self._token
            return t if t is not None and t.owner == owner else None

    def holder(self) -> Optional[str]:
        with self._lock:
            self._expire_unclaimed()
            return self._token.owner if self._token is not None else None

    def wait_idle(self, owner: str, timeout: Optional[float] = None) -> Optional[Token]:
        """Take the reservation as soon as no command holds it (for a constraint refresh);
        None after ``timeout`` seconds. Does not ask busy_check: it only waits for SiLA."""
        deadline = None if timeout is None else self._clock() + timeout
        with self._lock:
            while True:
                self._expire_unclaimed()
                if self._token is None:
                    self._token = Token(owner=owner, created=self._clock(), claimed=True)
                    return self._token
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return None
                self._waiters.wait(timeout=0.2 if remaining is None else min(0.2, remaining))
