"""Bind ImSwitch handlers to the commands and properties parsed from ``fdl/``.

A feature implementation is a ``FeatureImpl`` subclass whose methods carry
``@command("MoveTo", motion=True)``, ``@validator("MoveTo")`` or ``@prop("Position")``. The
binder attaches them to the parsed feature and refuses to start when an element of the
definition has no handler, so the published interface is always fully implemented.

Conventions every command gets here (IMPLEMENTATION.md step 7):

- Parameters arrive as one dict ``p`` keyed by identifier; a command returns a dict keyed by
  response identifier (``{}`` for none).
- Validators run in registration order; a non-finite Real anywhere in the parameters is a
  ValidationError first; the motion reservation is always the last validator, so a refused
  parameter cannot leak it. The body claims the token and releases it in ``finally``.
- Observable motion commands run SINGLE. A cancel (CancelController) runs the feature's
  ``cleanup`` (stop axes, light off) inside the body before the cancel goes through; the
  InstrumentController state is "stopping" meanwhile.
- io refusals (``io.errors``) become the command's defined execution error of the same code;
  a code the command does not declare becomes its closest declared one, else an undefined
  error naming the code. Each failure is recorded for InstrumentController.LastError.
"""
import asyncio
import datetime
import inspect
import math
import time
from typing import Any, Callable, Dict, Optional

from ..io.errors import Busy, HandoverOpen, SilaIOError

FALLBACKS = {
    "NotAvailable": ("MotionFailed", "AcquisitionFailed", "ObjectiveChangeFailed",
                     "IlluminationFault", "HomingFailed", "AutofocusFailed", "CameraNotReady",
                     "JobFailed", "StopIncomplete"),
    "StageLimitReached": ("MotionFailed", "AcquisitionFailed", "AutofocusFailed"),
    "CommandStopped": ("AcquisitionStopped", "JobAborted", "AutofocusFailed",
                       "ObjectiveChangeFailed"),
    "MotionFailed": ("AcquisitionFailed", "ObjectiveChangeFailed", "HomingFailed",
                     "AutofocusFailed"),
    "CameraNotReady": ("AcquisitionFailed", "InstrumentBusy"),
    "IlluminationFault": ("AcquisitionFailed",),
    "HandoverInProgress": ("InstrumentBusy",),
    "NotHomed": ("InstrumentBusy",),
    "FocusSafetyLimit": ("StageLimitReached", "MotionFailed"),
    "AutofocusFailed": ("AcquisitionFailed",),
}


def command(identifier: str, motion: bool = False, check_busy: bool = True,
            handover_ok: bool = False):
    """A command handler. ``motion``: takes the server-wide motion reservation;
    ``check_busy``: the reservation also refuses while busy.py reports activity;
    ``handover_ok``: allowed while a hand-over is open (the hand-over steps themselves)."""
    def deco(fn):
        fn._sila_command = (identifier, motion, check_busy, handover_ok)
        return fn
    return deco


def validator(identifier: str):
    def deco(fn):
        fn._sila_validator = identifier
        return fn
    return deco


def prop(identifier: str, period: float = 0.5):
    """A property handler: a plain (blocking) method returning the native value. Observable
    properties are polled by one shared task every ``period`` s and sent on change."""
    def deco(fn):
        fn._sila_property = (identifier, period)
        return fn
    return deco


def utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def from_epoch(seconds: float) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(float(seconds), datetime.timezone.utc)


class Execution:
    """What an observable command body sees of its execution: progress and intermediates.
    Every update also renews a held workcell lock (DP7: the lock lasts while its run runs)."""

    def __init__(self, command_execution, ctx):
        self._ce = command_execution
        self._ctx = ctx
        self._last = 0.0

    def update(self, progress: Optional[float] = None, remaining_s: Optional[float] = None):
        self._last = time.monotonic()
        self._ctx.lock.renew()
        try:
            self._ce.update_execution_info(
                progress=progress,
                remaining_time=None if remaining_s is None
                else datetime.timedelta(seconds=max(0.0, remaining_s)))
        except Exception:
            pass

    def send(self, responses: Dict[str, Any]) -> None:
        self._ce.send_intermediate_responses(responses)

    def keepalive(self) -> None:
        """At least one status update per minute (IMPLEMENTATION.md step 7.4)."""
        if time.monotonic() - self._last > 30:
            self.update()


def _non_finite(value, path=""):
    if isinstance(value, float) and not math.isfinite(value):
        return path or "value"
    if isinstance(value, dict):
        for k, v in value.items():
            bad = _non_finite(v, k if not path else path)
            if bad:
                return bad
    if isinstance(value, (list, tuple)):
        for v in value:
            bad = _non_finite(v, path)
            if bad:
                return bad
    return None


class FeatureImpl:
    """Base of the feature implementations."""

    IDENTIFIER = ""
    LOCKED = ()   # commands protected by the workcell lock (DECISIONS.md "Lock")

    def __init__(self, ctx):
        self.ctx = ctx
        self.feature = None

    # -- helpers for subclasses ----------------------------------------------------------------
    @property
    def micro(self):
        return self.ctx.micro

    @property
    def policy(self):
        return self.ctx.policy

    async def io(self, fn: Callable, *args, **kwargs):
        """Run a blocking io call in a worker thread (on behalf of the workcell)."""
        return await asyncio.to_thread(fn, *args, **kwargs)

    def error(self, identifier: str, message: str):
        """A defined execution error of this feature."""
        return self.feature.errors[identifier](message)

    def invalid(self, command: str, parameter: str, message: str):
        from sila.framework import ValidationError
        fq = self.feature.commands[command].fully_qualified_identifier
        return ValidationError(message=message, parameter=f"{fq}/Parameter/{parameter}")

    async def cleanup(self) -> None:
        """After a cancel of a motion command: stop the axes, light off."""
        await self.io(self.micro.stop_axes)
        await self.io(self.micro.all_light_off)

    # -- binding ------------------------------------------------------------------------------
    def bind(self, feature) -> None:
        self.feature = feature
        validators: Dict[str, list] = {}
        for name in dir(type(self)):
            fn = getattr(type(self), name)
            if getattr(fn, "_sila_validator", None):
                validators.setdefault(fn._sila_validator, []).append(getattr(self, name))
        bound = set()
        for name in dir(type(self)):
            fn = getattr(type(self), name)
            spec = getattr(fn, "_sila_command", None)
            if spec:
                self._bind_command(spec, getattr(self, name), validators.get(spec[0], []))
                bound.add(("Command", spec[0]))
            spec = getattr(fn, "_sila_property", None)
            if spec:
                self._bind_property(spec, getattr(self, name))
                bound.add(("Property", spec[0]))
        missing = [f"{k} {i}" for k, i in
                   [("Command", c) for c in feature.commands] +
                   [("Property", p) for p in feature.properties] if (k, i) not in bound]
        if missing:
            raise RuntimeError(f"{feature.identifier}: no handler for {', '.join(missing)}")

    def _bind_command(self, spec, handler, validators) -> None:
        identifier, motion, check_busy, handover_ok = spec
        cmd = self.feature.commands[identifier]
        observable = hasattr(cmd, "intermediate_responses")
        if observable and motion:
            from sila.framework import ExecutionMode
            cmd.execution_mode = ExecutionMode.SINGLE
        owner = f"{self.feature.identifier}.{identifier}"
        cmd.validate = self._validator(cmd, owner, validators, motion, check_busy, handover_ok)
        cmd.function = self._body(cmd, owner, handler, motion, observable)

    async def _run_validators(self, cmd, validators, kwargs) -> None:
        bad = _non_finite(kwargs)
        if bad:
            raise self.invalid(cmd.identifier, bad.split(".")[0], "Not a finite number.")
        for v in validators:
            try:
                result = v(kwargs)
                if inspect.isawaitable(result):
                    await result
            except SilaIOError as e:
                raise self.defined(cmd, e) from None

    def _validator(self, cmd, owner, validators, motion, check_busy, handover_ok):
        impl = self
        guards_handover = not handover_ok and "HandoverInProgress" in (cmd.errors or {})

        async def validate(**kwargs):
            kwargs.pop("metadata", None)
            await impl._run_validators(cmd, validators, kwargs)
            if guards_handover and impl.ctx.handover_open():
                raise impl.defined(cmd, HandoverOpen(impl.ctx.handover_message()))
            if motion:   # always last (DP6)
                try:
                    impl.ctx.motion.reserve(owner, check_busy=check_busy)
                except Busy as e:
                    raise impl.defined(cmd, e) from None
        return validate

    def _claim(self, owner):
        token = self.ctx.motion.current(owner)
        if token is not None:
            self.ctx.motion.claim(token)
        self.ctx.micro.stage.clear_stop()   # a Stop before this command is done
        return token

    async def _after_cancel(self) -> None:
        self.ctx.stopping += 1
        try:
            await asyncio.shield(self.cleanup())
        finally:
            self.ctx.stopping -= 1

    def _body(self, cmd, owner, handler, motion, observable):
        impl = self

        async def run(**kwargs):
            kwargs.pop("metadata", None)
            ce = kwargs.pop("command_execution", None)
            token = impl._claim(owner) if motion else None
            try:
                args = (kwargs, Execution(ce, impl.ctx)) if observable else (kwargs,)
                return (await handler(*args)) or {}
            except asyncio.CancelledError:
                if motion:
                    await impl._after_cancel()
                raise
            except SilaIOError as e:
                error = impl.defined(cmd, e)
                impl.ctx.record_error(cmd, error)
                raise error from None
            except Exception as e:
                impl.ctx.record_error(cmd, e)
                raise
            finally:
                if token is not None:
                    impl.ctx.motion.release(token)
        return run

    def defined(self, cmd, error: SilaIOError):
        """The defined execution error of ``cmd`` for an io refusal."""
        from sila.framework import UndefinedExecutionError
        declared = getattr(cmd, "errors", {}) or {}
        for code in (error.code,) + FALLBACKS.get(error.code, ()):
            if code in declared:
                return declared[code](str(error))
        if "InvalidCommandSequence" in declared:   # standard hand-over: cause as prefix
            return declared["InvalidCommandSequence"](f"{error.code}: {error}")
        return UndefinedExecutionError(f"{error.code}: {error}")

    def _bind_property(self, spec, getter) -> None:
        identifier, period = spec
        prop_ = self.feature.properties[identifier]
        observable = type(prop_).__name__ == "ObservableProperty"
        impl = self

        if not observable:
            async def read(**kwargs):
                return {identifier: await asyncio.to_thread(getter)}
            prop_.function = read
            return

        poller = SharedPoller(getter, period)
        impl.ctx.pollers.append(poller)

        async def subscribe(**kwargs):
            async for value in poller.subscribe():
                yield {identifier: value}

        prop_.function = subscribe


class SharedPoller:
    """One polling task per observable property for all subscribers; each subscriber keeps
    only the newest value (a slow client cannot make the server buffer)."""

    def __init__(self, getter: Callable, period: float):
        self._getter = getter
        self._period = period
        self._queues = set()
        self._task: Optional[asyncio.Task] = None
        self._last = None
        self._has_last = False

    async def _run(self):
        try:
            while self._queues:
                try:
                    value = await asyncio.to_thread(self._getter)
                except Exception:
                    value = self._last if self._has_last else None
                if value is not None and (not self._has_last or value != self._last):
                    self._last, self._has_last = value, True
                    for q in list(self._queues):
                        if q.full():
                            q.get_nowait()
                        q.put_nowait(value)
                await asyncio.sleep(self._period)
        finally:
            self._task = None

    async def subscribe(self):
        q = asyncio.Queue(maxsize=1)
        if self._task is None:      # nobody polled meanwhile: the cached value may be stale
            self._has_last = False
        elif self._has_last:
            q.put_nowait(self._last)
        self._queues.add(q)
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())
        try:
            while True:
                yield await q.get()
        finally:
            self._queues.discard(q)

    def stop(self):
        self._queues.clear()
        if self._task is not None:
            self._task.cancel()
