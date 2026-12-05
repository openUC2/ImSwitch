"""JobController: saved Aufgaben jobs run from a workcell.

RunJob makes a run in the SiLA index (Kind job; the images are in the job's own folder, so
PerImageAccess is false). Ask-first steps (homing, objective change) must be listed in
AcknowledgedSteps; run.json records them. A question the job asks waits for
AnswerJobQuestion (the old RunJob aborted the job instead). The run ends with the job's true
state: JobAborted, JobFailed or DeadlineExceeded instead of success (review M4).
"""
import asyncio
import os
import time

from ...io.errors import Refused, Stopped
from ..binding import FeatureImpl, command, prop, validator
from .runview import run_summary

TYPES = {"number": "Real", "integer": "Integer", "string": "String", "boolean": "Boolean",
         "choice": "String"}
UNITS = {None: "None", "": "None", "um": "µm", "µm": "µm", "nm": "nm", "ms": "ms", "s": "s",
         "%": "%", "deg": "°", "°": "°"}


def _native(value):
    """A SiLA Any as a plain Python value."""
    inner = getattr(value, "value", value)
    return getattr(inner, "value", inner)


class JobControllerImpl(FeatureImpl):
    IDENTIFIER = "JobController"
    LOCKED = ("RunJob", "AnswerJobQuestion", "PauseJob", "ResumeJob")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._cache = {}
        self.current = None   # (job name, run)

    @property
    def _ab(self):
        ab = self.ctx.master.getController("Aufgaben")
        if ab is None:
            raise Refused("This setup has no Aufgaben controller.", code="UnknownJob")
        return ab

    def _job(self, name: str) -> dict:
        try:
            return self._ab.getAufgabenJob(name)
        except Exception:
            raise Refused(f"No saved job {name!r}.", code="UnknownJob") from None

    def _validate(self, name: str, job: dict) -> dict:
        return self._ab.validateAufgabenJob(job)

    def _params(self, p) -> dict:
        return {q["Name"]: _native(q["Value"]) for q in p["Parameters"]}

    # -- commands -------------------------------------------------------------------------------
    @command("ValidateJob")
    async def validate_job(self, p):
        job = await self.io(self._job, p["Name"])
        report = await self.io(self._validate, p["Name"], job)
        findings = [f"{i.get('level', 'issue')}: {i.get('message', i)}"[:1024]
                    for i in report.get("issues", [])]
        unknown = set(self._params(p)) - set((job.get("parameters") or {}))
        findings += [f"error: unknown parameter {n}" for n in sorted(unknown)]
        return {"Valid": bool(report.get("ok")) and not unknown, "Findings": findings,
                "AskFirstSteps": [str(s)[:128] for s in report.get("ask_first", [])]}

    @validator("RunJob")
    def _check(self, p):
        crid = p["ClientRequestId"]
        earlier = self.ctx.runs.by_request(crid) if crid else None
        if earlier is not None:
            if earlier.state in ("running", "paused", "stopping"):
                raise Refused(f"Run {earlier.id} of this request is still running.",
                              code="DuplicateRequest")
            return
        job = self._job(p["Name"])
        report = self._validate(p["Name"], job)
        if not report.get("ok"):
            errors = [i.get("message", "") for i in report.get("issues", [])
                      if i.get("level") == "error"]
            raise Refused("; ".join(errors)[:1000] or "The job is invalid.", code="JobInvalid")
        missing = set(report.get("ask_first", [])) - set(p["AcknowledgedSteps"])
        if missing:
            raise Refused(f"Acknowledge the ask-first steps {sorted(missing)}.",
                          code="StepsNotAcknowledged")

    @command("RunJob", motion=True)
    async def run_job(self, p, run_exec):
        from imswitch.imcontrol.controller.controllers.AufgabenController import (
            StartAufgabenRequest)
        ctx, crid = self.ctx, p["ClientRequestId"]
        earlier = ctx.runs.by_request(crid) if crid else None
        if earlier is not None:
            return {"Run": run_summary(ctx, earlier)}
        job = await self.io(self._job, p["Name"])
        run = await self.io(ctx.runs.create, Kind="job", ClientRequestId=crid,
                            Label=p["Name"][:64], Retention="keep", PerImageAccess=False,
                            AcknowledgedSteps=list(p["AcknowledgedSteps"]),
                            Request={"Name": p["Name"], "Parameters": self._params(p)})
        self.current = (p["Name"], run)
        try:
            request = StartAufgabenRequest(job=job, parameters=self._params(p), confirmed=True)
            started = await self.io(self._ab.startAufgabenJob, request)
            run.meta["JobRunId"] = started.get("run_id")
            state = await self._follow(run_exec, time.monotonic() + p["MaximumDuration"])
        except Exception as e:
            await self.io(ctx.runs.finish, run, "failed",
                          [{"Code": "other", "Message": str(e)[:2048]}])
            raise
        finally:
            self.current = None
        return await self._end(run, state)

    async def _follow(self, run_exec, deadline: float) -> dict:
        while True:
            st = await self.io(self._ab.getAufgabenStatus)
            if st.get("state") not in ("running", "paused"):
                return st
            if time.monotonic() > deadline:
                await self.io(self._ab.abortAufgabenJob, force=True)
                return {**st, "state": "deadline"}
            if self.micro.stage.stop_event.is_set():
                await self.io(self._ab.abortAufgabenJob, force=True)
            run_exec.send({"Progress": self._progress(st)})
            run_exec.update()
            await asyncio.sleep(1.0)

    async def _end(self, run, st: dict) -> dict:
        state = st.get("state")
        final = {"finished": "completed", "aborted": "stopped"}.get(state, "failed")
        message = str(st.get("message") or "")
        errors = [] if final == "completed" else [
            {"Code": "deadline exceeded" if state == "deadline" else
             "stopped" if final == "stopped" else "acquisition failed", "Message": message}]
        await self.io(self.ctx.runs.finish, run, final, errors)
        if state == "deadline":
            raise Refused(f"MaximumDuration passed; job aborted (run {run.id}).",
                          code="DeadlineExceeded")
        if final == "stopped":
            raise Stopped(f"The job was aborted (run {run.id}). {message}")
        if final == "failed":
            raise Refused(f"The job ended {state} (run {run.id}): {message}", code="JobFailed")
        return {"Run": run_summary(self.ctx, run)}

    @command("AnswerJobQuestion")
    async def answer(self, p):
        st = await self.io(self._ab.getAufgabenStatus)
        question = st.get("question")
        if not question:
            raise Refused("The job asks no question.", code="NoQuestionPending")
        buttons = [str(b) for b in question.get("buttons") or []]
        if buttons and p["Answer"] not in buttons:
            raise self.invalid("AnswerJobQuestion", "Answer", f"Answer one of {buttons}.")
        await self.io(self._ab.answerAufgabenQuestion, p["Answer"])
        return {}

    async def _control(self, method: str):
        if not self._ab.isAufgabenRunning():
            raise Refused("No job runs.", code="NoJobRunning")
        await self.io(getattr(self._ab, method))
        return {}

    @command("PauseJob")
    async def pause(self, p):
        return await self._control("pauseAufgabenJob")

    @command("ResumeJob")
    async def resume(self, p):
        return await self._control("resumeAufgabenJob")

    @command("AbortJob")
    async def abort(self, p):
        ab = self.ctx.master.getController("Aufgaben")
        running = ab is not None and ab.isAufgabenRunning()
        if running:
            await self.io(ab.abortAufgabenJob, force=True)
        return {"WasRunning": bool(running)}

    # -- properties -----------------------------------------------------------------------------
    def _progress(self, st: dict) -> dict:
        state = st.get("state", "idle")
        question = st.get("question")
        wire = "waiting for answer" if question else state if state in (
            "running", "paused") else "idle"
        current = self.current
        run = getattr(self._ab, "_run", None)
        timeline = getattr(run, "timeline", []) or []
        done = len({e[1] for e in timeline if len(e) > 2 and e[2] == 0})
        total = len(list(run.job.walk())) if run is not None else 0
        return {"State": wire, "Job": [current[0][:128]] if current else [],
                "RunId": [current[1].id] if current else [],
                "StepsDone": done, "StepsTotal": max(total, done),
                "CurrentStep": str(st.get("node") or "")[:256],
                "Question": [{"Text": str(question.get("text", ""))[:2048],
                              "Choices": [str(b)[:256] for b in question.get("buttons") or []]}]
                if question else []}

    @prop("JobState", period=1.0)
    def job_state(self):
        ab = self.ctx.master.getController("Aufgaben")
        if ab is None:
            return {"State": "unknown", "Job": [], "RunId": [], "StepsDone": 0,
                    "StepsTotal": 0, "CurrentStep": "", "Question": []}
        return self._progress(ab.getAufgabenStatus())

    def _info(self, entry: dict) -> dict:
        key = (entry["name"], _mtime(entry.get("file")))
        if key not in self._cache:
            job = self._ab.getAufgabenJob(entry["name"])
            params = job.get("parameters") or {}
            try:
                ask = self._validate(entry["name"], job).get("ask_first", [])
            except Exception:
                ask = []
            self._cache[key] = {
                "Name": entry["name"][:128],
                "Title": str((job.get("metadata") or {}).get("title") or job.get("name")
                             or entry["name"])[:256],
                "Parameters": [{"Name": n[:128], "Type": TYPES.get(v.get("type"), "String"),
                                "Unit": UNITS.get(v.get("unit"), "Unknown")}
                               for n, v in params.items()],
                "AskFirstSteps": [str(s)[:128] for s in ask]}
        return self._cache[key]

    @prop("Jobs", period=5.0)
    def jobs(self):
        ab = self.ctx.master.getController("Aufgaben")
        if ab is None:
            return []
        out = []
        for entry in ab.listAufgabenJobs():
            try:
                out.append(self._info(entry))
            except Exception:
                continue
        return out


def _mtime(path) -> float:
    try:
        return os.path.getmtime(path) if path else 0.0
    except OSError:
        return 0.0
