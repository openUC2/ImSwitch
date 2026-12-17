"""STORMReconController endpoints for stored runs: list them, localize them again (here or in
webSMLM), and report on their quality and drift."""
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import HTTPException

from imswitch.imcommon.model import APIExport, dirtools
from imswitch.imcontrol.controller.busy import busy_reasons
from imswitch.imcontrol.model import smlm_report
from imswitch.imcontrol.model.aufgaben.storage import save_image
from imswitch.imcontrol.model.smlm import MAX_CANVAS, LiveLocalization
from imswitch.imcontrol.model.smlm_replay import StackReplay
from imswitch.imcontrol.model.storm_models import STORMReanalysisRequest
from imswitch.imcontrol.model.websmlm import BRIDGE

STACKS = ("*.ome.tiff", "*.ome.tif", "*.tif", "*.tiff", "*.zarr")
DERIVED = ("_reconstruction", "_corrected")


class RunsApiMixin:

    def _init_runs(self):
        self._report: Dict[str, Any] = {"state": "idle", "run": None, "error": None}
        self._reporter: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ paths
    @staticmethod
    def _data_folder() -> Path:
        return Path(dirtools.UserFileDirs.getValidatedDataPath()).resolve()

    def _stored(self, path: str) -> Path:
        """An existing path inside the data folder, given absolute or relative to it."""
        base = self._data_folder()
        for found in (base / path.lstrip("/\\"), Path(path)):
            found = found.resolve()
            if found.is_relative_to(base) and found.exists():
                return found
        raise HTTPException(status_code=404, detail=f"{path} is not in the data folder.")

    @staticmethod
    def _stack_of(path: Path) -> Optional[Path]:
        if path.suffix.lower() in (".tif", ".tiff", ".zarr"):
            return path
        for pattern in STACKS:
            for found in sorted(path.glob(pattern)):
                if not found.name.split(".")[0].endswith(DERIVED):
                    return found
        return None

    @APIExport(runInThreadpool=True)
    def listSTORMRuns(self, limit: int = 30) -> List[Dict[str, Any]]:
        """The newest runs below ``<data>/STORMController``: ``name``, ``folder`` (below the data
        folder), ``stack`` (raw frames, or None), ``frames``, ``localizations``, ``quality`` (the
        numbers of ``analyseSTORMRun``, or None) and ``picture`` (below the data folder)."""
        base, runs = self._data_folder(), []
        folders = [f for f in (base / "STORMController").glob("*") if f.is_dir()]
        for folder in sorted(folders, key=lambda f: f.name, reverse=True)[:max(1, limit)]:
            run = _read_json(folder / f"{folder.name}_storm.json")
            stack = self._stack_of(folder)
            picture = folder / f"{folder.name}_quality.png"
            runs.append({
                "name": folder.name, "folder": f"/{folder.relative_to(base).as_posix()}",
                "stack": stack.name if stack else None,
                "frames": run.get("recording", {}).get("written"),
                "localizations": run.get("analysis", {}).get("localizations"),
                "quality": _read_json(folder / f"{folder.name}_quality.json") or None,
                "picture": f"/{picture.relative_to(base).as_posix()}" if picture.exists()
                else None})
        return runs

    # ------------------------------------------------------------------ again
    @APIExport(requestType="POST")
    def startSTORMReanalysis(self, request: STORMReanalysisRequest) -> Dict[str, Any]:
        """Localize a stored recording again, here and/or in a connected webSMLM page, with every
        frame, as fast as both can follow. Runs like an acquisition (same status, stop and
        pictures) but uses neither camera nor light. The new table and picture go into
        ``analysis_<date>`` next to the stack; the recording is not touched."""
        with self._start_lock:
            others = busy_reasons(self._master, self._logger)
            if others:
                raise HTTPException(status_code=409, detail=f"Refused: {', '.join(others)}.")
            if not (request.process_locally or request.websmlm):
                raise HTTPException(status_code=400, detail="Nothing to localize with.")
            stack = self._stack_of(self._stored(request.path))
            if stack is None:
                raise HTTPException(status_code=404, detail="This run has no raw frames.")
            if request.processing_parameters is not None:
                self._settings = request.processing_parameters
            waits = []
            replay = StackReplay(stack, self._on_frames,
                                 lambda: not any(wait() for wait in waits))
            pixel_nm = float(self._settings.pixel_size_nm or replay.stack.pixel_nm
                             or self._pixel_nm(self._detector(None)))
            folder = live = None
            if request.process_locally:
                folder = stack.parent / f"analysis_{time.strftime('%Y%m%d_%H%M%S')}"
                folder.mkdir()
                live = LiveLocalization(self._settings, pixel_nm,
                                        folder / f"{folder.name}_locs.csv")
                waits.append(lambda: live.full)
            if request.websmlm:
                waits.append(_page_is_behind(timeout_s=60))
            self._launch(replay, live, folder, f"{stack.name.split('.')[0]} (again)")
            return {"success": True, "session_id": self._session, "frames": replay.n_frames,
                    "data_directory": str(folder) if folder else None}

    # ------------------------------------------------------------------ quality
    @APIExport(requestType="POST")
    def analyseSTORMRun(self, path: str) -> Dict[str, Any]:
        """Measure the quality and drift of a run folder or localization table, in the
        background; ``getSTORMRunAnalysis`` tells when it is done.

        Writes next to the table: ``*_quality.json`` and ``*_quality.png`` (blinking, photons,
        width, drift, resolution before and after), ``*_drift.csv`` (nm over frames),
        ``*_corrected.csv`` (the table without the drift) and ``*_corrected.ome.tiff``.
        """
        place = self._stored(path)
        table = place if place.is_file() else next(
            (p for p in smlm_report.find_runs(place) if p.suffix.lower() == ".csv"), None)
        if table is None:
            raise HTTPException(status_code=404, detail="There is no localization table: "
                                                        "localize the run first.")
        if self._reporter is not None and self._reporter.is_alive():
            raise HTTPException(status_code=409, detail=f"Still measuring {self._report['run']}.")
        self._report = {"state": "running", "run": table.parent.name, "error": None}
        self._reporter = threading.Thread(target=self._make_report, args=(table, self._report),
                                          name="STORMReport", daemon=True)
        self._reporter.start()
        return self.getSTORMRunAnalysis()

    @APIExport()
    def getSTORMRunAnalysis(self) -> Dict[str, Any]:
        """The running or last ``analyseSTORMRun``: ``state`` (idle, running, done, error),
        ``run``, ``numbers`` (nm; ``findings`` in words) and ``picture``, the PNG below the
        data folder (served at ``/imswitch/data``)."""
        return dict(self._report)

    def _make_report(self, table: Path, report: Dict[str, Any]) -> None:
        try:
            result = smlm_report.analyse_path(table)
            name = table.stem.replace("_locs", "")

            def beside(suffix):
                return table.with_name(name + suffix)
            smlm_report.save_trace(beside("_drift.csv"), result["trace"])
            smlm_report.save_corrected(beside("_corrected.csv"), result,
                                       smlm_report.read_table(table))
            self._save_corrected_picture(beside("_corrected.ome.tiff"), result["corrected"])
            beside("_quality.png").write_bytes(smlm_report.figure(name, result))
            beside("_quality.json").write_text(json.dumps(result["numbers"], indent=1), "utf-8")
            picture = beside("_quality.png").relative_to(self._data_folder())
            report.update(state="done", numbers=result["numbers"],
                          picture=f"/{picture.as_posix()}")
        except Exception as e:
            self._logger.error("STORM report failed", exc_info=True)
            report.update(state="error", error=f"{type(e).__name__}: {e}")

    def _save_corrected_picture(self, path: Path, points: np.ndarray) -> None:
        if not len(points):
            return
        low, high = np.percentile(points, (0.5, 99.5), axis=0)
        span = high - low
        pixel = max(self._settings.super_resolution_pixel_size_nm,
                    float(span.max()) / MAX_CANVAS)
        shape = tuple(int(n) + 1 for n in span[::-1] / pixel)
        index = np.floor((points - low) / pixel).astype(int)[:, ::-1]
        inside = ((index >= 0) & (index < shape)).all(axis=1)
        image = np.bincount(np.ravel_multi_index(index[inside].T, shape),
                            minlength=shape[0] * shape[1]).reshape(shape)
        save_image(str(path), np.minimum(image, 65535).astype(np.uint16), axes="YX",
                   pixel_size_um=pixel / 1000)


def _page_is_behind(timeout_s: float):
    """``() -> bool``: webSMLM has enough to do, or may still connect."""
    deadline = time.monotonic() + timeout_s
    return lambda: BRIDGE.full if BRIDGE.connected else time.monotonic() < deadline


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
