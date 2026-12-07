"""Runs of SiLA acquisitions on disk and their index (DP12, IMPLEMENTATION.md 5.4).

``<data>/SiLA/<date>_<RunId>/`` holds the images as OME-Zarr (TCZYX, written through
``storage.NgffImage``): the fields of ImageWells in one NGFF plate, ``plate.ome.zarr`` with
``<row>/<column>/<field>`` image groups (napari-ome-zarr and OMERO open it as a plate), every
other position in a store of its own (``pos_00000.ome.zarr``). Next to them ``run.json``
(request, client request id, sequence, frame, stage offset, objective, pixel size, labware,
retention, errors, state) and ``images.jsonl`` (one ImageRecord per stored image, appended
after the plane was written; its ``Store`` key, never sent over SiLA, names the image group).
``<data>/SiLA/index.json`` keeps the RunSequence counter (not the clock: a Pi's clock jumps)
and the ClientRequestId -> RunId map, so both survive a restart. Runs that were active at a
restart are marked interrupted. No path ever leaves this module in a SiLA response.
"""
import json
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

TERMINAL = ("completed", "failed", "stopped", "interrupted")
ACTIVE = ("running", "paused", "stopping")
PLATE = "plate.ome.zarr"


def well_row_col(name: str) -> Optional[Tuple[int, int]]:
    """Row and column index from 0 of a well name: "B3" -> (1, 2), "AA12" -> (26, 11).

    Rows as NGFF names them (``storage._row_name``: A..Z, AA, AB, ...); None if not a well name.
    """
    m = re.fullmatch(r"([A-Za-z]+)0*([1-9][0-9]*)", (name or "").strip())
    if not m:
        return None
    row = 0
    for letter in m.group(1).upper():
        row = row * 26 + ord(letter) - 64
    return row - 1, int(m.group(2)) - 1


def _write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
    os.replace(tmp, path)


def _size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class Run:
    """One run: its metadata (``meta``, the content of run.json) and its images."""

    def __init__(self, folder: str, meta: dict):
        self.folder = folder
        self.meta = meta
        self.records: List[dict] = []
        self._stores: Dict[int, object] = {}
        self._paths: Dict[int, str] = {}      # position -> image group below the run folder
        self._plate = None                     # storage.NgffPlate of an ImageWells run
        self._mutex = threading.Lock()
        self.fetched = set()            # image indices fetched at least once (eviction)
        self.last_fetch = 0.0

    @property
    def id(self) -> str:
        return self.meta["RunId"]

    @property
    def state(self) -> str:
        return self.meta["State"]

    def save(self) -> None:
        _write_json(os.path.join(self.folder, "run.json"), self.meta)

    def load_records(self) -> None:
        path = os.path.join(self.folder, "images.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.records = [json.loads(line) for line in f if line.strip()]

    # -- writing --------------------------------------------------------------------------------
    def _store(self, record: dict, n_channels: int, n_z: int, frame: np.ndarray,
               pixel_size_um, channel_names, origin_um, bit_depth):
        from imswitch.imcontrol.model.aufgaben.storage import ImageSpec, NgffImage
        position = record["PositionIndex"]
        if position not in self._stores:
            h, w = frame.shape[:2]
            samples = 3 if frame.ndim == 3 and frame.shape[-1] == 3 else 1
            names = [f"{c}_rgb_{s}" for c in channel_names for s in "rgb"] if samples == 3 \
                else list(channel_names)
            spec = ImageSpec(shape=(1, n_channels * samples, n_z, h, w), dtype=str(frame.dtype),
                             pixel_size_um=pixel_size_um, origin_um=origin_um,
                             channel_names=names,
                             name=record.get("Label") or f"pos_{position:05d}",
                             bit_depth=bit_depth, z_step_um=self.meta.get("ZStep") or 1.0,
                             annotations={"sila_run": self.id, "frame": "device",
                                          "stage_offset": self.meta.get("StageOffset")})
            well = well_row_col((record.get("Well") or [""])[0])
            if well is not None:
                group, self._paths[position] = self._plate_field(*well)
                self._stores[position] = NgffImage(group, spec)
            else:
                self._paths[position] = f"pos_{position:05d}.ome.zarr"
                self._stores[position] = NgffImage.create(
                    os.path.join(self.folder, self._paths[position]), spec)
        return self._stores[position]

    def _plate_field(self, row: int, col: int):
        """The next field group of a well in the run's plate, and its path below the folder.

        Fields are numbered per well in the order they are taken (ImageWells: row by row of
        the field grid); a well taken twice gets further fields, nothing is overwritten.
        """
        from imswitch.imcontrol.model.aufgaben.storage import NgffPlate, _row_name
        if self._plate is None:
            load = next((lab.get("LoadName") for lab in self.meta.get("Labware") or []
                         if lab.get("LoadName")), None)
            self._plate = NgffPlate(os.path.join(self.folder, PLATE), load or "plate")
        field = len(self._plate.wells.get((row, col), []))
        group = self._plate.field_group(row, col, field)
        return group, f"{PLATE}/{_row_name(row)}/{col + 1}/{field}"

    def add_image(self, frame: np.ndarray, record: dict, n_channels: int, n_z: int,
                  channel_names, pixel_size_um, origin_um, bit_depth) -> dict:
        """Write one plane, then index its record (visible only after the write)."""
        with self._mutex:
            store = self._store(record, n_channels, n_z, frame, pixel_size_um,
                                channel_names, origin_um, bit_depth)
            c, z = record["ChannelIndex"], record["ZIndex"]
            if frame.ndim == 3 and frame.shape[-1] == 3:
                for k in range(3):
                    store.write(frame[..., k], 0, c * 3 + k, z)
            else:
                store.write(frame, 0, c, z)
            record = {**record, "ImageIndex": len(self.records),
                      "Store": self._paths[record["PositionIndex"]]}
            with open(os.path.join(self.folder, "images.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
            self.records.append(record)
            self.meta["ImagesStored"] = len(self.records)
            return record

    def close_stores(self) -> None:
        with self._mutex:
            for store in self._stores.values():
                try:
                    store.finalize(max_levels=1)
                except Exception:
                    pass
            self._stores.clear()

    # -- reading --------------------------------------------------------------------------------
    def _array(self, record: dict):
        """Full-resolution array of a record's image (runs before "Store": pos_<n>)."""
        import zarr
        rel = record.get("Store") or f"pos_{record['PositionIndex']:05d}.ome.zarr"
        return zarr.open_group(os.path.join(self.folder, *rel.split("/")), mode="r")["0"]

    def plane(self, record: dict) -> np.ndarray:
        arr = self._array(record)
        c, z = record["ChannelIndex"], record["ZIndex"]
        if record.get("SamplesPerPixel", 1) == 3:
            return np.stack([arr[0, c * 3 + k, z] for k in range(3)], axis=-1)
        return np.asarray(arr[0, c, z])

    def shape(self, record: dict) -> tuple:
        return (record["Height"], record["Width"])


class RunIndex:
    def __init__(self, data_dir: str, policy, server_uuid: str = ""):
        self.root = os.path.join(data_dir, "SiLA")
        os.makedirs(self.root, exist_ok=True)
        self._policy = policy
        self._server = server_uuid
        self._mutex = threading.RLock()
        self._index_path = os.path.join(self.root, "index.json")
        self.sequence = 0
        self.requests: Dict[str, str] = {}
        self.runs: Dict[str, Run] = {}
        self._load()

    def _load(self) -> None:
        if os.path.exists(self._index_path):
            try:
                with open(self._index_path, encoding="utf-8") as f:
                    data = json.load(f)
                self.sequence = int(data.get("sequence", 0))
                self.requests = dict(data.get("requests") or {})
            except (OSError, ValueError):
                pass
        for name in sorted(os.listdir(self.root)):
            meta_path = os.path.join(self.root, name, "run.json")
            if not os.path.exists(meta_path):
                continue
            try:
                with open(meta_path, encoding="utf-8") as f:
                    run = Run(os.path.join(self.root, name), json.load(f))
            except (OSError, ValueError):
                continue
            run.load_records()
            if run.state in ACTIVE:
                run.meta["State"] = "interrupted"
                run.meta["EndedAt"] = time.time()
                run.meta.setdefault("Errors", []).append(
                    {"Code": "interrupted", "Message": "ImSwitch stopped during the run."})
                run.save()
            self.sequence = max(self.sequence, int(run.meta.get("RunSequence", 0)))
            self.runs[run.id] = run

    def _save_index(self) -> None:
        _write_json(self._index_path, {"sequence": self.sequence, "requests": self.requests})

    def create(self, **meta) -> Run:
        with self._mutex:
            self.sequence += 1
            run_id = str(uuid.uuid4())
            folder = os.path.join(self.root, f"{datetime.now():%Y%m%d}_{run_id}")
            os.makedirs(folder)
            base = {"RunId": run_id, "RunSequence": self.sequence, "Origin": "sila",
                    "State": "running", "StartedAt": time.time(), "EndedAt": None,
                    "ImagesStored": 0, "PositionsDone": 0, "Errors": [], "frame": "device",
                    "Server": self._server, "Evicted": False}
            run = Run(folder, {**base, **meta})
            run.save()
            self.runs[run_id] = run
            crid = meta.get("ClientRequestId") or ""
            if crid:
                self.requests[crid] = run_id
            self._save_index()
            self._trim()
            return run

    def finish(self, run: Run, state: str, errors: List[dict] = ()) -> None:
        run.close_stores()
        with self._mutex:
            run.meta["State"] = state
            run.meta["EndedAt"] = time.time()
            run.meta["Errors"] = list(run.meta.get("Errors") or []) + list(errors)
            if run.meta.get("Retention") == "evictable":
                run.meta["RetainedUntil"] = time.time() + self._policy.evictable_hours * 3600
            run.save()

    def get(self, run_id: str) -> Optional[Run]:
        return self.runs.get(run_id)

    def by_request(self, crid: str) -> Optional[Run]:
        run_id = self.requests.get(crid)
        return self.runs.get(run_id) if run_id else None

    def ordered(self) -> List[Run]:
        return sorted(self.runs.values(), key=lambda r: -int(r.meta["RunSequence"]))

    def active(self) -> Optional[Run]:
        return next((r for r in self.ordered() if r.state in ACTIVE), None)

    def last_ended(self) -> Optional[Run]:
        return next((r for r in self.ordered() if r.state in TERMINAL), None)

    def delete(self, run: Run) -> int:
        with self._mutex:
            freed = _size(run.folder)
            shutil.rmtree(run.folder, ignore_errors=True)
            self.runs.pop(run.id, None)
            self.requests = {k: v for k, v in self.requests.items() if v != run.id}
            self._save_index()
            return freed

    def evict(self, run: Run) -> int:
        """Delete the images of an evictable run; its summary stays readable."""
        freed = 0
        for name in os.listdir(run.folder):
            if name.endswith(".ome.zarr"):
                path = os.path.join(run.folder, name)
                freed += _size(path)
                shutil.rmtree(path, ignore_errors=True)
        run.meta["Evicted"] = True
        run.save()
        return freed

    def janitor(self) -> int:
        """Evict evictable runs whose images were each fetched once or whose time is up;
        never while a fetch of the run ran in the last 60 s."""
        freed, now = 0, time.time()
        for run in list(self.runs.values()):
            m = run.meta
            if m.get("Retention") != "evictable" or m.get("Evicted") or run.state not in TERMINAL:
                continue
            if now - run.last_fetch < 60:
                continue
            all_fetched = run.records and len(run.fetched) >= len(run.records)
            if all_fetched or now > float(m.get("RetainedUntil") or now + 1):
                freed += self.evict(run)
        return freed

    def _trim(self) -> None:
        """Keep at most sila2.runRetention runs in the index (oldest ended runs go)."""
        ended = [r for r in self.ordered() if r.state in TERMINAL]
        for run in ended[self._policy.run_retention:]:
            self.runs.pop(run.id, None)

    def evictable_bytes(self) -> int:
        return sum(_size(r.folder) for r in self.runs.values()
                   if r.meta.get("Retention") == "evictable" and not r.meta.get("Evicted"))

    def free_bytes(self) -> int:
        try:
            return int(shutil.disk_usage(self.root).free)
        except OSError:
            return 0

    def files(self, run: Run) -> List[str]:
        out = []
        for root, _, files in os.walk(run.folder):
            out += [os.path.join(root, f) for f in sorted(files)]
        return out
