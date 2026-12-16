"""RunDataController: runs, records, client-paced image fetch, stacks, previews, stitched
images and exports (DP12-DP14). Large binaries only from unobservable commands; slow work in
observable Prepare commands with small results."""
import os

import numpy as np

from ...io import images
from ...io.errors import Refused
from ...io.prepared import zip_parts
from ...io.runs import ACTIVE
from ..binaries import pending_bytes
from ..binding import FeatureImpl, command, from_epoch, prop, validator
from .runview import record_out, run_summary

MIB = 1024 * 1024
INLINE = 2 * MIB
PAGE_INLINE = 3 * MIB


class RunDataControllerImpl(FeatureImpl):
    IDENTIFIER = "RunDataController"
    LOCKED = ("DeleteRun",)

    @property
    def runs(self):
        return self.ctx.runs

    def _run(self, run_id: str, images_needed: bool = False):
        run = self.runs.get(run_id)
        if run is None:
            raise Refused(f"No run {run_id}.", code="UnknownRun")
        if images_needed and run.meta.get("Evicted"):
            raise Refused(f"The images of run {run_id} were evicted.", code="RunEvicted")
        return run

    def _record(self, run, index: int) -> dict:
        if not 0 <= index < len(run.records):
            raise Refused(f"Run {run.id} has {len(run.records)} images; no image {index}.",
                          code="ImageNotAvailable")
        return run.records[index]

    def _backlog(self, extra: int = 0) -> None:
        pending = pending_bytes(getattr(self.ctx, "sila_server", None))
        if pending + 2 * extra > self.policy.max_pending_binary_bytes:
            raise Refused(f"{pending} bytes wait for download; fetch or retry later.",
                          code="TransferBacklogFull")

    def _image(self, run, rec, bits: int, edge: int) -> bytes:
        size = images.output_bytes((rec["Height"], rec["Width"]), edge, bits,
                                   rec.get("SamplesPerPixel", 1))
        if size > self.policy.max_binary_bytes:
            raise Refused(f"The image would have {size} bytes.", code="ResultTooLarge")
        plane = run.plane(rec)
        px = (rec.get("PixelSize") or [None])[0]
        data = images.output_image(
            plane, edge, bits, rec.get("BitDepth") or 16, px,
            origin_um=(rec["Position"]["X"], rec["Position"]["Y"], rec["Position"]["Z"]),
            channel_names=[rec["Channel"]["Illumination"]], name=f"image_{rec['ImageIndex']}",
            annotations={"frame": "device", "sila_run": run.id, "image": rec["ImageIndex"]})[0]
        run.fetched.add(rec["ImageIndex"])
        return data

    def _page(self, run, offset, count, from_end, bits, edge) -> dict:
        import time
        run.last_fetch = time.time()
        stored = len(run.records)
        indices = [stored - 1 - i for i in range(offset, offset + count)] if from_end \
            else list(range(offset, offset + count))
        indices = [i for i in indices if 0 <= i < stored]
        out, inline, transferred = [], 0, 0
        for i in indices:
            rec = run.records[i]
            data = self._image(run, rec, bits, edge)
            small = len(data) <= INLINE
            if out and ((small and inline + len(data) > PAGE_INLINE) or
                        (not small and transferred + len(data) > self.policy.max_binary_bytes)):
                break
            inline += len(data) if small else 0
            transferred += 0 if small else len(data)
            out.append({"Record": record_out(rec), "Data": data})
        return {"RunId": run.id, "Images": out, "NextOffset": offset + len(out),
                "ImagesStored": stored, "RunState": run.state}

    # -- runs -----------------------------------------------------------------------------------
    @command("ListRuns")
    async def list_runs(self, p):
        ordered = self.runs.ordered()
        page = ordered[p["Offset"]:p["Offset"] + p["Count"]]
        return {"Runs": [run_summary(self.ctx, r) for r in page], "Total": len(ordered)}

    @command("GetRun")
    async def get_run(self, p):
        return {"Run": run_summary(self.ctx, self._run(p["RunId"]))}

    @command("GetRunByClientRequestId")
    async def get_by_request(self, p):
        run = self.runs.by_request(p["ClientRequestId"])
        if run is None:
            raise Refused(f"No run for request {p['ClientRequestId']!r}.", code="UnknownRun")
        return {"Run": run_summary(self.ctx, run)}

    @command("ListImages")
    async def list_images(self, p):
        run = self._run(p["RunId"])
        recs = run.records[p["Offset"]:p["Offset"] + p["Count"]]
        return {"Images": [record_out(r) for r in recs], "ImagesStored": len(run.records),
                "NextOffset": p["Offset"] + len(recs)}

    # -- fetch ----------------------------------------------------------------------------------
    @command("FetchImage")
    async def fetch_image(self, p):
        self._backlog()
        run = self._run(p["RunId"], True)
        rec = self._record(run, p["ImageIndex"])
        data = await self.io(self._image, run, rec, p["OutputBitDepth"], p["MaximalEdgeLength"])
        return {"Image": {"Record": record_out(rec), "Data": data}}

    @command("FetchImages")
    async def fetch_images(self, p):
        self._backlog()
        run = self._run(p["RunId"], True)
        return await self.io(self._page, run, p["Offset"], p["Count"], p["FromEnd"],
                             p["OutputBitDepth"], p["MaximalEdgeLength"])

    @command("FetchLastRunImages")
    async def fetch_last(self, p):
        self._backlog()
        run = self.runs.last_ended()
        if run is None:
            raise Refused("No run has ended yet.", code="NoEndedRun")
        if run.meta.get("Evicted"):
            raise Refused(f"The images of run {run.id} were evicted.", code="RunEvicted")
        return await self.io(self._page, run, p["Offset"], p["Count"], p["FromEnd"],
                             p["OutputBitDepth"], p["MaximalEdgeLength"])

    def _stack(self, run, position: int, bits: int, edge: int):
        recs = [r for r in run.records if r["PositionIndex"] == position]
        if not recs:
            raise Refused(f"Run {run.id} has no images at position {position}.",
                          code="ImageNotAvailable")
        n_c = max(r["ChannelIndex"] for r in recs) + 1
        n_z = max(r["ZIndex"] for r in recs) + 1
        size = images.output_bytes((n_c, n_z, recs[0]["Height"], recs[0]["Width"]), edge, bits)
        if size > self.policy.max_binary_bytes:
            raise Refused(f"The stack would have {size} bytes.", code="ResultTooLarge")
        n = images.block_factor(recs[0]["Height"], recs[0]["Width"], edge)
        planes = {}
        for r in recs:
            plane = images.to_bit_depth(images.reduce(run.plane(r), n), bits,
                                        r.get("BitDepth") or 16)
            planes[(r["ChannelIndex"], r["ZIndex"])] = plane
            run.fetched.add(r["ImageIndex"])
        first = next(iter(planes.values()))
        stack = np.zeros((n_c, n_z) + first.shape, dtype=first.dtype)
        for (c, z), plane in planes.items():
            stack[c, z] = plane
        px = (recs[0].get("PixelSize") or [None])[0]
        zstep = run.meta.get("ZStep") or 1.0
        names = [next(r["Channel"]["Illumination"] for r in recs if r["ChannelIndex"] == c)
                 for c in range(n_c)]
        pos = recs[0]["Position"]
        data = images.ome_tiff(stack, "CZYXS" if stack.ndim == 5 else "CZYX",
                               pixel_size_um=px * n if px else None, z_step_um=zstep,
                               origin_um=(pos["X"], pos["Y"], pos["Z"]), channel_names=names,
                               bit_depth=bits if bits == 8 else recs[0].get("BitDepth"),
                               name=f"position_{position}",
                               annotations={"frame": "device", "sila_run": run.id})
        return data, recs

    @command("FetchPositionStack")
    async def fetch_stack(self, p):
        self._backlog()
        run = self._run(p["RunId"], True)
        data, recs = await self.io(self._stack, run, p["PositionIndex"], p["OutputBitDepth"],
                                   p["MaximalEdgeLength"])
        return {"Stack": data, "Records": [record_out(r) for r in recs]}

    @command("FetchPreview")
    async def fetch_preview(self, p):
        run = self._run(p["RunId"], True)
        rec = self._record(run, p["ImageIndex"])
        data = (await self.io(images.jpeg, run.plane(rec), p["MaximalEdgeLength"], INLINE))[0]
        return {"Preview": data}

    # -- prepared -------------------------------------------------------------------------------
    def _stitch(self, run, position: int, channel: int, level: int) -> str:
        recs = [r for r in run.records if r["PositionIndex"] == position]
        if not recs:
            raise Refused("No images at that position.", code="ImageNotAvailable")
        well = (recs[0].get("Well") or [None])[0]
        tiles = [r for r in run.records if r["ChannelIndex"] == channel and r["ZIndex"] == 0
                 and ((r.get("Well") or [None])[0] == well if well else
                      r["PositionIndex"] == position)]
        px = (tiles[0].get("PixelSize") or [None])[0] if tiles else None
        if not tiles or not px:
            raise Refused("No tiles with a calibrated pixel size.", code="ImageNotAvailable")
        scale = 2 ** level
        xs = [t["Position"]["X"] for t in tiles]
        ys = [t["Position"]["Y"] for t in tiles]
        h, w = tiles[0]["Height"], tiles[0]["Width"]
        width = int((max(xs) - min(xs)) / px + w) // scale + 1
        height = int((max(ys) - min(ys)) / px + h) // scale + 1
        if width * height * 2 > self.policy.max_binary_bytes:
            raise Refused(f"The stitched image would be {width} x {height} pixels; use a higher "
                          "Level.", code="ResultTooLarge")
        canvas = np.zeros((height, width), dtype=np.uint16)
        for t in tiles:
            plane = np.asarray(run.plane(t))
            plane = plane.mean(axis=-1) if plane.ndim == 3 else plane
            small = plane[::scale, ::scale]
            x0 = int((t["Position"]["X"] - min(xs)) / px) // scale
            y0 = int((t["Position"]["Y"] - min(ys)) / px) // scale
            hh, ww = min(small.shape[0], height - y0), min(small.shape[1], width - x0)
            canvas[y0:y0 + hh, x0:x0 + ww] = small[:hh, :ww]
        pid, folder = self.ctx.prepared.new()
        path = os.path.join(folder, "stitched.ome.tif")
        with open(path, "wb") as f:
            f.write(images.ome_tiff(canvas, "YX", pixel_size_um=px * scale,
                                    origin_um=(min(xs) - w * px / 2, min(ys) - h * px / 2, None),
                                    name=f"stitched_{well or position}",
                                    annotations={"frame": "device", "sila_run": run.id}))
        self.ctx.prepared.add(pid, [path])
        return pid

    @validator("PrepareStitchedImage")
    def _v_stitch(self, p):
        self._run(p["RunId"], True)

    @command("PrepareStitchedImage")
    async def prepare_stitched(self, p, run_exec):
        run = self._run(p["RunId"], True)
        run_exec.update(0.1)
        pid = await self.io(self._stitch, run, p["PositionIndex"], p["ChannelIndex"],
                            p["Level"])
        item = self.ctx.prepared.get(pid)
        return {"PreparedId": pid, "Bytes": max(1, item["bytes"]),
                "ExpiresAt": from_epoch(item["expires"])}

    @command("FetchStitchedImage")
    async def fetch_stitched(self, p):
        item = self.ctx.prepared.get(p["PreparedId"])
        if item is None:
            raise Refused("The prepared image expired or does not exist.",
                          code="PreparedExpired")
        self._backlog(item["bytes"])
        with open(item["files"][0], "rb") as f:
            return {"Image": f.read()}

    @validator("PrepareExport")
    def _v_export(self, p):
        run = self._run(p["RunId"], True)
        if run.state in ACTIVE:
            raise Refused(f"Run {run.id} is still running.", code="RunStillRunning")

    @command("PrepareExport")
    async def prepare_export(self, p, run_exec):
        run = self._run(p["RunId"], True)
        pid, folder = self.ctx.prepared.new()
        run_exec.update(0.1)
        parts = await self.io(zip_parts, self.runs.files(run), run.folder, folder,
                              p["PartSize"])
        item = self.ctx.prepared.add(pid, parts)
        return {"PreparedId": pid, "PartCount": len(parts), "TotalBytes": max(1, item["bytes"]),
                "ExpiresAt": from_epoch(item["expires"])}

    @command("FetchExportPart")
    async def fetch_part(self, p):
        item = self.ctx.prepared.get(p["PreparedId"])
        if item is None:
            raise Refused("The export expired or does not exist.", code="PreparedExpired")
        if p["Part"] >= len(item["files"]):
            raise self.invalid("FetchExportPart", "Part",
                               f"The export has {len(item['files'])} parts.")
        self._backlog(os.path.getsize(item["files"][p["Part"]]))
        with open(item["files"][p["Part"]], "rb") as f:
            return {"Archive": f.read()}

    @validator("DeleteRun")
    def _v_delete(self, p):
        run = self._run(p["RunId"])
        if run.state in ACTIVE:
            raise Refused(f"Run {run.id} is still running.", code="RunStillRunning")
        if run.meta.get("Origin") != "sila":
            raise Refused("Only runs a SiLA client started can be deleted.",
                          code="RunNotDeletable")

    @command("DeleteRun")
    async def delete_run(self, p, run_exec):
        run = self.runs.get(p["RunId"])
        freed = await self.io(self.runs.delete, run) if run is not None else 0
        return {"FreedBytes": int(freed)}

    # -- properties -----------------------------------------------------------------------------
    @prop("ActiveRun", period=0.5)
    def active(self):
        run = self.runs.active() if self.runs else None
        return [run_summary(self.ctx, run)] if run else []

    @prop("LastEndedRun", period=0.5)
    def last_ended(self):
        run = self.runs.last_ended() if self.runs else None
        return [run_summary(self.ctx, run)] if run else []

    @prop("StorageStatus", period=5.0)
    def storage(self):
        return {"FreeBytes": self.runs.free_bytes(), "RunsStored": len(self.runs.runs),
                "EvictableBytes": self.runs.evictable_bytes(),
                "PendingBinaryBytes": pending_bytes(getattr(self.ctx, "sila_server", None))}
