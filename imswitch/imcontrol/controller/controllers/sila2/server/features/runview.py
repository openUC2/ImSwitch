"""RunSummary, ImageRecord and ImagePreview as the features return them."""
from ..binding import from_epoch

MIB = 1024 * 1024
RESPONSE_BUDGET = 3 * MIB
RECORD_KEYS = ("RunId", "ImageIndex", "PositionIndex", "Label", "Well", "Field", "ChannelIndex",
               "ZIndex", "Channel", "Position", "FocusOutcome", "Width", "Height", "BitDepth",
               "SamplesPerPixel", "Binning", "PixelSize", "DisplayMinimum", "DisplayMaximum",
               "Objective", "AcquiredAt")


def _opt_time(value):
    return [from_epoch(value)] if value else []


def run_summary(ctx, run) -> dict:
    m = run.meta
    url = []
    if ctx.policy.publish_http_url and m.get("DataUrl"):
        url = [m["DataUrl"]]
    return {
        "RunId": m["RunId"], "RunSequence": int(m["RunSequence"]),
        "ClientRequestId": m.get("ClientRequestId") or "", "Label": (m.get("Label") or "")[:64],
        "Kind": m.get("Kind", "unknown"), "Origin": m.get("Origin", "sila"),
        "State": m["State"], "StartedAt": from_epoch(m["StartedAt"]),
        "EndedAt": _opt_time(m.get("EndedAt")),
        "PositionsTotal": int(m.get("PositionsTotal") or 0),
        "PositionsDone": int(m.get("PositionsDone") or 0),
        "ImagesExpected": int(m.get("ImagesExpected") or 0),
        "ImagesStored": len(run.records),
        "Labware": list(m.get("Labware") or [])[:1],
        "Objective": list(m.get("Objective") or [])[:1],
        "PixelSize": list(m.get("PixelSize") or [])[:1],
        "PerImageAccess": bool(m.get("PerImageAccess", True)) and not m.get("Evicted", False),
        "Retention": m.get("Retention", "keep"),
        "RetainedUntil": _opt_time(m.get("RetainedUntil")),
        "Orientation": list(m.get("Orientation") or [])[:1],
        "DataUrl": url,
        "Errors": [{"Code": e.get("Code", "other"), "Message": str(e.get("Message", ""))[:2048]}
                   for e in m.get("Errors") or []],
    }


def record_out(rec: dict) -> dict:
    out = {k: rec[k] for k in RECORD_KEYS if k in rec}
    out["AcquiredAt"] = from_epoch(rec["AcquiredAt"])
    out["Label"] = (out.get("Label") or "")[:64]
    return out


def preview_out(rec: dict, jpeg, status: str) -> dict:
    return {"Record": record_out(rec), "Preview": [jpeg] if jpeg else [], "PreviewStatus": status}


def budgeted(previews) -> list:
    """Acquisition response: previews until the response holds 3 MiB, then records only."""
    out, used = [], 0
    for rec, jpeg, status in previews:
        size = len(jpeg or b"") + 2048
        if jpeg and used + size > RESPONSE_BUDGET:
            out.append(preview_out(rec, None, "budget exceeded"))
            used += 2048
            continue
        used += size
        out.append(preview_out(rec, jpeg, status))
    return out
