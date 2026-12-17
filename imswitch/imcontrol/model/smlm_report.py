"""Quality and drift of STORM recordings, one or a whole folder of them.

    python -m imswitch.imcontrol.model.smlm_report <folder or file> [...] [--out report]

Every run found below the folders gets one picture and one row: how much blinked and whether
it faded, photons, precision, width of the spots over time (focus), drift and how well it is
known, resolution (FRC) before and after the drift correction, and a few words on what limits it.
``index.html`` shows all runs, ``runs.csv`` has the numbers. Nothing in the run folders is changed.

A run is a localization table (``*_locs.csv`` of the STORM app, or any CSV with ThunderSTORM's
column names) or a raw stack (``*.ome.tiff``), which is localized first. Lengths are nm.
"""
import argparse
import base64
import html
import io
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .smlm import (BACKGROUND, CSV_HEADER, FRAME, PHOTONS, PRECISION, SIGMA, X, Y,
                   LocalizationSettings, Localizer)
from .smlm_drift import halves_disagree, interpolate, overlap_drift

log = logging.getLogger(__name__)

# ThunderSTORM's names (Picasso and webSMLM export them too), without the units
NAMES = {"frame": "frame", "x": "x", "y": "y", "sigma": "sigma", "sigma1": "sigma",
         "intensity": "photons", "offset": "background", "bkg": "background",
         "uncertainty": "precision", "uncertainty_xy": "precision"}
BINS = 60               # points of the curves over time
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = ("#257de0", "#f47230")


# -------------------------------------------------------------------- reading
def read_table(path) -> Dict[str, np.ndarray]:
    """Columns frame, x, y, sigma, photons, background, precision (nm, photons) of a CSV."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline().strip()
    columns = {}
    for i, name in enumerate(header.replace('"', "").split(",")):
        key = NAMES.get(name.split("[")[0].strip().lower())
        if key and key not in columns:
            columns[key] = i
    missing = {"frame", "x", "y"} - set(columns)
    if missing:
        raise ValueError(f"{Path(path).name}: no column {', '.join(sorted(missing))}")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, usecols=list(columns.values()))
    return {key: data[:, i] for i, key in enumerate(columns)}


def localize_stack(path, settings: LocalizationSettings, pixel_nm: Optional[float] = None,
                   block: int = 64) -> Tuple[Dict[str, np.ndarray], int, float]:
    """Localize a raw TIFF stack. Returns the columns of ``read_table``, the number of frames
    and the pixel size used (nm)."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        n = len(tif.pages)
        pixel_nm = pixel_nm or settings.pixel_size_nm or _pixel_nm(tif) or 100.0
        localizer, found = Localizer(settings), []
        for first in range(0, n, block):
            frames = np.atleast_3d(tif.asarray(key=range(first, min(first + block, n))))
            if min(block, n - first) == 1:
                frames = np.moveaxis(frames, -1, 0)
            found.append(localizer.localize(frames, first, pixel_nm))
    table = np.concatenate(found)
    return {"frame": table[:, FRAME] + 1, "x": (table[:, X] + 0.5) * pixel_nm,
            "y": (table[:, Y] + 0.5) * pixel_nm, "sigma": table[:, SIGMA] * pixel_nm,
            "photons": table[:, PHOTONS], "background": table[:, BACKGROUND],
            "precision": table[:, PRECISION] * pixel_nm}, n, pixel_nm


def _pixel_nm(tif) -> Optional[float]:
    import xml.etree.ElementTree as ElementTree
    try:
        pixels = next(e for e in ElementTree.fromstring(tif.ome_metadata).iter()
                      if e.tag.endswith("Pixels"))
        unit = {"nm": 1, "µm": 1000, "um": 1000, "mm": 1e6}[pixels.get("PhysicalSizeXUnit", "µm")]
        return float(pixels.get("PhysicalSizeX")) * unit
    except Exception:
        return None


def find_runs(path) -> Iterator[Path]:
    """Tables and, where a folder has none, raw stacks at or below ``path``."""
    path = Path(path)
    if path.is_file():
        yield path
        return
    skip = ("_reconstruction", "_drift", "_frames", "_corrected")
    tables = [p for p in sorted(path.rglob("*.csv")) if not p.stem.endswith(skip) and _is_table(p)]
    yield from tables
    done = {p.parent for p in tables}
    for p in sorted(path.rglob("*.tif*")):
        if p.parent not in done and not p.name.split(".")[0].endswith(skip):
            yield p


def _is_table(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8-sig") as f:
            names = {n.split("[")[0].strip().lower()
                     for n in f.readline().replace('"', "").split(",")}
        return {"frame", "x", "y"} <= names
    except (OSError, UnicodeDecodeError):
        return False


# -------------------------------------------------------------------- numbers
def resolution_frc(frames: np.ndarray, points: np.ndarray, pixel: float = 10.0,
                   size: int = 2048) -> Optional[float]:
    """Fourier ring correlation resolution (nm) at 1/7 (Nieuwenhuizen et al. 2013).

    The halves are alternating blocks of 1/20 of the run, so that one blink seen in several
    frames mostly stays in one half. None when the curve never falls through 1/7 or never
    rises above it. A drift that is not corrected lowers it.
    """
    if len(points) < 500:
        return None
    middle = np.median(points, axis=0)
    index = np.floor((points - middle) / pixel).astype(int) + size // 2
    inside = ((index >= 0) & (index < size)).all(axis=1)
    span = max(float(np.ptp(frames)), 1.0)
    half = np.floor((frames - frames.min()) / span * 19.999).astype(int) % 2 == 0
    window = np.hanning(size)[:, None] * np.hanning(size)
    transforms = []
    for part in (half, ~half):
        image = np.zeros((size, size), np.float32)
        np.add.at(image, tuple(index[inside & part].T[::-1]), 1)
        transforms.append(np.fft.rfft2((image - image.mean()) * window))
    a, b = transforms
    fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)
    ring = np.round(np.hypot(fy, fx) * size).astype(int).ravel()
    n = size // 2

    def total(values):
        return np.bincount(ring, values.ravel(), n + 1)[:n]

    with np.errstate(invalid="ignore", divide="ignore"):
        curve = total((a * b.conj()).real) / np.sqrt(total(abs(a) ** 2) * total(abs(b) ** 2))
    width = 15
    curve = np.convolve(np.nan_to_num(curve), np.ones(width) / width, "same")
    below = np.flatnonzero(curve[width:] < 1 / 7)
    if not len(below) or below[0] == 0:
        return None
    return size * pixel / float(below[0] + width)


def over_time(table: Dict[str, np.ndarray], n_frames: int) -> Dict[str, np.ndarray]:
    """Localizations per frame and medians in up to BINS equal spans of the run."""
    bins = max(1, min(BINS, n_frames // 10))
    which = np.minimum(((table["frame"] - 1) * bins / n_frames).astype(int), bins - 1)
    counts = np.bincount(which, minlength=bins)
    curves = {"frame": (np.arange(bins) + 0.5) * n_frames / bins,
              "per_frame": counts * bins / n_frames}
    order = np.argsort(which, kind="stable")
    parts = np.split(order, np.cumsum(counts)[:-1])
    for key in ("photons", "background", "sigma", "precision"):
        if key in table:
            curves[key] = np.array([np.median(table[key][p]) if len(p) >= 5 else np.nan
                                    for p in parts])
    return curves


def _change(curve: np.ndarray) -> Optional[float]:
    """Last fifth of a curve over its first fifth."""
    fifth = max(1, len(curve) // 5)
    if np.isnan(curve[:fifth]).all() or np.isnan(curve[-fifth:]).all():
        return None
    first, last = np.nanmedian(curve[:fifth]), np.nanmedian(curve[-fifth:])
    return float(last / first) if first else None


def analyse(table: Dict[str, np.ndarray], n_frames: Optional[int] = None,
            per_segment: int = 400) -> Dict[str, Any]:
    """Numbers, curves and the drift trace of one localization table."""
    started = time.perf_counter()
    n_frames = int(n_frames or (table["frame"].max() if len(table["frame"]) else 1))
    points = np.column_stack([table["x"], table["y"]])
    frames = table["frame"]
    curves = over_time(table, n_frames)
    numbers: Dict[str, Any] = {"frames": n_frames, "localizations": len(frames),
                               "per_frame": len(frames) / n_frames}
    for key in ("photons", "background", "sigma", "precision"):
        numbers[key] = float(np.median(table[key])) if key in table and len(frames) else None
    numbers["blinking_kept"] = _change(curves["per_frame"])
    numbers["width_change"] = _change(curves["sigma"]) if "sigma" in curves else None

    options = dict(per_segment=per_segment, sigma_end=max(8.0, numbers["precision"] or 12.0))
    trace = overlap_drift(frames, points, **options)
    corrected = points - interpolate(trace, frames)
    numbers.update(drift=None, drift_error=None, resolution=None, resolution_corrected=None)
    if len(trace):
        low, high = np.percentile(trace[:, 1:], (2, 98), axis=0)
        numbers["drift"] = float(np.hypot(*(high - low)))
        numbers["drift_error"] = halves_disagree(frames, points, **options)
        numbers["resolution"] = resolution_frc(frames, points)
        numbers["resolution_corrected"] = resolution_frc(frames, corrected)
    numbers["findings"] = findings(numbers)
    numbers["seconds"] = time.perf_counter() - started
    return {"numbers": numbers, "curves": curves, "trace": trace, "points": points,
            "corrected": corrected}


def findings(n: Dict[str, Any]) -> List[str]:
    """What limits this run, in words; the most important first."""
    out = []
    if n["localizations"] < 1000:
        out.append(f"Only {n['localizations']} localizations: too few to judge drift or resolution.")
    drift, error, precision = n["drift"], n["drift_error"], n["precision"] or 15.0
    if drift is not None:
        if error is None or error > max(0.5 * drift, 2 * precision):
            out.append("The drift cannot be told reliably from these localizations "
                       "(two halves of the field disagree).")
        elif drift > 3 * precision:
            out.append(f"Drift of {drift:.0f} nm, {drift / precision:.0f} times the precision of "
                       f"one localization: without a correction it sets the resolution.")
        else:
            out.append(f"Little drift ({drift:.0f} nm).")
    if n["width_change"] and n["width_change"] > 1.12:
        out.append(f"The spots got {100 * (n['width_change'] - 1):.0f} % wider during the run: "
                   "the focus drifted.")
    if n["blinking_kept"] is not None and n["blinking_kept"] < 0.5:
        out.append(f"Blinking fell to {100 * n['blinking_kept']:.0f} % of its start: dyes "
                   "bleached or the buffer aged.")
    if n["photons"] is not None and n["photons"] < 500:
        out.append(f"Few photons per blink ({n['photons']:.0f}): more laser power, or an exposure "
                   "closer to the on-time.")
    if n["per_frame"] < 2 and n["localizations"] >= 1000:
        out.append("Few blinks per frame: the run needs many frames for a dense picture.")
    return out


# -------------------------------------------------------------------- pictures
def _picture(points: np.ndarray, low: np.ndarray, size_nm: float, pixel: float) -> np.ndarray:
    import cv2
    n = int(round(size_nm / pixel))
    index = np.floor((points - low) / pixel).astype(int)
    inside = ((index >= 0) & (index < n)).all(axis=1)
    image = np.zeros((n, n), np.float32)
    np.add.at(image, tuple(index[inside].T[::-1]), 1)
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def figure(name: str, result: Dict[str, Any]) -> bytes:
    """PNG: the curves of one run, and its busiest 5 µm before and after the correction."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    n, curves, trace = result["numbers"], result["curves"], result["trace"]
    fig = Figure(figsize=(12.5, 5.6), dpi=110, facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplot_mosaic([["drift", "per_frame", "before", "after"],
                               ["sigma", "photons", "before", "after"]],
                              width_ratios=[1.2, 1.2, 1.3, 1.3])
    fig.suptitle(name, x=0.01, ha="left", fontsize=11, color=INK)

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#c2c2c2")

    style(axes["drift"], "Drift (nm)")
    for i, label in enumerate("XY"):
        if len(trace):
            axes["drift"].plot(trace[:, 0], trace[:, i + 1], color=SERIES[i], linewidth=1.8,
                               label=label)
    if len(trace):
        axes["drift"].legend(frameon=False, fontsize=8, labelcolor=MUTED, ncols=2, loc="best")
    for key, title in (("per_frame", "Localizations per frame"),
                       ("sigma", "Width of the spots, sigma (nm)"), ("photons", "Photons per blink")):
        style(axes[key], title)
        if key in curves:
            axes[key].plot(curves["frame"], curves[key], color=SERIES[0], linewidth=1.8)
            top = np.nanmax(curves[key]) if not np.isnan(curves[key]).all() else 1
            axes[key].set_ylim(0, 1.15 * max(top, 1e-6))
    for key in ("sigma", "photons"):
        axes[key].set_xlabel("Frame", fontsize=8, color=MUTED)

    size, points = 5000.0, result["points"]
    if len(points):
        counts, xe, ye = np.histogram2d(*points.T, bins=[
            np.arange(points[:, i].min(), points[:, i].max() + size, size / 2) for i in (0, 1)])
        i, j = np.unravel_index(int(np.argmax(counts)), counts.shape)
        low = np.array([xe[i] - size / 4, ye[j] - size / 4])
        pictures = [_picture(p, low, size, 12.5) for p in (points, result["corrected"])]
        top = max(float(np.percentile(pictures[1], 99.7)), 1e-6)
        for key, picture, label, value in zip(
                ("before", "after"), pictures, ("As recorded", "Drift corrected"),
                (n["resolution"], n["resolution_corrected"])):
            ax = axes[key]
            ax.imshow(picture, cmap="hot", vmin=0, vmax=top, interpolation="nearest")
            ax.set_title(label + (f", FRC {value:.0f} nm" if value else ""), loc="left",
                         fontsize=9, color=INK)
            length = 1000 / 12.5
            ax.plot([20, 20 + length], [380, 380], color="white", linewidth=3)
            ax.text(20 + length / 2, 368, "1 µm", color="white", fontsize=8, ha="center")
            ax.set_xticks([])
            ax.set_yticks([])
    else:
        for key in ("before", "after"):
            axes[key].set_axis_off()
    out = io.BytesIO()
    fig.savefig(out, format="png")
    return out.getvalue()


# -------------------------------------------------------------------- report
def analyse_path(path, settings: Optional[LocalizationSettings] = None,
                 per_segment: int = 400) -> Dict[str, Any]:
    """``analyse`` for one CSV or raw stack."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        table, n_frames = read_table(path), None
        info = path.with_name(path.stem.replace("_locs", "") + "_storm.json")
        if info.exists():
            n_frames = json.loads(info.read_text()).get("recording", {}).get("written")
    else:
        table, n_frames, _ = localize_stack(path, settings or LocalizationSettings())
    return analyse(table, n_frames, per_segment)


def save_corrected(path, result: Dict[str, Any], table: Dict[str, np.ndarray]) -> Path:
    """The table with the drift taken out, in the columns of the STORM app."""
    n = len(table["frame"])
    columns = [table.get(k, np.zeros(n)) for k in ("sigma", "photons", "background", "precision")]
    with open(path, "w") as f:
        f.write(CSV_HEADER)
        np.savetxt(f, np.column_stack([table["frame"], result["corrected"], *columns]),
                   delimiter=",", fmt=["%d", "%.2f", "%.2f", "%.2f", "%.1f", "%.2f", "%.2f"])
    return Path(path)


def save_trace(path, trace: np.ndarray) -> Path:
    with open(path, "w") as f:
        f.write('"frame","x [nm]","y [nm]"\n')
        np.savetxt(f, trace if len(trace) else np.zeros((0, 3)), delimiter=",", fmt="%.2f")
    return Path(path)


COLUMNS = (("frames", "Frames", "{:.0f}"), ("localizations", "Localizations", "{:.0f}"),
           ("per_frame", "Per frame", "{:.1f}"), ("photons", "Photons", "{:.0f}"),
           ("precision", "Precision (nm)", "{:.0f}"), ("sigma", "Width (nm)", "{:.0f}"),
           ("drift", "Drift (nm)", "{:.0f}"), ("drift_error", "Drift known to (nm)", "{:.0f}"),
           ("resolution", "FRC as recorded (nm)", "{:.0f}"),
           ("resolution_corrected", "FRC corrected (nm)", "{:.0f}"))


def write_report(runs: List[Tuple[str, Dict[str, Any]]], out) -> Path:
    """``index.html`` (pictures inside, one file to pass on) and ``runs.csv``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def cell(value, form):
        return "–" if value is None else form.format(value)

    rows, sections, lines = [], [], ["run," + ",".join(k for k, _, _ in COLUMNS) + ",findings"]
    for name, result in runs:
        n = result["numbers"]
        safe = html.escape(name)
        rows.append(f"<tr><td>{safe}</td>" + "".join(
            f"<td>{cell(n[key], form)}</td>" for key, _, form in COLUMNS) + "</tr>")
        picture = base64.b64encode(figure(name, result)).decode()
        sections.append(f"<h2>{safe}</h2><ul>" + "".join(
            f"<li>{html.escape(text)}</li>" for text in n["findings"]) + "</ul>"
            f'<img alt="Curves and pictures of {safe}" src="data:image/png;base64,{picture}">')
        lines.append(",".join([f'"{name}"'] + ["" if n[k] is None else f"{n[k]:.4g}"
                                              for k, _, _ in COLUMNS]
                              + ['"' + " ".join(n["findings"]) + '"']))
    (out / "runs.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    page = out / "index.html"
    page.write_text(
        "<!doctype html><meta charset=utf-8><title>STORM runs: quality and drift</title><style>"
        "body{font:15px/1.5 system-ui,sans-serif;color:#191919;max-width:1250px;margin:2em auto;"
        "padding:0 1em}div{overflow-x:auto}table{border-collapse:collapse;font-size:13px}"
        "th,td{padding:.35em .8em;text-align:right;border-bottom:1px solid #e7e7e7;"
        "font-variant-numeric:tabular-nums}th{color:#666;font-weight:500;vertical-align:bottom}"
        "th:first-child,td:first-child{text-align:left}img{max-width:100%}"
        "h2{font-size:17px;margin-top:2em}</style><h1>STORM runs: quality and drift</h1>"
        "<div><table><tr><th>Run</th>" + "".join(f"<th>{t}</th>" for _, t, _ in COLUMNS)
        + "</tr>" + "".join(rows) + "</table></div>" + "".join(sections)
        + "<p style='color:#666'>Drift from the localizations themselves (pair overlap, after the "
        "idea of COMET). “Drift known to” is how far two halves of the field disagree. "
        "FRC: Fourier ring correlation at 1/7.</p>", encoding="utf-8")
    return page


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Quality and drift of STORM recordings")
    parser.add_argument("paths", nargs="+", help="run folders, *_locs.csv or raw stacks")
    parser.add_argument("--out", default="storm_report", help="folder for the report")
    parser.add_argument("--corrected", action="store_true",
                        help="also write every table with the drift taken out, into --out")
    parser.add_argument("--per-segment", type=int, default=400,
                        help="localizations that share one drift value (default 400)")
    parser.add_argument("--pixel-nm", type=float, help="camera pixel of raw stacks, nm")
    parser.add_argument("--psf-sigma-px", type=float, default=1.3, help="spot width in raw stacks")
    parser.add_argument("--threshold", type=float, default=5.0, help="detection in raw stacks")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = LocalizationSettings(pixel_size_nm=args.pixel_nm, psf_sigma_px=args.psf_sigma_px,
                                    threshold=args.threshold)
    runs = []
    for path in (p for root in args.paths for p in find_runs(root)):
        name = path.name.split(".")[0].replace("_locs", "")
        try:
            result = analyse_path(path, settings, args.per_segment)
        except Exception as e:      # one broken file must not cost the report
            log.warning(f"{path}: {type(e).__name__}: {e}")
            continue
        log.info(f"{name}: {' '.join(result['numbers']['findings'])} "
                 f"({result['numbers']['seconds']:.0f} s)")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        save_trace(Path(args.out) / f"{name}_drift.csv", result["trace"])
        if args.corrected and path.suffix.lower() == ".csv":
            save_corrected(Path(args.out) / f"{name}_corrected.csv", result, read_table(path))
        runs.append((name, {k: v for k, v in result.items()}))
    if not runs:
        log.warning("No STORM run found.")
        return 1
    log.info(f"Report: {write_report(runs, args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
