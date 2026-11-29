"""Find the tissue on slides from a prescan, and plan the tiles that cover it.

The prescan (StageMapController) leaves strips: images placed in stage µm. They
are composed into one overview at ``upp`` µm per pixel, and per slide:

1. **Slide** - what gets light. The holder and the label are dark; the largest
   lit blob inside the slide's rectangle is the glass. A band along its border
   (glass edge, coverslip rim, holder shadow) never counts as tissue.
2. **Glass** - the bright mode of the slide; tissue is what absorbs relative to
   it: optical density above ``od_threshold`` or, in colour, stained (pink,
   purple) where it is faint.
3. **Ink** - marker pen absorbs far more than a section does at this scale, or
   in colours no H&E stain has (green, deep blue). Such pieces are returned as
   ``kind: "ink"`` - shown, not scanned, unless the operator says otherwise.
4. **Regions** - pieces closer than ``merge_um`` are one region (one image);
   each gets a serpentine tile plan of the fields that touch it, grown by
   ``margin_um``.
5. **Blank glass** - the spot farthest from tissue and the slide border, for
   the flat-field reference.

Everything returned is in stage µm. Pure numpy/OpenCV; no ImSwitch imports.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:  # pragma: no cover - cv2 is a dependency of ImSwitch
    cv2 = None
    HAS_CV2 = False


@dataclass
class Strip:
    """One prescan line: ``image`` (H, W) or (H, W, 3) RGB, placed by its centre in stage µm."""
    image: np.ndarray
    x: float
    y: float
    width_um: float
    height_um: float


@dataclass
class TissueParams:
    upp: float = 50.0                 # µm per overview pixel
    od_threshold: float = 0.03        # optical density counted as tissue (~7 % darker than glass)
    chroma_threshold: float = 0.035   # colour (OD spread over R, G, B) that counts as stained
    smooth_um: float = 250.0          # tissue texture -> its mean level
    edge_um: float = 2000.0           # band along the glass border that is never tissue
    # Band along the slot's long sides (the glass edges, smeared into a zig-zag
    # when the prescan lag is off). None: 1.5 mm in colour, where edges are
    # told apart by having no stain, 3 mm in grey, where they are not.
    side_band_um: Optional[float] = None
    min_area_mm2: float = 0.5         # smaller pieces are debris
    margin_um: float = 400.0          # grown around the tissue before tiling
    merge_um: float = 3000.0          # pieces closer than this become one region
    reject_ink: bool = True
    # Marker ink is dark in every channel. Measured on a FRAME 4x prescan: navy
    # marker cores OD R/G/B 1.0/1.1/0.75; haematoxylin-blue sections 0.3-0.5 /
    # 0.3-0.4 / 0.14-0.19; faint eosin below 0.1. Below this in any channel = stain.
    ink_dark_od: float = 0.55
    ink_share: float = 0.6            # share of a piece's pixels that must look like ink
    # Pale parts of a section (weak stain: OD ~0.03, little colour) overlap
    # glass with dust pixel by pixel, so they are followed from the stained
    # parts only: through mm-sized areas that absorb at least ``faint_od`` and
    # are ``faint_chroma`` more coloured than the glass, at most ``grow_um`` far.
    # On a FRAME 4x prescan the pale middle of a section was OD 0.034 / chroma
    # 0.021 against glass 0.019 / 0.012; without this it was left unscanned.
    # There the growth stopped at the section's edge by itself (same result
    # for 6 and 30 mm); the cap only bounds a leak into a smear.
    grow_um: float = 6000.0
    faint_od: float = 0.008
    faint_chroma: float = 0.004
    min_blank_clearance_um: float = 1500.0
    # The flat-field spot must be glass like the rest of the slide's, and even
    # across the field and the reference grid: a FRAME reference taken on a
    # brighter patch (OD 0.012 below the slide's glass, 0.018 across the field)
    # put a 3-5 % left-right tilt into every tile of the scan. Typical spots
    # there were within 0.004 and 0.008.
    blank_od_tolerance: float = 0.006
    blank_od_spread: float = 0.012


@dataclass
class Overview:
    """The composed prescan: ``image`` (H, W, C) float32 in camera units, in stage µm."""
    image: np.ndarray
    covered: np.ndarray
    min_x: float
    min_y: float
    upp: float

    @property
    def colour(self) -> bool:
        return self.image.shape[2] == 3

    def to_px(self, x: float, y: float) -> Tuple[int, int]:
        return (int(np.floor((y - self.min_y) / self.upp)),
                int(np.floor((x - self.min_x) / self.upp)))

    def to_um(self, row: float, col: float) -> Tuple[float, float]:
        return self.min_x + (col + 0.5) * self.upp, self.min_y + (row + 0.5) * self.upp

    @property
    def bounds(self) -> Dict[str, float]:
        h, w = self.image.shape[:2]
        return {"minX": self.min_x, "maxX": self.min_x + w * self.upp,
                "minY": self.min_y, "maxY": self.min_y + h * self.upp}

    def jpeg(self, quality: int = 85) -> Optional[bytes]:
        """The overview as a JPEG (RGB in, browser colours out); None without cv2."""
        if not HAS_CV2:
            return None
        img = np.clip(self.image, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if self.colour else img[..., 0]
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None


def _hwc(img: np.ndarray) -> np.ndarray:
    return img[..., None] if img.ndim == 2 else img


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    out = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return _hwc(out)


def _strip_shading(images: List[np.ndarray]) -> Optional[np.ndarray]:
    """Vignetting of the strips: per pixel median over the lit ones, normalised to 1.

    Strips of one prescan share their size; without that only the profile
    across the strip (its rows: the camera's field height) is corrected.
    """
    lit = [im for im in images if im.mean() > 0.6 * np.median([i.mean() for i in images])]
    if len(lit) < 3:
        return None
    if len({im.shape for im in lit}) == 1:
        flat = np.median(np.stack(lit), axis=0)
        flat = np.stack([cv2.GaussianBlur(flat[..., c], (0, 0), 2.0)
                         for c in range(flat.shape[2])], axis=-1)
    else:
        heights = {im.shape[0] for im in lit}
        if len(heights) != 1:
            return None
        flat = np.median(np.stack([np.median(im, axis=1) for im in lit]), axis=0)[:, None, :]
    top = np.percentile(flat.reshape(-1, flat.shape[-1]), 90, axis=0)
    return np.clip(flat / np.maximum(top, 1e-6), 0.2, None).astype(np.float32)


def compose(strips: Sequence[Strip], upp: float = 50.0, flatten: bool = True) -> Overview:
    """All strips on one canvas at ``upp`` µm per pixel (later strips over earlier ones)."""
    if not strips:
        raise ValueError("No prescan strips")
    images = [_hwc(np.asarray(s.image)).astype(np.float32) for s in strips]
    channels = 3 if any(im.shape[2] == 3 for im in images) else 1
    images = [np.repeat(im, 3, axis=2) if (channels == 3 and im.shape[2] == 1)
              else im[..., :channels] for im in images]
    shading = _strip_shading(images) if flatten else None
    min_x = min(s.x - s.width_um / 2 for s in strips)
    max_x = max(s.x + s.width_um / 2 for s in strips)
    min_y = min(s.y - s.height_um / 2 for s in strips)
    max_y = max(s.y + s.height_um / 2 for s in strips)
    width = max(1, int(np.ceil((max_x - min_x) / upp)))
    height = max(1, int(np.ceil((max_y - min_y) / upp)))
    canvas = np.zeros((height, width, channels), np.float32)
    covered = np.zeros((height, width), bool)
    for s, im in zip(strips, images):
        if shading is not None and (shading.shape == im.shape or
                                    (shading.shape[1] == 1 and shading.shape[0] == im.shape[0])):
            im = im / shading
        # Outer pixel edges (floor/ceil): strips that touch in stage µm must
        # touch on the canvas too; rounding both ends left 1 px dark seams.
        x0 = int(np.floor((s.x - s.width_um / 2 - min_x) / upp))
        y0 = int(np.floor((s.y - s.height_um / 2 - min_y) / upp))
        tw = max(1, int(np.ceil((s.x + s.width_um / 2 - min_x) / upp)) - x0)
        th = max(1, int(np.ceil((s.y + s.height_um / 2 - min_y) / upp)) - y0)
        small = _resize(im, tw, th)
        h, w = min(th, height - y0), min(tw, width - x0)
        if h > 0 and w > 0:
            canvas[y0:y0 + h, x0:x0 + w] = small[:h, :w]
            covered[y0:y0 + h, x0:x0 + w] = True
    return Overview(canvas, covered, min_x, min_y, upp)


def _disk(radius_px: int) -> np.ndarray:
    r = max(1, int(radius_px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    filled = mask.astype(np.uint8).copy()
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled > 0


def _largest(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _polygons_um(mask: np.ndarray, ov: Overview, row0: int, col0: int) -> List[List[List[float]]]:
    """Outer outlines of a mask's pieces as stage-µm polygons, largest first (~1 px detail)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        c = cv2.approxPolyDP(c, 1.0, True)
        out.append([[float(round(v, 1)) for v in ov.to_um(row0 + q[0][1], col0 + q[0][0])]
                    for q in c])
    return out


def _polygon_um(mask: np.ndarray, ov: Overview, row0: int, col0: int) -> List[List[float]]:
    """Outline of the largest piece of a mask as a stage-µm polygon."""
    polygons = _polygons_um(mask, ov, row0, col0)
    return polygons[0] if polygons else []


def plan_tiles(mask: np.ndarray, ov: Overview, row0: int, col0: int, fov_x: float, fov_y: float,
               overlap: float = 0.1) -> List[Dict[str, Any]]:
    """Serpentine tile centres (stage µm) whose field touches ``mask``.

    The grid is centred on the mask's bounding box; rows run along X and
    alternate direction (like the scan's own snake).
    """
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return []
    upp = ov.upp
    x0, x1 = ov.min_x + (col0 + cols.min()) * upp, ov.min_x + (col0 + cols.max() + 1) * upp
    y0, y1 = ov.min_y + (row0 + rows.min()) * upp, ov.min_y + (row0 + rows.max() + 1) * upp
    sx, sy = fov_x * (1 - overlap), fov_y * (1 - overlap)
    nx = max(1, int(np.ceil(max(0.0, x1 - x0 - fov_x) / sx)) + 1)
    ny = max(1, int(np.ceil(max(0.0, y1 - y0 - fov_y) / sy)) + 1)
    cx0 = (x0 + x1) / 2 - (nx - 1) * sx / 2
    cy0 = (y0 + y1) / 2 - (ny - 1) * sy / 2
    tiles = []
    for iy in range(ny):
        order = range(nx) if iy % 2 == 0 else range(nx - 1, -1, -1)
        for ix in order:
            cx, cy = cx0 + ix * sx, cy0 + iy * sy
            c0 = int(np.floor((cx - fov_x / 2 - ov.min_x) / upp)) - col0
            c1 = int(np.ceil((cx + fov_x / 2 - ov.min_x) / upp)) - col0
            r0 = int(np.floor((cy - fov_y / 2 - ov.min_y) / upp)) - row0
            r1 = int(np.ceil((cy + fov_y / 2 - ov.min_y) / upp)) - row0
            sub = mask[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)]
            if sub.size and sub.any():
                tiles.append({"x": round(float(cx), 2), "y": round(float(cy), 2),
                              "iX": ix, "iY": iy})
    return tiles


def focus_point_count(area_mm2: float) -> int:
    """Autofocus points for a region: one fixes a small piece, a tilted large one needs more."""
    if area_mm2 < 8:
        return 1
    if area_mm2 < 40:
        return 4
    return 6 if area_mm2 < 150 else 9


def focus_points(mask: np.ndarray, ov: "Overview", row0: int, col0: int, count: int,
                 inset_um: float = 600.0) -> List[Dict[str, float]]:
    """``count`` points spread over the tissue (stage µm), for the focus map.

    Farthest-point sampling over the tissue shrunk by ``inset_um`` (so the
    autofocus field is mostly tissue, not its edge): the first point is the
    tissue pixel nearest the centroid, each next one is the farthest from all
    chosen so far.
    """
    inner = cv2.erode(mask.astype(np.uint8), _disk(max(1, int(round(inset_um / ov.upp))))) > 0
    if not inner.any():
        inner = mask.astype(bool)
    rows, cols = np.nonzero(inner)
    if rows.size == 0:
        return []
    step = max(1, rows.size // 20000)
    pts = np.stack([rows[::step], cols[::step]], axis=1).astype(np.float32)
    centre = pts.mean(axis=0)
    chosen = [int(np.argmin(((pts - centre) ** 2).sum(axis=1)))]
    dist = ((pts - pts[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < min(count, len(pts)):
        nxt = int(np.argmax(dist))
        if dist[nxt] <= 0:
            break
        chosen.append(nxt)
        dist = np.minimum(dist, ((pts - pts[nxt]) ** 2).sum(axis=1))
    out = []
    for i in chosen:
        x, y = ov.to_um(row0 + pts[i, 0], col0 + pts[i, 1])
        out.append({"x": float(round(x, 1)), "y": float(round(y, 1))})
    return out


def _optical_density(smooth: np.ndarray, glass: np.ndarray) -> np.ndarray:
    """-log10(I / I_glass) per channel; 0 on glass, ~0.3 where half the light is absorbed."""
    return -np.log10(np.clip(smooth / np.maximum(glass, 1e-3), 1e-3, 2.0))


def _ink_pixels(od: np.ndarray, p: TissueParams) -> np.ndarray:
    """Pixels that look like marker pen rather than a stained section (colour only).

    Dark in every channel (OD > ``ink_dark_od``: black and navy markers; a
    section absorbs blue far less), navy where fainter (green absorbed at least
    as much as red, blue 0.55-0.95 of red: a FRAME prescan gave marker 1.0/1.1/
    0.75 and its thin strokes 0.32/0.33/0.24, haematoxylin-blue sections
    0.32/0.28/0.15, eosin blue above red),
    green (green is the least absorbed: eosin and haematoxylin both absorb
    green most) or deep blue (red absorbed, blue almost not: much bluer than
    haematoxylin). Judged on a lightly smoothed overview, where a pen stroke
    keeps its density.
    """
    r, g, b = od[..., 0], od[..., 1], od[..., 2]
    black = od.min(axis=2) > p.ink_dark_od
    navy = (r > 0.2) & (g >= 0.95 * r) & (b > 0.55 * r) & (b < 0.95 * r)
    green = (g < r - 0.05) & (g < b - 0.05) & (od.max(axis=2) > 0.15)
    blue = (r > 0.5) & (b < 0.25 * r)
    return black | navy | green | blue


def _straight_line(piece: np.ndarray, upp: float) -> bool:
    """A thin, straight, long piece: a slide or coverslip edge, a scratch - not a section."""
    points = cv2.findNonZero(piece.astype(np.uint8))
    if points is None or len(points) < 3:
        return False
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    thin, long = min(w, h) * upp, max(w, h) * upp
    fill = len(points) / max(w * h, 1.0)
    return thin < 700.0 and long > 4000.0 and fill > 0.5


def _crosses_slide(piece: np.ndarray, upp: float, rect_px: Tuple[int, int, int, int]) -> bool:
    """A band right across the slide: the coverslip end or the label edge.

    Thinner than 3 mm, spanning more than 75 % of the slot's short side,
    parallel to it. A section is never a straight band across the glass.
    """
    rows, cols = np.nonzero(piece)
    if rows.size == 0:
        return False
    r0, c0, r1, c1 = rect_px
    upright = (c1 - c0) <= (r1 - r0)
    across = (cols.max() - cols.min() + 1) if upright else (rows.max() - rows.min() + 1)
    thick = (rows.max() - rows.min() + 1) if upright else (cols.max() - cols.min() + 1)
    short_side = (c1 - c0) if upright else (r1 - r0)
    return across > 0.75 * short_side and thick * upp < 3000.0


def _remove_axis_lines(mask: np.ndarray, upp: float, max_width_um: float = 700.0,
                       min_length_um: float = 5000.0) -> np.ndarray:
    """``mask`` without long thin lines parallel to the stage axes.

    Slides sit square in the holder, so their edges, the coverslip rim and
    the shadow of the holder run along X or Y. Only structures thinner than
    ``max_width_um`` qualify, so a section touching such a line stays.
    """
    m = mask.astype(np.uint8)
    thick = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(max(1, int(round(max_width_um / 2 / upp)))))
    thin = cv2.subtract(m, thick)
    length = max(3, int(round(min_length_um / upp)))
    lines = (cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1, length), np.uint8)) |
             cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8)))
    return mask & ~(cv2.dilate(lines, _disk(2)) > 0)


def _rect_band(shape: Tuple[int, int], rect: Tuple[int, int, int, int], band_px: int) -> np.ndarray:
    """True away from the slot's long sides, where the glass edges run.

    ``rect`` is (row0, col0, row1, col1) of the slot in the crop's pixels
    (it may reach beyond the crop when the overview does not cover it all).
    """
    rows, cols = np.arange(shape[0]), np.arange(shape[1])
    r0, c0, r1, c1 = rect
    if (c1 - c0) <= (r1 - r0):        # slide upright: long sides at min/max X (columns)
        keep = (cols >= c0 + band_px) & (cols < c1 - band_px)
        return np.broadcast_to(keep[None, :], shape)
    keep = (rows >= r0 + band_px) & (rows < r1 - band_px)
    return np.broadcast_to(keep[:, None], shape)


@dataclass
class _Crop:
    """One slot cut out of the overview, with where its glass is."""
    img: np.ndarray        # (h, w, C) camera units
    lit: np.ndarray        # gets light
    inner: np.ndarray      # glass, minus the border bands: where tissue may be
    black: float           # no-light level
    slot_px: Tuple[int, int, int, int]   # slot rectangle in crop pixels
    row0: int              # crop origin in the overview
    col0: int


def _locate_glass(ov: Overview, rect: Dict[str, float], p: TissueParams,
                  warnings: List[str]) -> Optional[_Crop]:
    """Cut the slot out of the overview and find its glass; None (and a warning) without."""
    upp = ov.upp
    R0, C0 = ov.to_px(rect["minX"], rect["minY"])
    R1, C1 = ov.to_px(rect["maxX"], rect["maxY"])
    r0, c0 = max(R0, 0), max(C0, 0)
    r1, c1 = min(R1 + 1, ov.image.shape[0]), min(C1 + 1, ov.image.shape[1])
    if r1 - r0 < 8 or c1 - c0 < 8:
        warnings.append("The prescan does not cover this slide.")
        return None
    img, covered = ov.image[r0:r1, c0:c1], ov.covered[r0:r1, c0:c1]
    if covered.mean() < 0.5:
        warnings.append(f"The prescan covers only {covered.mean() * 100:.0f} % of this slide.")
    lum = img.mean(axis=2)
    valid = lum[covered]
    black = float(np.percentile(valid, 1)) if valid.size else 0.0
    bright = float(np.percentile(valid, 95)) if valid.size else 0.0
    if bright - black < 10:
        warnings.append("No light on this slide in the prescan (slot empty, or lamp off).")
        return None
    lit = covered & (lum > black + 0.35 * (bright - black))
    k = max(1, int(round(200 / upp)))
    closed = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_CLOSE, _disk(4 * k)) > 0
    slide = _fill_holes(_largest(closed))
    if slide.mean() < 0.15:
        warnings.append("No glass found in this slot.")
        return None
    inner = cv2.erode(slide.astype(np.uint8), _disk(max(1, int(round(p.edge_um / upp)))),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    # The glass edges along the slot's long sides: the lit blob can include light
    # passing beside the glass, so its own border is not enough there.
    side = p.side_band_um if p.side_band_um is not None else (1500.0 if ov.colour else 3000.0)
    slot_px = (R0 - r0, C0 - c0, R1 + 1 - r0, C1 + 1 - c0)
    inner &= _rect_band(inner.shape, slot_px, int(round(side / upp)))
    if not inner.any():
        warnings.append("The glass is narrower than the excluded border band.")
        return None
    return _Crop(img, lit, inner, black, slot_px, r0, c0)


def _blur(img: np.ndarray, offset: float, sigma: float) -> np.ndarray:
    return np.stack([cv2.GaussianBlur(img[..., c] - offset, (0, 0), sigma)
                     for c in range(img.shape[2])], axis=-1)


def _median_mm(values: np.ndarray, upp: float) -> np.ndarray:
    """Median over ~1 mm of a small non-negative map (OD): dust specks drop out."""
    size = 2 * max(1, int(round(500 / upp))) + 1
    scaled = np.clip(values * 1000.0, 0, 255).astype(np.uint8)
    return cv2.medianBlur(scaled, size).astype(np.float32) / 1000.0


def _faint_tissue(tissue: np.ndarray, od: np.ndarray, ink: np.ndarray, crop: _Crop,
                  upp: float, p: TissueParams) -> np.ndarray:
    """``tissue`` grown into the pale parts of its sections (colour prescans).

    Faint = above the glass's own median by ``faint_od`` in density and
    ``faint_chroma`` in colour, on a ~1 mm median of the barely smoothed
    density ``od`` (dust and specks drop out, edges stay sharp: a blurred map
    would grow a halo around every section), never on ink. Only faint areas
    joined to stained tissue count, at most ``grow_um`` from it, so a smear
    elsewhere on the glass stays glass.
    """
    if p.grow_um <= 0 or not tissue.any():
        return tissue
    level = _median_mm(od.mean(axis=2), upp)
    colour = _median_mm(od.max(axis=2) - od.min(axis=2), upp)
    near = cv2.dilate(tissue.astype(np.uint8), _disk(max(1, int(round(1500 / upp))))) > 0
    glass = crop.inner & crop.lit & ~near & ~ink
    if glass.sum() < 100:
        return tissue
    faint = crop.inner & crop.lit & \
        (level > float(np.median(level[glass])) + p.faint_od) & \
        (colour > float(np.median(colour[glass])) + p.faint_chroma)
    faint &= ~(cv2.dilate(ink.astype(np.uint8), _disk(2)) > 0)
    allowed = (faint | tissue).astype(np.uint8)
    grown = tissue.astype(np.uint8)
    step = np.ones((3, 3), np.uint8)
    for _ in range(max(1, int(round(p.grow_um / upp)))):
        wider = cv2.dilate(grown, step) & allowed
        if np.array_equal(wider, grown):
            break
        grown = wider
    return grown > 0


def _classify(crop: _Crop, colour: bool, upp: float, p: TissueParams):
    """(tissue mask, ink pixels, glass level per channel) of a slot."""
    sigma = max(1.0, p.smooth_um / upp)
    smooth = _blur(crop.img, crop.black, sigma)
    glass_px = crop.inner & crop.lit
    glass = (np.percentile(smooth[glass_px], 90, axis=0) if glass_px.any()
             else np.ones(crop.img.shape[2]))
    od = _optical_density(smooth, glass)
    if colour:
        # A section is stained: H&E and IHC are coloured, glass edges, the
        # coverslip rim, dust and refraction are grey. Ink is classified on a
        # lightly smoothed copy, where a pen stroke keeps its colour and density.
        fine = _optical_density(_blur(crop.img, crop.black, 1.0), glass)
        ink = crop.inner & _ink_pixels(fine, p)
        ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0
        chroma = od.max(axis=2) - od.min(axis=2)
        tissue = crop.inner & (chroma > p.chroma_threshold) & \
            (od.mean(axis=2) > p.od_threshold / 2)
        if p.reject_ink:
            tissue &= ~(cv2.dilate(ink.astype(np.uint8), _disk(max(2, int(round(sigma))))) > 0)
        tissue = _faint_tissue(tissue, fine, ink, crop, upp, p)
    else:
        ink = np.zeros(crop.inner.shape, bool)
        tissue = _remove_axis_lines(crop.inner & (od.mean(axis=2) > p.od_threshold), upp)
    k = max(1, int(round(200 / upp)))
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, _disk(k))
    tissue = _fill_holes(cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, _disk(2 * k)) > 0)
    return tissue, ink, glass


def _keep_pieces(tissue: np.ndarray, crop: _Crop, colour: bool, upp: float,
                 p: TissueParams) -> np.ndarray:
    """The pieces that count: big enough, and not a glass edge or coverslip end."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tissue.astype(np.uint8), 8)
    keep = np.zeros(tissue.shape, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * upp ** 2 / 1e6 < p.min_area_mm2:
            continue
        piece = labels == i
        if _crosses_slide(piece, upp, crop.slot_px) or (not colour and _straight_line(piece, upp)):
            continue
        keep |= piece
    return keep


def _ink_marks(ink: np.ndarray, crop: _Crop, ov: Overview, p: TissueParams) -> List[Dict]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    marks = []
    for i in range(1, n):
        area_mm2 = stats[i, cv2.CC_STAT_AREA] * ov.upp ** 2 / 1e6
        if area_mm2 >= p.min_area_mm2 / 2:
            marks.append({"polygon": _polygon_um(labels == i, ov, crop.row0, crop.col0),
                          "areaMm2": round(area_mm2, 2)})
    return marks


def _scan_polygon(member: np.ndarray, crop: _Crop, ov: Overview, fov: Tuple[float, float],
                  overlap: float, p: TissueParams) -> List[List[float]]:
    """An outline to tile with "field centre inside the polygon" and still cover the tissue.

    That rule (the plate map's freehand tiling) misses tissue up to ~0.7 of a
    step from a field centre, so the tissue is grown by that much plus
    ``margin_um``. One outline per region: its contour when the grown pieces
    join, else their convex hull.
    """
    step = max(fov[0], fov[1]) * (1.0 - overlap)
    reach = _disk(max(1, int(round((p.margin_um + 0.71 * step) / ov.upp))))
    grown = cv2.dilate(member.astype(np.uint8), reach)
    contours, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    outline = contours[0] if len(contours) == 1 else cv2.convexHull(np.vstack(contours))
    outline = cv2.approxPolyDP(outline, 1.0, True)
    return [[float(round(v, 1)) for v in ov.to_um(crop.row0 + q[0][1], crop.col0 + q[0][0])]
            for q in outline]


def _regions(keep: np.ndarray, crop: _Crop, ov: Overview, fov: Tuple[float, float],
             overlap: float, p: TissueParams) -> List[Dict[str, Any]]:
    """Pieces within ``merge_um`` of each other are one region (one image), with its tiles."""
    upp, r0, c0 = ov.upp, crop.row0, crop.col0
    if not keep.any():
        return []
    groups = cv2.dilate(keep.astype(np.uint8), _disk(max(1, int(round(p.merge_um / 2 / upp)))))
    n, labels, _, _ = cv2.connectedComponentsWithStats(groups, 8)
    margin = _disk(max(1, int(round(p.margin_um / upp))))
    regions = []
    for i in range(1, n):
        member = keep & (labels == i)
        if not member.any():
            continue
        grown = cv2.dilate(member.astype(np.uint8), margin) > 0
        rows, cols = np.nonzero(member)
        x_lo, y_lo = ov.to_um(r0 + rows.min() - 0.5, c0 + cols.min() - 0.5)
        x_hi, y_hi = ov.to_um(r0 + rows.max() + 0.5, c0 + cols.max() + 0.5)
        area_mm2 = round(float(member.sum()) * upp ** 2 / 1e6, 2)
        regions.append({
            "outlines": _polygons_um(member, ov, r0, c0),
            "areaMm2": area_mm2,
            "focusPoints": focus_points(member, ov, r0, c0, focus_point_count(area_mm2)),
            "scanPolygon": _scan_polygon(member, crop, ov, fov, overlap, p),
            "bounds": {"minX": float(round(x_lo, 1)), "maxX": float(round(x_hi, 1)),
                       "minY": float(round(y_lo, 1)), "maxY": float(round(y_hi, 1))},
            "tiles": plan_tiles(grown, ov, r0, c0, fov[0], fov[1], overlap),
        })
    regions.sort(key=lambda r: (r["bounds"]["minY"], r["bounds"]["minX"]))
    for idx, region in enumerate(regions, start=1):
        region["id"] = f"tissue{idx}"
    return regions


def _blank_spot(keep: np.ndarray, ink: np.ndarray, crop: _Crop, ov: Overview,
                p: TissueParams, od: Optional[np.ndarray] = None,
                fov: Optional[Tuple[float, float]] = None,
                warnings: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """Clear glass for the flat-field: far from tissue, ink and the border, and typical.

    Typical (with ``od`` and ``fov``): the field plus the reference grid
    absorbs like the slide's glass in general, within ``blank_od_tolerance``,
    and evenly, within ``blank_od_spread``. Without such a spot the farthest
    one is taken, with a warning.
    """
    margin = _disk(max(1, int(round(p.margin_um / ov.upp))))
    away = crop.inner & crop.lit & ~(cv2.dilate((keep | ink).astype(np.uint8), margin) > 0)
    if not away.any():
        return None
    dist = cv2.distanceTransform(away.astype(np.uint8), cv2.DIST_L2, 5)
    clear = dist * ov.upp >= p.min_blank_clearance_um
    if not clear.any():
        return None
    if od is not None and fov is not None:
        level = od.mean(axis=2).astype(np.float32)
        kw = int(round((fov[0] + 300.0) / ov.upp)) | 1      # the field and the +-150 um grid
        kh = int(round((fov[1] + 300.0) / ov.upp)) | 1
        box = np.ones((kh, kw), np.uint8)
        spread = cv2.dilate(level, box) - cv2.erode(level, box)
        deviation = np.abs(cv2.blur(level, (kw, kh)) - float(np.median(level[away])))
        typical = clear & (deviation <= p.blank_od_tolerance) & (spread <= p.blank_od_spread)
        if typical.any():
            clear = typical
        elif warnings is not None:
            warnings.append("No even glass like the rest of the slide's for the flat-field "
                            "reference: the spot chosen may tilt the correction.")
    row, col = np.unravel_index(int(np.argmax(np.where(clear, dist, -1.0))), dist.shape)
    clearance = float(dist[row, col]) * ov.upp
    x, y = ov.to_um(crop.row0 + row, crop.col0 + col)
    return {"x": float(round(x, 1)), "y": float(round(y, 1)), "clearanceUm": int(round(clearance))}


def detect_slide(ov: Overview, rect: Dict[str, float], fov: Tuple[float, float],
                 overlap: float = 0.1, params: Optional[TissueParams] = None) -> Dict[str, Any]:
    """Tissue, ink, scan regions and a blank-glass spot on one slide.

    ``rect`` is the slide's rectangle in stage µm (``minX``..``maxY``) as the
    layout knows it; the glass is found inside it.
    """
    p = params or TissueParams()
    result: Dict[str, Any] = {"regions": [], "ink": [], "blank": None, "warnings": [],
                              "tissueMm2": 0.0, "tileCount": 0}
    crop = _locate_glass(ov, rect, p, result["warnings"])
    if crop is None:
        return result
    tissue, ink, glass = _classify(crop, ov.colour, ov.upp, p)
    keep = _keep_pieces(tissue, crop, ov.colour, ov.upp, p)
    if ov.colour:
        # ink inside a section (margin dye, pigment, a dot on the tissue) is
        # scanned with it: only what lies outside is reported as left out
        result["ink"] = _ink_marks(ink & ~keep, crop, ov, p)
    result["tissueMm2"] = round(float(keep.sum()) * ov.upp ** 2 / 1e6, 2)
    result["glassLevel"] = [round(float(v + crop.black), 1) for v in glass]
    result["regions"] = _regions(keep, crop, ov, fov, overlap, p)
    result["tileCount"] = sum(len(r["tiles"]) for r in result["regions"])
    od = _optical_density(_blur(crop.img, crop.black, max(1.0, p.smooth_um / ov.upp)), glass)
    result["blank"] = _blank_spot(keep, ink, crop, ov, p, od, fov, result["warnings"])
    if result["blank"] is None:
        result["warnings"].append("No clear glass on this slide for the flat-field reference.")
    if not result["regions"]:
        result["warnings"].append("No tissue found on this slide.")
    return result
