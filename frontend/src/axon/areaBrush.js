// src/axon/areaBrush.js
// Brush editing of plate-map areas (pure, unit-tested in areaBrush.test.js).
//
// An area is made of something the brush can paint: the tissue of an area
// from "Detect tissue" (its tissueOutlines), else its outline (a freehand,
// rectangle or circle area). The stroke paints that into a raster mask
// (Add sets cells, Erase clears them); on release the mask is traced back
// into outline loops. A tissue area's scan outline is the tissue grown by the
// margin Detect tissue uses (marginUm + 0.71 of a tile step, so tiling by
// "field centre inside" still reaches the tissue edge). Loops follow the
// even-odd rule, so an erased hole or a piece split off stays one area: one
// scan region, one image. Positions are stage µm throughout.
import * as wsUtils from "./WellSelectorUtils.js";

export const TISSUE_MARGIN_UM = 400; // StageMapController TissueDetectionRequest.marginUm
export const DEFAULT_CELL_UM = 20;
const MAX_CELLS = 3e6; // a mask never gets larger than this (cells grow coarser)
const MIN_LOOP_CELLS = 2; // traced loops smaller than this many cells are noise

// --------------------------------------------------------------------------- //
// Loops
// --------------------------------------------------------------------------- //
/** Even-odd: inside when inside an odd number of the loops. */
export function insideLoops(pt, loops) {
  let n = 0;
  (loops || []).forEach((loop) => {
    if (wsUtils.isPointInPolygon(pt, loop)) n += 1;
  });
  return n % 2 === 1;
}

export function loopsBounds(loops) {
  const b = { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity };
  (loops || []).forEach((loop) =>
    (loop || []).forEach((p) => {
      b.minX = Math.min(b.minX, p.x);
      b.minY = Math.min(b.minY, p.y);
      b.maxX = Math.max(b.maxX, p.x);
      b.maxY = Math.max(b.maxY, p.y);
    }),
  );
  return b;
}

/** Enclosed area of a loop (µm², unsigned). */
export function loopArea(loop) {
  let a = 0;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    a += (loop[j].x + loop[i].x) * (loop[j].y - loop[i].y);
  }
  return Math.abs(a / 2);
}

const CIRCLE_VERTICES = 64;

/** The loops a point's area consists of: brushed loops, its outline, or its rectangle/circle. */
export function regionLoops(point) {
  if (!point) return [];
  if (Array.isArray(point.polygons) && point.polygons.length > 0) return point.polygons;
  if (Array.isArray(point.polygon) && point.polygon.length >= 3) return [point.polygon];
  if (point.shape === "rectangle" && (point.rectPlusX || point.rectMinusX)) {
    const { x, y } = point;
    return [[
      { x: x - point.rectMinusX, y: y - point.rectMinusY },
      { x: x + point.rectPlusX, y: y - point.rectMinusY },
      { x: x + point.rectPlusX, y: y + point.rectPlusY },
      { x: x - point.rectMinusX, y: y + point.rectPlusY },
    ]];
  }
  if (point.shape === "circle" && point.circleRadiusX > 0) {
    const ry = point.circleRadiusY || point.circleRadiusX;
    return [Array.from({ length: CIRCLE_VERTICES }, (_, k) => {
      const a = (2 * Math.PI * k) / CIRCLE_VERTICES;
      return { x: point.x + point.circleRadiusX * Math.cos(a), y: point.y + ry * Math.sin(a) };
    })];
  }
  return [];
}

/** True for an area from Detect tissue (or brushed into being): the brush paints its tissue. */
export const isTissueArea = (point) =>
  Array.isArray(point?.tissueOutlines) && point.tissueOutlines.length > 0;

function distanceToLoops(pt, loops) {
  let best = Infinity;
  (loops || []).forEach((loop) => {
    for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
      const a = loop[j];
      const b = loop[i];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const t = Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / (dx * dx + dy * dy || 1)));
      best = Math.min(best, Math.hypot(pt.x - a.x - t * dx, pt.y - a.y - t * dy));
    }
  });
  return best;
}

/**
 * The point a stroke starting at ``pt`` edits: the last area containing it,
 * else (``reach`` > 0, an adding stroke) the nearest area whose outline comes
 * within ``reach`` µm; -1 for none.
 */
export function brushTarget(pointList, pt, reach = 0) {
  const list = pointList || [];
  for (let i = list.length - 1; i >= 0; i--) {
    const loops = regionLoops(list[i]);
    if (loops.length && insideLoops(pt, loops)) return i;
  }
  let best = -1;
  let bestD = reach;
  list.forEach((p, i) => {
    const loops = regionLoops(p);
    if (!loops.length) return;
    const d = distanceToLoops(pt, loops);
    if (d <= bestD) {
      best = i;
      bestD = d;
    }
  });
  return best;
}

// --------------------------------------------------------------------------- //
// Masks: cells on a grid aligned to multiples of the cell size
// --------------------------------------------------------------------------- //
/** Cell size for a mask over these bounds: ``preferred`` unless that is too many cells. */
export function cellFor(bounds, preferred = DEFAULT_CELL_UM) {
  const area = Math.max(0, bounds.maxX - bounds.minX) * Math.max(0, bounds.maxY - bounds.minY);
  return Math.max(preferred, Math.sqrt(area / MAX_CELLS));
}

/** An empty mask covering ``bounds``. */
export function createMask(bounds, cell) {
  const x0 = Math.floor(bounds.minX / cell) * cell;
  const y0 = Math.floor(bounds.minY / cell) * cell;
  const w = Math.max(1, Math.ceil((bounds.maxX - x0) / cell));
  const h = Math.max(1, Math.ceil((bounds.maxY - y0) / cell));
  return { x0, y0, cell, w, h, data: new Uint8Array(w * h) };
}

const maskBounds = (m) => ({ minX: m.x0, minY: m.y0, maxX: m.x0 + m.w * m.cell, maxY: m.y0 + m.h * m.cell });

/** The loops rasterized (cell centres inside them, even-odd), ``padUm`` of room around. */
export function maskFromLoops(loops, cell, padUm = 0) {
  const b = loopsBounds(loops);
  const mask = createMask(
    { minX: b.minX - padUm, minY: b.minY - padUm, maxX: b.maxX + padUm, maxY: b.maxY + padUm },
    cell,
  );
  const edges = [];
  (loops || []).forEach((loop) => {
    if (!loop || loop.length < 3) return;
    for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) edges.push([loop[j], loop[i]]);
  });
  for (let r = 0; r < mask.h; r++) {
    const y = mask.y0 + (r + 0.5) * cell;
    const xs = [];
    edges.forEach(([a, c]) => {
      if ((a.y > y) !== (c.y > y)) xs.push(a.x + ((y - a.y) / (c.y - a.y)) * (c.x - a.x));
    });
    xs.sort((p, q) => p - q);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const c0 = Math.max(0, Math.ceil((xs[k] - mask.x0) / cell - 0.5));
      const c1 = Math.min(mask.w - 1, Math.ceil((xs[k + 1] - mask.x0) / cell - 0.5) - 1);
      for (let c = c0; c <= c1; c++) mask.data[r * mask.w + c] = 1;
    }
  }
  return mask;
}

/** The mask, grown (with some room to spare) so that it covers ``bounds``. */
export function ensureCovers(mask, bounds) {
  const m = maskBounds(mask);
  if (bounds.minX >= m.minX && bounds.minY >= m.minY && bounds.maxX <= m.maxX && bounds.maxY <= m.maxY) {
    return mask;
  }
  const pad = 20 * mask.cell;
  const grown = createMask(
    {
      minX: Math.min(m.minX, bounds.minX - pad),
      minY: Math.min(m.minY, bounds.minY - pad),
      maxX: Math.max(m.maxX, bounds.maxX + pad),
      maxY: Math.max(m.maxY, bounds.maxY + pad),
    },
    mask.cell,
  );
  if (grown.w * grown.h > 2 * MAX_CELLS) return mask; // paint stays inside the mask
  const dx = Math.round((mask.x0 - grown.x0) / mask.cell);
  const dy = Math.round((mask.y0 - grown.y0) / mask.cell);
  for (let r = 0; r < mask.h; r++) {
    grown.data.set(mask.data.subarray(r * mask.w, (r + 1) * mask.w), (r + dy) * grown.w + dx);
  }
  return grown;
}

/** A disc of radius ``r`` at (x, y): value 1 adds, 0 erases. Returns the (maybe grown) mask. */
export function paintDisc(mask, x, y, r, value) {
  const m = value ? ensureCovers(mask, { minX: x - r, minY: y - r, maxX: x + r, maxY: y + r }) : mask;
  const { x0, y0, cell, w, h, data } = m;
  const c0 = Math.max(0, Math.floor((x - r - x0) / cell));
  const c1 = Math.min(w - 1, Math.floor((x + r - x0) / cell));
  const q0 = Math.max(0, Math.floor((y - r - y0) / cell));
  const q1 = Math.min(h - 1, Math.floor((y + r - y0) / cell));
  for (let q = q0; q <= q1; q++) {
    const cy = y0 + (q + 0.5) * cell - y;
    for (let c = c0; c <= c1; c++) {
      const cx = x0 + (c + 0.5) * cell - x;
      if (cx * cx + cy * cy <= r * r) data[q * w + c] = value;
    }
  }
  return m;
}

/**
 * Every cell within ``r`` of the segment ``a``-``b`` (a capsule), so a fast
 * drag leaves no gaps and the stroke's edge is straight: discs stamped along
 * the way left scallops, and the slivers they spared at an area's edge kept
 * the scan outline (and its tiles) where the tissue had been erased.
 */
export function paintSegment(mask, a, b, r, value) {
  const box = {
    minX: Math.min(a.x, b.x) - r,
    minY: Math.min(a.y, b.y) - r,
    maxX: Math.max(a.x, b.x) + r,
    maxY: Math.max(a.y, b.y) + r,
  };
  const m = value ? ensureCovers(mask, box) : mask;
  const { x0, y0, cell, w, h, data } = m;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  const c0 = Math.max(0, Math.floor((box.minX - x0) / cell));
  const c1 = Math.min(w - 1, Math.floor((box.maxX - x0) / cell));
  const q0 = Math.max(0, Math.floor((box.minY - y0) / cell));
  const q1 = Math.min(h - 1, Math.floor((box.maxY - y0) / cell));
  for (let q = q0; q <= q1; q++) {
    const py = y0 + (q + 0.5) * cell;
    for (let c = c0; c <= c1; c++) {
      const px = x0 + (c + 0.5) * cell;
      const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / len2)) : 0;
      const ex = px - a.x - t * dx;
      const ey = py - a.y - t * dy;
      if (ex * ex + ey * ey <= r * r) data[q * w + c] = value;
    }
  }
  return m;
}

/**
 * Clear what is thinner than three cells inside ``box`` (µm, a stroke's
 * extent): the sliver an eraser leaves along an edge it only just reached,
 * which would otherwise keep the scan outline there. Elsewhere the mask is
 * untouched, so a thin line painted on purpose survives later strokes.
 */
export function openMask(mask, box) {
  const { x0, y0, cell, w, h, data } = mask;
  const c0 = Math.max(0, Math.floor((box.minX - x0) / cell) - 2);
  const c1 = Math.min(w - 1, Math.ceil((box.maxX - x0) / cell) + 2);
  const q0 = Math.max(0, Math.floor((box.minY - y0) / cell) - 2);
  const q1 = Math.min(h - 1, Math.ceil((box.maxY - y0) / cell) + 2);
  if (c1 < c0 || q1 < q0) return mask;
  const set = (c, r) => c >= 0 && r >= 0 && c < w && r < h && data[r * w + c] === 1;
  const W = c1 - c0 + 3;
  const eroded = new Uint8Array(W * (q1 - q0 + 3));
  for (let r = q0 - 1; r <= q1 + 1; r++) {
    for (let c = c0 - 1; c <= c1 + 1; c++) {
      let all = 1;
      for (let k = 0; k < 9 && all; k++) all = set(c + (k % 3) - 1, r + Math.floor(k / 3) - 1) ? 1 : 0;
      eroded[(r - q0 + 1) * W + (c - c0 + 1)] = all;
    }
  }
  for (let r = q0; r <= q1; r++) {
    for (let c = c0; c <= c1; c++) {
      if (!data[r * w + c]) continue;
      let any = 0;
      for (let k = 0; k < 9 && !any; k++) {
        any = eroded[(r - q0 + 1 + Math.floor(k / 3) - 1) * W + (c - c0 + 1 + (k % 3) - 1)];
      }
      data[r * w + c] = any;
    }
  }
  return mask;
}

export const maskIsEmpty = (mask) => !mask.data.some((v) => v);

// Squared Euclidean distance transform along one line (Felzenszwalb & Huttenlocher).
function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k -= 1;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k += 1;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k += 1;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

/** The mask grown by ``r`` µm (Euclidean), with room for the growth. */
export function dilate(mask, r) {
  const pad = Math.ceil(r / mask.cell) + 1;
  const out = createMask(
    {
      minX: mask.x0 - pad * mask.cell,
      minY: mask.y0 - pad * mask.cell,
      maxX: mask.x0 + (mask.w + pad) * mask.cell,
      maxY: mask.y0 + (mask.h + pad) * mask.cell,
    },
    mask.cell,
  );
  const { w, h } = out;
  const dist = new Float64Array(w * h).fill(1e20);
  for (let r0 = 0; r0 < mask.h; r0++) {
    for (let c = 0; c < mask.w; c++) {
      if (mask.data[r0 * mask.w + c]) dist[(r0 + pad) * w + c + pad] = 0;
    }
  }
  const n = Math.max(w, h);
  const f = new Float64Array(n);
  const d = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  for (let c = 0; c < w; c++) {
    for (let q = 0; q < h; q++) f[q] = dist[q * w + c];
    edt1d(f, h, d, v, z);
    for (let q = 0; q < h; q++) dist[q * w + c] = d[q];
  }
  for (let q = 0; q < h; q++) {
    for (let c = 0; c < w; c++) f[c] = dist[q * w + c];
    edt1d(f, w, d, v, z);
    for (let c = 0; c < w; c++) dist[q * w + c] = d[c];
  }
  const lim = (r / mask.cell) ** 2;
  for (let i = 0; i < w * h; i++) out.data[i] = dist[i] <= lim ? 1 : 0;
  return out;
}

// --------------------------------------------------------------------------- //
// Tracing: boundary edges between set and clear cells, chained into loops
// --------------------------------------------------------------------------- //
function douglasPeucker(pts, tol) {
  const keep = new Uint8Array(pts.length);
  keep[0] = 1;
  keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [i0, i1] = stack.pop();
    const a = pts[i0];
    const b = pts[i1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    let worst = -1;
    let worstD = tol;
    for (let i = i0 + 1; i < i1; i++) {
      const dist = Math.abs(dy * (pts[i].x - a.x) - dx * (pts[i].y - a.y)) / len;
      if (dist > worstD) {
        worst = i;
        worstD = dist;
      }
    }
    if (worst > 0) {
      keep[worst] = 1;
      stack.push([i0, worst], [worst, i1]);
    }
  }
  return pts.filter((_, i) => keep[i]);
}

function simplifyLoop(pts, tol) {
  if (pts.length <= 4) return pts;
  let far = 0;
  let farD = -1;
  pts.forEach((p, i) => {
    const d = (p.x - pts[0].x) ** 2 + (p.y - pts[0].y) ** 2;
    if (d > farD) {
      far = i;
      farD = d;
    }
  });
  const a = douglasPeucker(pts.slice(0, far + 1), tol);
  const b = douglasPeucker(pts.slice(far).concat([pts[0]]), tol);
  return a.slice(0, -1).concat(b.slice(0, -1));
}

function boundaryEdges(mask) {
  const { w, h, data } = mask;
  const set = (c, r) => c >= 0 && r >= 0 && c < w && r < h && data[r * w + c] === 1;
  const corner = (c, r) => r * (w + 1) + c;
  const from = [];
  const to = [];
  const edge = (a, b) => {
    from.push(a);
    to.push(b);
  };
  // The set cell is on the right of every edge (y down): top edges run east,
  // right edges south, bottom edges west, left edges north.
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (!set(c, r)) continue;
      if (!set(c, r - 1)) edge(corner(c, r), corner(c + 1, r));
      if (!set(c + 1, r)) edge(corner(c + 1, r), corner(c + 1, r + 1));
      if (!set(c, r + 1)) edge(corner(c + 1, r + 1), corner(c, r + 1));
      if (!set(c - 1, r)) edge(corner(c, r + 1), corner(c, r));
    }
  }
  return { from, to };
}

/** Outline loops of the set cells (outer outlines and holes alike), in µm, simplified. */
export function maskLoops(mask, tolerance = 0.75 * mask.cell) {
  const { w, x0, y0, cell } = mask;
  const { from, to } = boundaryEdges(mask);
  const outA = new Map(); // start corner -> first / second edge starting there
  const outB = new Map();
  from.forEach((f, e) => (outA.has(f) ? outB.set(f, e) : outA.set(f, e)));
  const used = new Uint8Array(from.length);
  const xy = (k) => ({ c: k % (w + 1), r: Math.floor(k / (w + 1)) });
  const loops = [];
  for (let start = 0; start < from.length; start++) {
    if (used[start]) continue;
    const corners = [];
    let e = start;
    while (e !== undefined && !used[e]) {
      used[e] = 1;
      corners.push(from[e]);
      const a = outA.get(to[e]);
      const b = outB.get(to[e]);
      if (b === undefined) e = a;
      else {
        // Two cells touching at a corner only: always turn right, so their
        // outlines stay apart.
        const p = xy(from[e]);
        const q = xy(to[e]);
        const qa = xy(to[a]);
        const right = (q.c - p.c) * (qa.r - q.r) - (q.r - p.r) * (qa.c - q.c) > 0;
        e = right ? a : b;
      }
    }
    if (corners.length < 4) continue;
    const pts = corners.map((k) => {
      const { c, r } = xy(k);
      return { x: x0 + c * cell, y: y0 + r * cell };
    });
    // Corners where the outline does not turn carry nothing.
    const turning = pts.filter((p, i) => {
      const a = pts[(i + pts.length - 1) % pts.length];
      const b = pts[(i + 1) % pts.length];
      return (p.x - a.x) * (b.y - p.y) - (p.y - a.y) * (b.x - p.x) !== 0;
    });
    const loop = simplifyLoop(turning, tolerance);
    if (loop.length >= 3 && loopArea(loop) >= MIN_LOOP_CELLS * cell * cell) loops.push(loop);
  }
  return loops;
}

// --------------------------------------------------------------------------- //
// From a painted mask back to a plate-map area
// --------------------------------------------------------------------------- //
/** A mask of what a point's area is made of, for the brush to paint into. */
export function areaMask(point, cell = DEFAULT_CELL_UM) {
  const loops = isTissueArea(point) ? point.tissueOutlines : regionLoops(point);
  if (!loops.length) return null;
  return maskFromLoops(loops, cellFor(loopsBounds(loops), cell));
}

/**
 * ``point`` with its area replaced by the painted ``mask``: outline loops,
 * tiles, focus points kept where the area still is. ``tissue`` makes the
 * mask the tissue and grows the scan outline from it. Null when the mask is
 * empty (the whole area was erased).
 */
export function brushedArea(point, mask, { fovX, fovY, overlap = 0, marginUm = TISSUE_MARGIN_UM, tissue }) {
  const made = maskLoops(mask);
  if (!made.length) return null;
  const step = Math.max(fovX || 0, fovY || 0) * (1 - (overlap || 0));
  const scan = tissue ? maskLoops(dilate(mask, marginUm + 0.71 * step)) : made;
  if (!scan.length) return null;
  const polygon = scan.reduce((a, b) => (loopArea(b) > loopArea(a) ? b : a));
  const b = loopsBounds(scan);
  const z = point.z ?? 0;
  const tiles = fovX > 0 && fovY > 0 ? wsUtils.generateLoopsScanPositions(scan, fovX, fovY, overlap) : [];
  const out = {
    ...point,
    x: (b.minX + b.maxX) / 2,
    y: (b.minY + b.maxY) / 2,
    shape: "",
    rectPlusX: 0,
    rectMinusX: 0,
    rectPlusY: 0,
    rectMinusY: 0,
    circleRadiusX: 0,
    circleRadiusY: 0,
    areaType: point.areaType || "free_scan",
    polygon,
    polygons: scan,
    focusPoints: (point.focusPoints || []).filter((p) => insideLoops(p, made)),
    neighborPointList: tiles.map((t) => ({ x: t.x, y: t.y, z, iX: t.iX, iY: t.iY })),
  };
  if (tissue) out.tissueOutlines = made;
  return out;
}
