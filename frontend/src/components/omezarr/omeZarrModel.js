// Pure helpers for the OME-Zarr viewer: NGFF metadata, pyramid level and tile choice,
// contrast and channel compositing. No I/O and no zarrita here, so Jest can test it.

const PALETTE = [
  [0, 255, 0],
  [255, 0, 255],
  [0, 255, 255],
  [255, 255, 0],
  [255, 0, 0],
  [0, 0, 255],
];

/** A TIFF file: the server reads it as a zarr store (/FileManager/tiffzarr). */
export const isTiff = (name) => /\.tiff?$/i.test(name || "");

/**
 * Absolute URL of the zarr store for a path below the server's data folder: the folder
 * itself (/imswitch/data), or for a TIFF the server's zarr view of the file.
 */
export function dataUrl(ip, port, path) {
  if (/^https?:\/\//.test(path)) return path.replace(/\/+$/, "");
  const rel = path.replace(/^\/imswitch\/data/, "").replace(/\/+$/, "");
  const root = isTiff(rel) ? "/imswitch/api/FileManager/tiffzarr" : "/imswitch/data";
  return `${ip}:${port}${root}${rel.startsWith("/") ? rel : `/${rel}`}`;
}

/** What an NGFF group is: an image, a plate, a well, or something else. */
export function readNgff(attrs) {
  const a = attrs?.ome || attrs || {}; // NGFF 0.5 nests everything under "ome"
  if (a.multiscales?.length) return { kind: "image", multiscales: a.multiscales[0], omero: a.omero };
  if (a.plate) return { kind: "plate", wells: (a.plate.wells || []).map((w) => w.path) };
  if (a.well) return { kind: "well", images: (a.well.images || []).map((i) => i.path) };
  return { kind: "unknown" };
}

function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function dtypeMax(dtype) {
  const m = /^u?int(8|16|32)$/.exec(dtype);
  if (!m) return null;
  return dtype.startsWith("u") ? 2 ** Number(m[1]) - 1 : 2 ** (Number(m[1]) - 1) - 1;
}

/**
 * Describe an NGFF image from its multiscales/omero metadata and the shape of every level.
 * Missing axes (2D, 3D images) get size 1; levels carry their downsampling factor.
 */
export function describeImage(ngff, levelShapes, dtype) {
  const ms = ngff.multiscales;
  const shape0 = levelShapes[0];
  const axes = (ms.axes || "tczyx".slice(5 - shape0.length).split("")).map((a) =>
    (typeof a === "string" ? a : a.name).toLowerCase(),
  );
  const size = (name) => (axes.includes(name) ? shape0[axes.indexOf(name)] : 1);
  const xi = axes.indexOf("x");
  const levels = ms.datasets.map((d, i) => ({
    path: d.path,
    shape: levelShapes[i],
    factor: Math.max(1, Math.round(shape0[xi] / levelShapes[i][xi])),
  }));
  const scale = (ms.datasets[0].coordinateTransformations || []).find((t) => t.type === "scale");
  const xAxis = ms.axes?.[xi];
  const nC = size("c");
  const omeroChannels = ngff.omero?.channels || [];
  // A colour camera's r, g, b: shown as they are. Stretching each one alone would change the
  // colours of a stained slide.
  const colour =
    dtype === "uint8" && nC > 0 && nC % 3 === 0 && omeroChannels.length === nC &&
    omeroChannels.every((ch, i) => (ch.color || "").toUpperCase() === ["FF0000", "00FF00", "0000FF"][i % 3]);
  const allWhite = omeroChannels.every((ch) => (ch.color || "").toUpperCase() === "FFFFFF");
  const max = dtypeMax(dtype);
  const channels = Array.from({ length: nC }, (_, i) => {
    const o = omeroChannels[i] || {};
    const win = o.window || {};
    const full = win.start == null || win.end == null || (win.start <= 0 && max != null && win.end >= max);
    return {
      label: o.label || `Channel ${i + 1}`,
      rgb: nC > 1 && (allWhite || !hexToRgb(o.color)) ? PALETTE[i % PALETTE.length] : hexToRgb(o.color) || [255, 255, 255],
      visible: o.active !== false && (nC <= 4 || i < 4),
      start: full ? 0 : win.start,
      end: full ? max ?? 1 : win.end,
      auto: full && !colour, // the stored window says nothing; replace it from the data once loaded
    };
  });
  return {
    axes,
    sizes: { t: size("t"), c: nC, z: size("z"), y: size("y"), x: size("x") },
    levels,
    pixelSize: scale ? scale.scale[xi] : null,
    unit: (typeof xAxis === "object" && xAxis.unit) || "",
    channels,
    colour,
  };
}

/** Coarsest level whose pixels are still no larger than a screen pixel at this zoom. */
export function pickLevel(levels, zoom) {
  let best = 0;
  levels.forEach((l, i) => {
    if (l.factor * zoom <= 1 && l.factor > levels[best].factor) best = i;
  });
  return best;
}

/**
 * Chunk-aligned tiles of a level that intersect the canvas.
 * view = {x, y, zoom}: level-0 pixel at the canvas top-left and canvas pixels per level-0 pixel.
 */
export function tilesInView(level, chunkYX, view, width, height) {
  const [H, W] = level.shape.slice(-2);
  const [ch, cw] = chunkYX;
  const f = level.factor;
  const range = (start, extent, chunk, total) => {
    const a = Math.max(0, Math.floor(start / f / chunk));
    const b = Math.min(Math.ceil(total / chunk) - 1, Math.floor((start + extent) / f / chunk));
    return [a, b];
  };
  const [ty0, ty1] = range(view.y, height / view.zoom, ch, H);
  const [tx0, tx1] = range(view.x, width / view.zoom, cw, W);
  const tiles = [];
  for (let ty = ty0; ty <= ty1; ty++) {
    for (let tx = tx0; tx <= tx1; tx++) {
      const y0 = ty * ch;
      const x0 = tx * cw;
      tiles.push({ ty, tx, y0, x0, h: Math.min(ch, H - y0), w: Math.min(cw, W - x0) });
    }
  }
  return tiles;
}

const VIEW_PIXELS = 48e6; // at most drawn from one level at once ...
const VIEW_BYTES = 200e6; // ... and at most read for it

/** Pixels of one level that may be loaded at once, for an image of this many channels. */
export function viewBudget(channels, dtype) {
  const bytes = Number(/(8|16|32|64)$/.exec(dtype || "")?.[1] || 16) / 8;
  return Math.min(VIEW_PIXELS, VIEW_BYTES / (Math.max(1, channels) * bytes));
}

const area = (tiles) => tiles.reduce((sum, tile) => sum + tile.w * tile.h, 0);

/**
 * What to draw for a view: [{level, tiles}], coarse first, each at most `budget` pixels.
 *
 * The coarsest level lies below, so panning shows no holes; on top the level that suits the zoom,
 * or the next coarser one that is not too much to load: a slide is 2000 megapixels at full
 * resolution. `partial`: even the coarsest is too much here (a file without small levels, zoomed
 * out), so only the middle of the view is drawn.
 */
export function planView(levels, chunksOf, view, width, height, budget) {
  const tiles = (i) => tilesInView(levels[i], chunksOf(i), view, width, height);
  const byFactor = levels.map((_, i) => i).sort((a, b) => levels[a].factor - levels[b].factor);
  const coarsest = byFactor[byFactor.length - 1];
  const below = tiles(coarsest);
  if (area(below) > budget) {
    const cx = (view.x + width / view.zoom / 2) / levels[coarsest].factor;
    const cy = (view.y + height / view.zoom / 2) / levels[coarsest].factor;
    const far = (tile) => Math.hypot(tile.x0 + tile.w / 2 - cx, tile.y0 + tile.h / 2 - cy);
    let left = budget;
    const middle = below
      .sort((a, b) => far(a) - far(b))
      .filter((tile) => (left -= tile.w * tile.h) >= 0);
    return { layers: [{ level: coarsest, tiles: middle }], partial: true };
  }
  const layers = [{ level: coarsest, tiles: below }];
  for (let k = byFactor.indexOf(pickLevel(levels, view.zoom)); byFactor[k] !== coarsest; k++) {
    const fine = tiles(byFactor[k]);
    if (area(fine) <= budget) {
      layers.push({ level: byFactor[k], tiles: fine });
      break;
    }
  }
  return { layers, partial: false };
}

/** The middle of a level, at most size x size pixels: enough to choose the contrast. */
export function sampleBlock([h, w], size = 2048) {
  const from = (n) => Math.max(0, Math.floor((n - size) / 2));
  return { y0: from(h), y1: Math.min(h, from(h) + size), x0: from(w), x1: Math.min(w, from(w) + size) };
}

/** Values by key; beyond `limit` bytes the ones not asked for longest go. */
export class ByteCache {
  constructor(limit) {
    this.limit = limit;
    this.clear();
  }

  clear() {
    this.items = new Map();
    this.bytes = 0;
  }

  get(key) {
    const item = this.items.get(key);
    if (!item) return undefined;
    this.items.delete(key);
    this.items.set(key, item);
    return item.value;
  }

  set(key, value, bytes = 0) {
    this.bytes += bytes - (this.items.get(key)?.bytes || 0);
    this.items.delete(key);
    this.items.set(key, { value, bytes });
    for (const [old, item] of this.items) {
      if (this.bytes <= this.limit || old === key) break;
      this.items.delete(old);
      this.bytes -= item.bytes;
    }
  }
}

/** View to open an image with: all of it, or its middle when all of it is too much to load. */
export function firstView(sizes, levels, width, height, budget) {
  const all = fitView(sizes.x, sizes.y, width, height);
  const [h, w] = levels[levels.length - 1].shape.slice(-2);
  if (h * w <= budget) return all;
  const factor = levels[levels.length - 1].factor;
  const zoom = Math.sqrt((width * height) / (budget / 3)) / factor; // chunks reach beyond the view
  return { zoom, x: sizes.x / 2 - width / zoom / 2, y: sizes.y / 2 - height / zoom / 2 };
}

/** View that fits a w x h image into the canvas, centred. */
export function fitView(w, h, width, height) {
  const zoom = Math.min(width / w, height / h) || 1;
  return { zoom, x: w / 2 - width / zoom / 2, y: h / 2 - height / zoom / 2 };
}

/**
 * The crop a deconvolution preview uses: size x size full-resolution pixels centred on the view and
 * kept inside the image, the way the server places it. cx, cy is the centre to send.
 */
export function cropAt(view, width, height, size, imgW, imgH) {
  const w = Math.min(size, imgW);
  const h = Math.min(size, imgH);
  const x0 = Math.round(Math.min(Math.max(view.x + width / view.zoom / 2 - w / 2, 0), imgW - w));
  const y0 = Math.round(Math.min(Math.max(view.y + height / view.zoom / 2 - h / 2, 0), imgH - h));
  return { x0, y0, w, h, cx: x0 + Math.floor(w / 2), cy: y0 + Math.floor(h / 2) };
}

/** Zoom by `factor` keeping the image point under canvas pixel (sx, sy) fixed. */
export function zoomAt(view, sx, sy, factor) {
  const zoom = Math.min(64, Math.max(1e-4, view.zoom * factor));
  return { zoom, x: view.x + sx / view.zoom - sx / zoom, y: view.y + sy / view.zoom - sy / zoom };
}

/** 0.1 / 99.9 percentile window of a plane (sampled), and the plane's maximum. */
export function autoWindow(data) {
  const step = Math.max(1, Math.floor(data.length / 65536));
  const sample = [];
  let max = -Infinity;
  for (let i = 0; i < data.length; i += step) sample.push(data[i]);
  for (let i = 0; i < data.length; i++) if (data[i] > max) max = data[i];
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.001)] ?? 0;
  let hi = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.999))] ?? 1;
  if (hi <= lo) hi = lo + 1;
  return { start: lo, end: hi, max: Number.isFinite(max) ? max : 1 };
}

/** Additive blend of the visible channels into an RGBA buffer (Uint8ClampedArray clamps). */
export function compositeRGBA(planes, channels, out) {
  out.fill(0);
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    const p = planes[c];
    if (!ch.visible || !p) continue;
    const s = 1 / Math.max(1e-9, ch.end - ch.start);
    const [r, g, b] = ch.rgb;
    for (let i = 0, j = 0; i < p.length; i++, j += 4) {
      const v = Math.min(1, Math.max(0, (p[i] - ch.start) * s));
      out[j] += v * r;
      out[j + 1] += v * g;
      out[j + 2] += v * b;
    }
  }
  for (let j = 3; j < out.length; j += 4) out[j] = 255;
  return out;
}

/**
 * Where an image is listed, and as what. Everything a run wrote is under the run, whose folder starts
 * with its start time; the areas of a scan have their own name: "<run>_<scan>0_<time point>_<scan>_0_<area>"
 * is the OME-Zarr of an area, or the folder with its "stitched.ome.tif".
 */
export function placeOf({ name = "", folder = "" }) {
  const parts = folder.split("/");
  const at = parts.findIndex((part) => /^\d{8}_\d{6}/.test(part));
  const inside = at < 0 ? [] : parts.slice(at + 1);
  const file = name.replace(/(\.ome)?\.(zarr|tiff?)$/i, "");
  const stem = inside.length && file === "stitched" ? inside.join("/") : [...inside, file].join("/");
  const area = /^\d{8}_\d{6}_(.+?)(\d+)_(\d+)_\1_\2_(.+)$/.exec(at < 0 ? "" : stem);
  return {
    folder: at < 0 ? folder : parts.slice(0, at + 1).join("/"),
    label: area ? area[4] + (Number(area[3]) ? ` t${area[3]}` : "") : stem,
  };
}

/** Images from /FileManager/datasets grouped by run, newest run first. */
export function groupByFolder(datasets) {
  const groups = new Map();
  for (const d of datasets) {
    const { folder, label } = placeOf(d);
    const g = groups.get(folder) || { folder, modifiedTime: 0, items: [] };
    g.items.push({ ...d, label });
    g.modifiedTime = Math.max(g.modifiedTime, d.modifiedTime);
    groups.set(folder, g);
  }
  const list = [...groups.values()];
  const order = (a, b) => a.localeCompare(b, undefined, { numeric: true });
  const extra = (d) => Number(d.label.includes("/")); // in a folder of its own, such as the flat field: last
  list.forEach((g) =>
    g.items.sort((a, b) => extra(a) - extra(b) || order(a.label, b.label) || order(a.path || "", b.path || "")),
  );
  return list.sort((a, b) => b.modifiedTime - a.modifiedTime);
}
