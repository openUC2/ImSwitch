// Pure helpers of the Slide Scanner app: tray geometry, the requests it sends
// and the numbers it shows. No React, no API calls; tested in slideScanner.test.js.
// Positions are stage µm, as the backend's slots (SlideScannerController info).

/** Stage rectangle of a slot {x, y, width, height}: {minX, maxX, minY, maxY}. */
export function slotRect(s) {
  return {
    minX: s.x - s.width / 2,
    maxX: s.x + s.width / 2,
    minY: s.y - s.height / 2,
    maxY: s.y + s.height / 2,
  };
}

/** The rectangle around ``slots``, ``margin`` µm wider on every side. */
export function unionRect(slots, margin = 0) {
  const r = slots.map(slotRect);
  return {
    minX: Math.min(...r.map((q) => q.minX)) - margin,
    maxX: Math.max(...r.map((q) => q.maxX)) + margin,
    minY: Math.min(...r.map((q) => q.minY)) - margin,
    maxY: Math.max(...r.map((q) => q.maxY)) + margin,
  };
}

/** The slot a stage point lies in, or null. */
export function slotAt(slots, x, y) {
  return (
    slots.find((s) => {
      const r = slotRect(s);
      return x >= r.minX && x <= r.maxX && y >= r.minY && y <= r.maxY;
    }) || null
  );
}

/** A point of the tray map turned by ``degrees`` (0 or 180, the setup's
 * experiment.plateMapRotationDeg) about the centre of ``box``; turning twice gives it back. */
export function turnPoint(p, box, degrees) {
  if (degrees !== 180) return p;
  return { x: box.minX + box.maxX - p.x, y: box.minY + box.maxY - p.y };
}

/** The rectangle ``r`` on the map turned by ``degrees`` about the centre of ``box``. */
export function turnRect(r, box, degrees) {
  const a = turnPoint({ x: r.minX, y: r.minY }, box, degrees);
  const b = turnPoint({ x: r.maxX, y: r.maxY }, box, degrees);
  return {
    minX: Math.min(a.x, b.x),
    maxX: Math.max(a.x, b.x),
    minY: Math.min(a.y, b.y),
    maxY: Math.max(a.y, b.y),
  };
}

/** The map section {x, y, w, h} zoomed by ``factor`` (> 1: closer) about the point ``at``,
 * inside ``fit``, the whole of it; null: the whole again. */
export function zoomBox(box, fit, factor, at, minWidth = 1000) {
  const w = Math.max(minWidth, box.w / factor);
  if (w >= fit.w * 0.999) return null;
  const k = w / box.w;
  return panBox({ x: at.x - (at.x - box.x) * k, y: at.y - (at.y - box.y) * k, w, h: box.h * k }, fit, 0, 0);
}

/** The map section moved by (dx, dy); its middle stays on ``fit``. */
export function panBox(box, fit, dx, dy) {
  const inside = (v, size, lo, length) => Math.min(lo + length, Math.max(lo, v + size / 2)) - size / 2;
  return {
    ...box,
    x: inside(box.x + dx, box.w, fit.x, fit.w),
    y: inside(box.y + dy, box.h, fit.y, fit.h),
  };
}

/** A label read above the top left corner of rectangle ``r`` as the user sees it, ``gap``
 * µm above it, on a map turned by ``degrees``: its anchor in stage µm and, when turned,
 * the SVG transform that keeps it upright. */
export function labelAt(r, gap, degrees) {
  if (degrees !== 180) return { x: r.minX, y: r.minY - gap };
  const x = r.maxX;
  const y = r.maxY + gap;
  return { x, y, transform: `rotate(180 ${x} ${y})` };
}

export const sectionLetter = (i) => (i < 26 ? String.fromCharCode(65 + i) : String(i + 1));

/** The slides ticked for scanning, in slot order. */
export const slidesToScan = (slides) =>
  slides.filter((s) => s.scan).sort((a, b) => a.slot - b.slot);

const slotOf = (slots, n) => slots.find((s) => s.slot === n);

/** The objective that scans (the profile's), else the one with the highest magnification. */
export function scanObjective(objectives, slot) {
  const list = objectives?.slots || [];
  return (
    list.find((o) => o.slot === slot) ||
    list.reduce((a, b) => (!a || b.magnification > a.magnification ? b : a), null)
  );
}

/** The objective with the widest field (the fewest lines): the prescan's. */
export function prescanObjective(objectives) {
  const area = (o) => (o.fov?.x || 0) * (o.fov?.y || 0);
  return (objectives?.slots || []).reduce((a, b) => (!a || area(b) > area(a) ? b : a), null);
}

/** startPrescan parameters: the slides to scan swept with ``objective`` (one line per field). */
export function prescanRequest(slots, slides, objective, current, light, speedX = 20000) {
  const area = unionRect(slidesToScan(slides).map((s) => slotOf(slots, s.slot)));
  const overlap = 0.1;
  return {
    ...area,
    dx: Math.max(1, Math.round(objective.fov.x * (1 - overlap))),
    dy: Math.max(1, Math.round(objective.fov.y * (1 - overlap))),
    speedX,
    ...(objective.slot !== current ? { objectiveSlot: objective.slot } : {}),
    ...(light?.name && light.intensity > 0
      ? { illumination: light.name, intensity: light.intensity }
      : {}),
  };
}

/** detectTissue body: the slides to scan, tiled for the field of the objective that scans. */
export function detectRequest(slots, slides, fov, overlap) {
  return {
    slides: slidesToScan(slides).map((s) => ({
      id: `slot${s.slot}`,
      name: s.name || `Slide ${s.slot}`,
      ...slotRect(slotOf(slots, s.slot)),
    })),
    fovX: fov.x,
    fovY: fov.y,
    overlap,
    includeOverview: true,
  };
}

/**
 * detectTissue's answer -> {slot: {sections, blank, ink, warnings, tissueMm2}}.
 * Sections switched off before stay off (same id on the same prescan), and areas
 * drawn by hand are kept.
 */
export function foundFromDetection(result, previous = {}) {
  const out = {};
  for (const [slot, f] of Object.entries(previous)) {
    const manual = (f.sections || []).filter((s) => s.manual);
    if (manual.length) out[slot] = { sections: manual, blank: null, ink: [], warnings: [] };
  }
  for (const slide of result?.slides || []) {
    const slot = Number(String(slide.id).replace("slot", ""));
    const before = previous[slot]?.sections || [];
    const enabled = Object.fromEntries(before.map((s) => [s.id, s.enabled]));
    out[slot] = {
      sections: (slide.regions || [])
        .map((r) => ({ ...r, enabled: enabled[r.id] ?? true }))
        .concat(before.filter((s) => s.manual)),
      blank: slide.blank || null,
      ink: slide.ink || [],
      warnings: slide.warnings || [],
      tissueMm2: slide.tissueMm2 || 0,
    };
  }
  return out;
}

const areaMm2 = (b) => ((b.maxX - b.minX) * (b.maxY - b.minY)) / 1e6;

/** A rectangle drawn by hand (two stage points) as a section of its slide ``slot`` (its
 * {slot, x, y, width, height}): what lies beside the slide is cut off. */
export function manualSection(found, slot, a, b) {
  const drawn = (found[slot.slot]?.sections || []).filter((s) => s.manual);
  const last = Math.max(0, ...drawn.map((s) => Number(s.id.replace("area", "")) || 0));
  const r = slotRect(slot);
  const inside = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const bounds = {
    minX: inside(Math.min(a.x, b.x), r.minX, r.maxX),
    maxX: inside(Math.max(a.x, b.x), r.minX, r.maxX),
    minY: inside(Math.min(a.y, b.y), r.minY, r.maxY),
    maxY: inside(Math.max(a.y, b.y), r.minY, r.maxY),
  };
  return { id: `area${last + 1}`, manual: true, enabled: true, bounds, areaMm2: areaMm2(bounds) };
}

/** What of a slide is scanned (``slide.roi``; English, translated where shown). */
export const ROIS = [
  { value: "tissue", label: "Tissue found" },
  { value: "own", label: "Own areas only" },
  { value: "whole", label: "Whole slide" },
];

/** Whether a section is scanned when the slide's ROI is ``roi``. */
export const inRoi = (roi, section) =>
  !!section.enabled && (roi === "own" ? !!section.manual : roi !== "whole");

const RIM_UM = 1000; // the holder's rim around a slide, left out of "Whole slide"

/** The whole slide as one section, focused where tissue was found on it. */
export function wholeSlide(slot, found) {
  const r = slotRect(slot);
  const bounds = {
    minX: r.minX + RIM_UM,
    maxX: r.maxX - RIM_UM,
    minY: r.minY + RIM_UM,
    maxY: r.maxY - RIM_UM,
  };
  const focusPoints = (found?.sections || []).flatMap((s) => s.focusPoints || []);
  return { id: "whole", manual: true, enabled: true, bounds, focusPoints, areaMm2: areaMm2(bounds) };
}

/** The sections of ``slide`` that are scanned, by its ROI. An area drawn over tissue is
 * focused at the points found on this tissue. */
export function sectionsToScan(slide, found, slot) {
  if (slide.roi === "whole") return slot ? [wholeSlide(slot, found)] : [];
  const sections = found?.sections || [];
  const points = sections.flatMap((s) => s.focusPoints || []);
  return sections
    .filter((s) => inRoi(slide.roi, s))
    .map((s) => {
      if (!s.manual || !s.bounds) return s;
      const { minX, maxX, minY, maxY } = s.bounds;
      return {
        ...s,
        focusPoints: points.filter((p) => p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY),
      };
    });
}

const centreOf = (b) => ({ x: (b.minX + b.maxX) / 2, y: (b.minY + b.maxY) / 2 });

/** Where to look at a slide: on the first section to scan, at the focus point nearest its
 * middle (the middle itself may be a hole in the tissue); without one the slide's centre. */
export function placeOn(slide, found, slot) {
  const onTissue = (s) => s.bounds && (s.focusPoints?.length || s.id !== "whole");
  const section = sectionsToScan(slide, found, slot).find(onTissue);
  if (!section) return { x: slot.x, y: slot.y };
  const c = centreOf(section.bounds);
  const off = (p) => Math.hypot(p.x - c.x, p.y - c.y);
  const [first, ...rest] = section.focusPoints || [];
  const { x, y } = first ? rest.reduce((a, b) => (off(b) < off(a) ? b : a), first) : c;
  return { x, y };
}

/** The part of the map that shows one slide: its sections with a margin, else all of it. */
export function slideView(slide, found, slot) {
  const all = slotRect(slot);
  const b = slide?.roi === "whole" ? [] : (found?.sections || []).map((s) => s.bounds).filter(Boolean);
  if (!b.length) return all;
  const r = {
    minX: Math.min(...b.map((q) => q.minX)),
    maxX: Math.max(...b.map((q) => q.maxX)),
    minY: Math.min(...b.map((q) => q.minY)),
    maxY: Math.max(...b.map((q) => q.maxY)),
  };
  const margin = 1000 + 0.1 * Math.max(r.maxX - r.minX, r.maxY - r.minY);
  return {
    minX: Math.max(all.minX, r.minX - margin),
    maxX: Math.min(all.maxX, r.maxX + margin),
    minY: Math.max(all.minY, r.minY - margin),
    maxY: Math.min(all.maxY, r.maxY + margin),
  };
}

/** planSlideScan / startSlideScan body: what is scanned of the ticked slides. ``focus``
 * ({slot: {z, objectiveSlot}}): the slides focused on their own. */
export function planRequest(slides, found, profile, slots = [], focus = {}) {
  return {
    slides: slidesToScan(slides)
      .map((s) => {
        const f = found[s.slot] || {};
        return {
          slot: s.slot,
          name: s.name || "",
          blank: f.blank ? { x: f.blank.x, y: f.blank.y } : null,
          focus: focus[s.slot]
            ? { z: focus[s.slot].z, objectiveSlot: focus[s.slot].objectiveSlot }
            : null,
          sections: sectionsToScan(s, f, slotOf(slots, s.slot)).map((x) => ({
            id: x.id,
            tiles: x.manual ? [] : x.tiles || [],
            bounds: x.bounds || null,
            focusPoints: x.focusPoints || [],
            areaMm2: x.areaMm2 || 0,
          })),
        };
      })
      .filter((s) => s.sections.length),
    profile,
  };
}

/** What is scanned, in the form of detectTissue's answer: tissueAreaPoints (axon/tissueAreas)
 * makes the areas of the multi-dimensional acquisition from it. */
export function asDetection(slides, found, slots) {
  return {
    slides: slidesToScan(slides).map((s) => ({
      id: `slot${s.slot}`,
      name: s.name || `Slide ${s.slot}`,
      blank: found[s.slot]?.blank || null,
      regions: sectionsToScan(s, found[s.slot], slotOf(slots, s.slot))
        .filter((x) => x.bounds)
        .map(({ bounds: b, focusPoints = [], outlines = [], scanPolygon }) => ({
          bounds: b,
          focusPoints,
          outlines,
          scanPolygon: scanPolygon || [
            [b.minX, b.minY],
            [b.maxX, b.minY],
            [b.maxX, b.maxY],
            [b.minX, b.maxY],
          ],
        })),
    })),
  };
}

/**
 * The corners to click in an overview snapshot: four of the first and of the last
 * slot, as {label, slot, x, y}; ``label`` takes the slot as {n}. "Top" is the slot's
 * low-Y end, as the tray map draws it.
 */
export function calibrationTargets(slots) {
  const sorted = [...slots].sort((a, b) => a.slot - b.slot);
  const ends = sorted.length > 1 ? [sorted[0], sorted[sorted.length - 1]] : sorted;
  const corners = [
    ["Slot {n}, top left corner", "minX", "minY"],
    ["Slot {n}, top right corner", "maxX", "minY"],
    ["Slot {n}, bottom right corner", "maxX", "maxY"],
    ["Slot {n}, bottom left corner", "minX", "maxY"],
  ];
  return ends.flatMap((s) => {
    const r = slotRect(s);
    return corners.map(([label, kx, ky]) => ({
      label,
      slot: s.slot,
      x: r[kx],
      y: r[ky],
    }));
  });
}

/** The message of a failed request: FastAPI's detail, else the error's, else ``fallback``. */
export function errorText(e, fallback) {
  const detail = e?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  return detail?.message || e?.message || fallback;
}

export function formatBytes(n) {
  if (!(n > 0)) return "0 MB";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} kB`;
}

/** "5 512" for a stage coordinate in µm, "–" while it is unknown. Not "5,512": in half of
 * Europe that is five and a half. */
export const formatUm = (v) =>
  Number.isFinite(v) ? String(Math.round(v)).replace(/\B(?=(\d{3})+$)/g, "\u202f") : "–";

/** Free bytes left on a drive after a scan of ``bytes``; null when either is unknown. */
export const freeAfter = (device, bytes) =>
  Number.isFinite(device?.usage?.free) && bytes > 0 ? device.usage.free - bytes : null;

/** "45 s", "12 min", "2 h 05 min". */
export function formatSeconds(s) {
  if (!(s >= 0)) return "–";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  const m = Math.round((s % 3600) / 60);
  return `${Math.floor(s / 3600)} h ${String(m).padStart(2, "0")} min`;
}
