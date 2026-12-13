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

/** A rectangle drawn by hand (two stage points) as a section of its slide. */
export function manualSection(found, slot, a, b) {
  const n = (found[slot]?.sections || []).filter((s) => s.manual).length + 1;
  const bounds = {
    minX: Math.min(a.x, b.x),
    maxX: Math.max(a.x, b.x),
    minY: Math.min(a.y, b.y),
    maxY: Math.max(a.y, b.y),
  };
  const areaMm2 = ((bounds.maxX - bounds.minX) * (bounds.maxY - bounds.minY)) / 1e6;
  return { id: `area${n}`, manual: true, enabled: true, bounds, areaMm2 };
}

/** planSlideScan / startSlideScan body: switched-on sections of the slides to scan. */
export function planRequest(slides, found, profile) {
  return {
    slides: slidesToScan(slides)
      .map((s) => {
        const f = found[s.slot] || {};
        return {
          slot: s.slot,
          name: s.name || "",
          blank: f.blank ? { x: f.blank.x, y: f.blank.y } : null,
          sections: (f.sections || [])
            .filter((x) => x.enabled)
            .map((x) => ({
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

/**
 * The corners to click in an overview snapshot: four of the first and of the last
 * slot, as {label, slot, x, y}. "Top" is the slot's low-Y end, as the tray map draws it.
 */
export function calibrationTargets(slots) {
  const sorted = [...slots].sort((a, b) => a.slot - b.slot);
  const ends = sorted.length > 1 ? [sorted[0], sorted[sorted.length - 1]] : sorted;
  const corners = [
    ["top left", "minX", "minY"],
    ["top right", "maxX", "minY"],
    ["bottom right", "maxX", "maxY"],
    ["bottom left", "minX", "maxY"],
  ];
  return ends.flatMap((s) => {
    const r = slotRect(s);
    return corners.map(([name, kx, ky]) => ({
      label: `Slot ${s.slot}, ${name} corner`,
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

/** "45 s", "12 min", "2 h 05 min". */
export function formatSeconds(s) {
  if (!(s >= 0)) return "–";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  const m = Math.round((s % 3600) / 60);
  return `${Math.floor(s / 3600)} h ${String(m).padStart(2, "0")} min`;
}
