// Plates on the plate map.
//
// A labware layout comes from the backend (ExperimentController.getPlateLayout)
// with its wells in stage µm, where the plate's measured placement puts them,
// so the map, the scan and SiLA agree on where B3 is. A well becomes a point:
// its centre, a grid of fields around the centre, or the whole well tiled.
// The map can be turned round (180°) for stages whose origin is at the front
// right as seen by the user (FRAME): plates then look the way they lie.

// The map is at least an SBS plate's footprint, so a small labware (a slide,
// a chip) still shows the stage around it.
export const SBS_WIDTH_UM = 127760;
export const SBS_HEIGHT_UM = 85480;

// Layout picker values of labware layouts (built-in layouts use their name).
export const LABWARE_PREFIX = "labware:";

export const isLabwareLayout = (layout) => Boolean(layout && layout.labwareLoadName);

export const layoutPickerValue = (layout) =>
  isLabwareLayout(layout) ? `${LABWARE_PREFIX}${layout.labwareLoadName}` : layout?.name ?? "";

/** The backend's plate layout as the plate map's wellLayout. */
export function plateLayoutToWellLayout(data) {
  return {
    name: data.name,
    unit: "um",
    width: Math.max(Number(data.width) || 0, SBS_WIDTH_UM),
    height: Math.max(Number(data.height) || 0, SBS_HEIGHT_UM),
    labwareLoadName: data.labwareLoadName,
    firstWell: data.firstWell,
    placement: data.placement,
    wells: (data.wells || []).map((w) => {
      const rect = w.shape === "rectangle";
      return {
        id: w.id,
        name: w.id,
        x: w.x,
        y: w.y,
        row: w.row,
        col: w.col,
        shape: rect ? "rectangle" : "circle",
        ...(rect ? { width: w.width, height: w.height } : { radius: w.radius }),
      };
    }),
  };
}

/** The plate's last well (P24 on a 384-well plate): diagonally across from A1,
 * the longest baseline for measuring the plate's rotation. */
export function farWell(layout) {
  const wells = layout?.wells || [];
  if (wells.length === 0) return "";
  const last = wells.reduce((a, b) => ((b.row ?? 0) * 1e4 + (b.col ?? 0) >
    (a.row ?? 0) * 1e4 + (a.col ?? 0) ? b : a));
  return last.id || last.name || "";
}

// What a well becomes when it is clicked (Well tool) or typed.
export const WELL_SCAN_MODES = Object.freeze({
  CENTRE: "centre", // one field at the centre
  GRID: "grid", // n x n fields around the centre
  WHOLE: "whole", // the whole well (or a centred share of its area), tiled
});

/** Size factor of a centred scan that covers ``coverage`` % of a well's area
 * (Squid's well coverage): the radius, or each half side, times sqrt(c/100). */
export const coverageScale = (coverage = 100) =>
  Math.sqrt(Math.max(1, Math.min(100, Number(coverage) || 100)) / 100);

/** The point a well becomes (stage µm). */
export function wellPoint(
  well,
  {
    mode = WELL_SCAN_MODES.WHOLE,
    grid = 2,
    z = 0,
    condition = "",
    loadName,
    cupShape = "circle",
    coverage = 100,
  } = {},
) {
  const base = {
    x: well.x,
    y: well.y,
    z,
    name: well.name || well.id || "",
    wellId: well.id || well.name,
    areaType: "well",
    ...(loadName ? { labwareLoadName: loadName } : {}),
    ...(condition ? { conditionLabel: condition } : {}),
  };
  if (mode === WELL_SCAN_MODES.CENTRE) return { ...base, shape: "" };
  if (mode === WELL_SCAN_MODES.GRID) {
    const n = Math.max(1, Math.min(50, Math.round(Number(grid) || 1)));
    return n === 1 ? { ...base, shape: "" } : { ...base, shape: "", fieldGrid: { nx: n, ny: n } };
  }
  const shape = well.shape === "rectangle" ? "rectangle" : cupShape === "circle" ? "circle" : "rectangle";
  const k = coverageScale(coverage);
  const halfX = Math.round(((well.width || well.radius * 2) / 2) * k);
  const halfY = Math.round(((well.height || well.radius * 2) / 2) * k);
  const radius = Math.round((well.radius || Math.min(well.width, well.height) / 2) * k);
  const rect = shape === "rectangle";
  return {
    ...base,
    shape,
    rectPlusX: rect ? halfX : 0,
    rectMinusX: rect ? halfX : 0,
    rectPlusY: rect ? halfY : 0,
    rectMinusY: rect ? halfY : 0,
    circleRadiusX: rect ? 0 : radius,
    circleRadiusY: rect ? 0 : radius,
  };
}

/** Fields of a point's grid (``point.fieldGrid``), centred on the point and
 * ``stepX`` / ``stepY`` apart: [{ x, y, iX, iY }], row by row. Empty when the
 * point has no grid. */
export function fieldGridPositions(point, stepX, stepY) {
  const g = point?.fieldGrid;
  if (!g) return [];
  const nx = Math.max(1, Math.round(g.nx || 1));
  const ny = Math.max(1, Math.round(g.ny || nx));
  const out = [];
  for (let iY = 0; iY < ny; iY++) {
    for (let iX = 0; iX < nx; iX++) {
      out.push({
        x: point.x + (iX - (nx - 1) / 2) * stepX,
        y: point.y + (iY - (ny - 1) / 2) * stepY,
        iX,
        iY,
      });
    }
  }
  return out;
}

/** A point on the canvas drawing turned by ``degrees`` (0 or 180) about the
 * drawing's centre; turning twice gives the point back. */
export function turnCanvasPoint(p, width, height, degrees) {
  return degrees === 180 ? { x: width - p.x, y: height - p.y } : p;
}
