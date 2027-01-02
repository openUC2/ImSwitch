/**
 * plannedFocusGrid.js
 *
 * Client-side mirror of the backend's automatic focus-map grid
 * (FocusMap.generate_grid in imswitch/imcontrol/model/aufgaben/focus_map.py), so the
 * planned autofocus positions can be previewed — and pruned — BEFORE the
 * automatic measurement runs. The kept points are sent to the backend as
 * `grid_points` in the FocusMapConfig; the backend then measures exactly
 * these positions instead of regenerating its own grid.
 */

import { calculateScanCoordinates, scannedPoints } from "../CoordinateCalculator";

/** Stable identity of a planned point, used to remember user deletions. */
export const plannedPointKey = (pt) =>
  `${pt.groupId}|${pt.x.toFixed(1)}|${pt.y.toFixed(1)}`;

/**
 * Mirror of backend FocusMap.generate_grid: uniform rows×cols grid within
 * bounds, optional 5% inward margin, row-major (Y outer), deduplicated for
 * degenerate (single-FOV) bounds.
 *
 * @returns Array of [x, y] pairs in µm.
 */
export function generateGridForBounds(
  bounds,
  rows,
  cols,
  addMargin,
  marginFraction = 0.05,
) {
  let minX = bounds?.minX;
  let maxX = bounds?.maxX;
  let minY = bounds?.minY;
  let maxY = bounds?.maxY;
  if (
    [minX, maxX, minY, maxY].some(
      (v) => typeof v !== "number" || !isFinite(v),
    )
  ) {
    return [];
  }

  if (addMargin) {
    const dx = (maxX - minX) * marginFraction;
    const dy = (maxY - minY) * marginFraction;
    minX += dx;
    maxX -= dx;
    minY += dy;
    maxY -= dy;
  }

  const r = Math.max(1, Math.floor(rows) || 1);
  const c = Math.max(1, Math.floor(cols) || 1);

  const xs =
    c > 1
      ? Array.from({ length: c }, (_, i) => minX + (i * (maxX - minX)) / (c - 1))
      : [(minX + maxX) / 2];
  const ys =
    r > 1
      ? Array.from({ length: r }, (_, i) => minY + (i * (maxY - minY)) / (r - 1))
      : [(minY + maxY) / 2];

  const seen = new Set();
  const grid = [];
  for (const y of ys) {
    for (const x of xs) {
      const key = `${x.toFixed(3)}|${y.toFixed(3)}`;
      if (!seen.has(key)) {
        seen.add(key);
        grid.push([x, y]);
      }
    }
  }
  return grid;
}

/**
 * Mirror of backend keep_grid_on_fields: move grid points that lie off the
 * scanned fields onto them.
 *
 * A hand-drawn area does not fill its bounding box: a grid over the box puts
 * points on bare glass, where there is nothing to focus on. As soon as one point
 * misses the fields, every point that is not on an inner field (one with scanned
 * fields on all four sides) goes to the nearest inner field; without inner
 * fields (a strip one field wide) to the nearest field. A filled rectangle keeps
 * its grid.
 *
 * @param grid - [x, y] pairs
 * @param positions - the area's scanned fields {x, y, iX, iY}
 */
export function keepGridOnFields(grid, positions) {
  if (!grid.length || !positions?.length) return grid;
  const range = (key) => {
    let lo = Infinity;
    let hi = -Infinity;
    positions.forEach((p) => {
      const v = p[key] ?? 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    });
    return hi - lo;
  };
  // 0.6 of a step: on a field or in the overlap between two, no farther
  const reachOf = (axis, index) => (range(index) > 0 ? (0.6 * range(axis)) / range(index) : 1) + 1e-6;
  const reachX = reachOf("x", "iX");
  const reachY = reachOf("y", "iY");
  const onFields = ([x, y], fields) =>
    fields.some((p) => Math.abs(p.x - x) <= reachX && Math.abs(p.y - y) <= reachY);
  if (grid.every((g) => onFields(g, positions))) return grid;

  const key = (ix, iy) => `${ix}|${iy}`;
  const taken = new Set(positions.map((p) => key(p.iX ?? 0, p.iY ?? 0)));
  const inner = positions.filter((p) => {
    const ix = p.iX ?? 0;
    const iy = p.iY ?? 0;
    return (
      taken.has(key(ix + 1, iy)) && taken.has(key(ix - 1, iy)) &&
      taken.has(key(ix, iy + 1)) && taken.has(key(ix, iy - 1))
    );
  });
  const fields = inner.length ? inner : positions;
  const seen = new Set();
  return grid
    .map(([x, y]) => {
      if (onFields([x, y], fields)) return [x, y];
      let best = fields[0];
      let bestD = Infinity;
      fields.forEach((p) => {
        const d = (p.x - x) ** 2 + (p.y - y) ** 2;
        if (d < bestD) {
          bestD = d;
          best = p;
        }
      });
      return [best.x, best.y];
    })
    .filter(([x, y]) => {
      const k = `${x.toFixed(3)}|${y.toFixed(3)}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
}

/**
 * Autofocus points that areas bring along, by area id (a point's groupId, else
 * its areaId) — e.g. the points "Detect tissue" spreads over a section, where
 * a grid over the bounding box would land on glass.
 */
export function ownFocusPoints(pointList) {
  const own = {};
  (pointList || []).forEach((p) => {
    const id = p.groupId || p.areaId;
    if (id && Array.isArray(p.focusPoints) && p.focusPoints.length > 0) {
      own[id] = p.focusPoints;
    }
  });
  return own;
}

/**
 * The planned focus points of these scan areas: an area's own points when it
 * has them, else a rows×cols grid over its bounds, kept on its scanned fields.
 *
 * @returns Array of { x, y, groupId, groupName }.
 */
export function plannedPointsForAreas(scanAreas, pointList, focusMapConfig) {
  const own = ownFocusPoints(pointList);
  const points = [];
  (scanAreas || []).forEach((area) => {
    const xy = own[area.areaId]
      ? own[area.areaId].map((p) => [p.x, p.y])
      : keepGridOnFields(
          generateGridForBounds(
            area.bounds,
            focusMapConfig.rows,
            focusMapConfig.cols,
            focusMapConfig.add_margin,
          ),
          area.positions,
        );
    xy.forEach(([x, y]) => {
      points.push({ x, y, groupId: area.areaId, groupName: area.areaName || area.areaId });
    });
  });
  return points;
}

/**
 * Compute the planned automatic focus-grid points for the current experiment
 * selection: one rows×cols grid per scan area (same per-area semantics as the
 * backend's computeFocusMap endpoint), or the area's own points.
 *
 * @returns Array of { x, y, groupId, groupName }.
 */
export function computePlannedFocusPoints(
  experimentState,
  objectiveState,
  wellSelectorState,
  focusMapConfig,
) {
  if (!focusMapConfig?.enabled || focusMapConfig?.use_manual_map) return [];

  let scanAreas = [];
  try {
    const scanConfig = calculateScanCoordinates(
      experimentState,
      objectiveState,
      wellSelectorState,
    );
    scanAreas = scanConfig?.scanAreas || [];
  } catch (err) {
    console.warn("Could not compute planned focus grid:", err);
    return [];
  }

  return plannedPointsForAreas(scanAreas, scannedPoints(experimentState.pointList), focusMapConfig);
}

/** Drop the points whose key is in removedKeys (user-deleted planned points). */
export function filterRemovedPlannedPoints(points, removedKeys) {
  if (!removedKeys || removedKeys.length === 0) return points;
  const removed = new Set(removedKeys);
  return points.filter((pt) => !removed.has(plannedPointKey(pt)));
}
