//##################################################################################
/**
 * Use:
 * import * as WellSelectorUtils from './WellSelectorUtils.js';
 * WellSelectorUtils.isCircleInsideRect()
 */
//##################################################################################
export function calculateRasterRect(
  center,
  rasterWidth,
  rasterHeight,
  rectPlusX,
  rectMinusX,
  rectPlusY,
  rectMinusY,
) {
  if (rasterWidth <= 0 || rasterHeight <= 0) {
    throw new Error("Raster width and height must be greater than 0.");
  }

  const rasters = [];

  const minX = center.x - rectMinusX;
  const maxX = center.x + rectPlusX;
  const minY = center.y - rectMinusY;
  const maxY = center.y + rectPlusY;

  // Use integer grid indices for BFS to avoid floating-point key collisions.
  // Positions are computed from indices: x = center.x + ix * rasterWidth
  const centerX = center.x;
  const centerY = center.y;

  const visited = new Set();
  const toKey = (ix, iy) => `${ix},${iy}`;

  function rectsOverlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) {
    return !(bx2 <= ax1 || bx1 >= ax2 || by2 <= ay1 || by1 >= ay2);
  }

  const queue = [{ ix: 0, iy: 0 }];
  const directions = [
    { dix: 1, diy: 0 },
    { dix: -1, diy: 0 },
    { dix: 0, diy: 1 },
    { dix: 0, diy: -1 },
  ];

  while (queue.length > 0) {
    const { ix, iy } = queue.shift();
    const key = toKey(ix, iy);
    if (visited.has(key)) continue;
    visited.add(key);

    // Compute position deterministically from indices (avoids FP drift)
    const x = centerX + ix * rasterWidth;
    const y = centerY + iy * rasterHeight;

    // Raster-Ecken berechnen
    const rasterLeft = x - rasterWidth / 2;
    const rasterRight = x + rasterWidth / 2;
    const rasterTop = y - rasterHeight / 2;
    const rasterBottom = y + rasterHeight / 2;

    if (
      rectsOverlap(
        minX,
        minY,
        maxX,
        maxY,
        rasterLeft,
        rasterTop,
        rasterRight,
        rasterBottom,
      )
    ) {
      rasters.push({ x, y, iX: ix, iY: iy });

      for (const { dix, diy } of directions) {
        const nix = ix + dix;
        const niy = iy + diy;
        const nkey = toKey(nix, niy);
        if (!visited.has(nkey)) {
          queue.push({ ix: nix, iy: niy });
        }
      }
    }
  }

  return rasters;
}

//##################################################################################
export function calculateRasterOval(
  center,
  rasterWidth,
  rasterHeight,
  radiusX,
  radiusY,
) {
  const rasters = [];

  // Horizontal und vertikal Halbachsen (für das Oval)
  const a = radiusX; // horizontale Halbachse (nach rechts)
  const b = radiusY; // vertikale Halbachse (nach oben)

  // Use integer grid indices for BFS to avoid floating-point key collisions.
  const visited = new Set();
  const toKey = (ix, iy) => `${ix},${iy}`;

  // Funktion, um zu prüfen, ob ein Punkt (x, y) innerhalb des Ovals liegt
  const isInsideOval = (x, y) => {
    const dx = x - center.x;
    const dy = y - center.y;
    return (dx * dx) / (a * a) + (dy * dy) / (b * b) <= 1;
  };

  // Queue für die Expansion, Startpunkt ist das Zentrum (index 0,0)
  const queue = [{ ix: 0, iy: 0 }];
  const directions = [
    { dix: 1, diy: 0 }, // Rechts expandieren
    { dix: -1, diy: 0 }, // Links expandieren
    { dix: 0, diy: 1 }, // Oben expandieren
    { dix: 0, diy: -1 }, // Unten expandieren
  ];

  while (queue.length > 0) {
    const { ix, iy } = queue.shift();
    const key = toKey(ix, iy);
    if (visited.has(key)) continue;
    visited.add(key);

    // Compute position deterministically from indices (avoids FP drift)
    const x = center.x + ix * rasterWidth;
    const y = center.y + iy * rasterHeight;

    // Wenn das Raster innerhalb des Ovals liegt, füge es hinzu
    if (isInsideOval(x, y)) {
      rasters.push({ x: x, y: y, iX: ix, iY: iy });

      // Expansion in alle vier Richtungen
      for (const { dix, diy } of directions) {
        const nix = ix + dix;
        const niy = iy + diy;
        const nkey = toKey(nix, niy);
        if (!visited.has(nkey)) {
          queue.push({ ix: nix, iy: niy });
        }
      }
    }
  }

  return rasters;
}

//##################################################################################
export function calculateNeighborPointsSquare(
  squareX,
  squareY,
  squareWidth,
  squareHeight,
  numNeighborsX,
  numNeighborsY,
) {
  const points = [];

  for (let i = -numNeighborsX; i <= numNeighborsX; i++) {
    for (let j = -numNeighborsY; j <= numNeighborsY; j++) {
      // Skip the original rectangle at the center
      if (i === 0 && j === 0) continue;

      // Calculate the position for the neighboring rectangle
      const neighborX = squareX + i * squareWidth;
      const neighborY = squareY + j * squareHeight;

      points.push({ x: neighborX, y: neighborY, iX: i, iY: j });
    }
  }

  return points;
}

//##################################################################################
export function calculateNeighborPointsCircle(
  squareX,
  squareY,
  squareWidth,
  squareHeight,
  numNeighbors,
) {
  const points = [];

  // Determine the maximum dimension and circle radius
  const maxDim = Math.max(squareWidth, squareHeight);
  const circleRadius = numNeighbors * maxDim;

  // Calculate neighbor limits based on aspect ratio
  const adjustedNeighborsX = Math.ceil(circleRadius / squareWidth);
  const adjustedNeighborsY = Math.ceil(circleRadius / squareHeight);

  // Helper function to check if a point lies within the circle
  function isInCircle(i, j) {
    const centerX = i * squareWidth;
    const centerY = j * squareHeight;
    const distance = Math.sqrt(centerX * centerX + centerY * centerY);
    return distance <= circleRadius;
  }

  // Loop to compute valid neighbor points
  for (let i = -adjustedNeighborsX; i <= adjustedNeighborsX; i++) {
    for (let j = -adjustedNeighborsY; j <= adjustedNeighborsY; j++) {
      // Skip the original rectangle at the center
      if (i === 0 && j === 0) continue;

      // Ensure the point lies within the circle
      if (!isInCircle(i, j)) continue;

      // Calculate the position for the neighboring point
      const neighborX = squareX + i * squareWidth;
      const neighborY = squareY + j * squareHeight;
      points.push({ x: neighborX, y: neighborY, iX: i, iY: j });
    }
  }

  return points;
}

//##################################################################################
export function generateCenterPointsInRect(
  rectStartPoint,
  rectEndPoint,
  wellWidth,
  wellHeight,
) {
  // Ensure starting and ending positions are correctly ordered
  const startX = Math.min(rectStartPoint.x, rectEndPoint.x);
  const endX = Math.max(rectStartPoint.x, rectEndPoint.x);
  const startY = Math.min(rectStartPoint.y, rectEndPoint.y);
  const endY = Math.max(rectStartPoint.y, rectEndPoint.y);

  const points = [];

  // Generate points inside the bounding box
  for (let x = startX; x <= endX - wellWidth; x += wellWidth) {
    for (let y = startY; y <= endY - wellHeight; y += wellHeight) {
      points.push({ x, y });
    }
  }

  return points;
}

//##################################################################################
export function isRectInsideRect(x1, y1, width, height, rx1, ry1, rx2, ry2) {
  // True when the well (centre x1, y1) and the selection overlap, like
  // isCircleInsideRect: a click inside a slide selects it. It used to need a
  // corner of the well inside the selection, so a click never selected one.
  const left = Math.min(rx1, rx2);
  const right = Math.max(rx1, rx2);
  const top = Math.min(ry1, ry2);
  const bottom = Math.max(ry1, ry2);
  return (
    x1 - width / 2 <= right &&
    x1 + width / 2 >= left &&
    y1 - height / 2 <= bottom &&
    y1 + height / 2 >= top
  );
}

export function isCircleInsideRect(cx, cy, r, x1, y1, x2, y2) {
  //console.log("isCircleInsideRect2", cx, cy, r, x1, y1, x2, y2);
  // Ensure x1, y1 is the top-left and x2, y2 is the bottom-right
  const rectLeft = Math.min(x1, x2);
  const rectRight = Math.max(x1, x2);
  const rectTop = Math.min(y1, y2);
  const rectBottom = Math.max(y1, y2);

  // Find the closest point on the rectangle to the circle's center
  const closestX = Math.max(rectLeft, Math.min(cx, rectRight));
  const closestY = Math.max(rectTop, Math.min(cy, rectBottom));

  // Calculate the distance between the circle's center and this closest point
  const dx = cx - closestX;
  const dy = cy - closestY;

  // If the distance from the circle's center to the closest point is less than or equal to the circle's radius, it's inside or overlapping
  const distanceSquared = dx * dx + dy * dy;

  return distanceSquared <= r * r; // If true, part of the circle is inside the rectangle
}

//##################################################################################
export function isPointInsideSquare(point, squareCenter, squareSize) {
  const squareX = squareCenter.x - squareSize / 2;
  const squareY = squareCenter.y - squareSize / 2;
  return (
    point.x >= squareX &&
    point.x <= squareX + squareSize &&
    point.y >= squareY &&
    point.y <= squareY + squareSize
  );
}

//##################################################################################
export function isPointInsideRect(
  point,
  squareCenter,
  squareWidth,
  squareHeight,
) {
  const squareX = squareCenter.x - squareWidth / 2;
  const squareY = squareCenter.y - squareHeight / 2;
  return (
    point.x >= squareX &&
    point.x <= squareX + squareWidth &&
    point.y >= squareY &&
    point.y <= squareY + squareHeight
  );
}

//##################################################################################
export function isSquareInsideRect(x, y, rasterSize, x1, y1, x2, y2) {
  // Check if the square's top-left corner is inside the global rect
  // AND the square's bottom-right corner is inside the global rect
  return x >= x1 && y >= y1 && x + rasterSize <= x2 && y + rasterSize <= y2;
}

//##################################################################################
/**
 * Ray-casting test: is `point` inside the closed polygon `polygon`?
 * @param {{x:number, y:number}} point
 * @param {Array<{x:number, y:number}>} polygon vertices in any order (>=3)
 * @returns {boolean}
 */
export function isPointInPolygon(point, polygon) {
  if (!polygon || polygon.length < 3) return false;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersect =
      yi > point.y !== yj > point.y &&
      point.x < ((xj - xi) * (point.y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

//##################################################################################
/**
 * Tile a closed polygon (stage µm) with the current field of view.
 *
 * One tile centre per grid node of the polygon's bounding box, kept when it
 * falls inside the polygon; the pitch is the FOV less the overlap. This is
 * the single source of truth for freehand regions: the canvas previews with
 * it, the plate-map re-tiles with it when the objective changes, and the
 * coordinate calculator regenerates from it at START — so a region drawn
 * on a 4x prescan and scanned at 20x lands on the 20x grid.
 *
 * @param {Array<{x:number, y:number}>} polygon vertices (>= 3)
 * @param {number} fovX field width in µm
 * @param {number} fovY field height in µm
 * @param {number} overlap fraction 0..1
 * @returns {Array<{x:number, y:number, iX:number, iY:number}>}
 */
export function generatePolygonScanPositions(polygon, fovX, fovY, overlap = 0) {
  if (!polygon || polygon.length < 3) return [];
  if (!(fovX > 0) || !(fovY > 0)) return [];
  const stepX = fovX * (1 - (overlap || 0));
  const stepY = fovY * (1 - (overlap || 0));
  if (!(stepX > 0) || !(stepY > 0)) return [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  polygon.forEach((p) => {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  });
  const positions = [];
  const nY = Math.floor((maxY - minY) / stepY + 1e-9);
  const nX = Math.floor((maxX - minX) / stepX + 1e-9);
  for (let iY = 0; iY <= nY; iY++) {
    const y = minY + iY * stepY;
    for (let iX = 0; iX <= nX; iX++) {
      const x = minX + iX * stepX;
      if (isPointInPolygon({ x, y }, polygon)) {
        positions.push({ x, y, iX, iY });
      }
    }
  }
  return positions;
}

//##################################################################################
/**
 * Tile several loops with the even-odd rule (an area with holes or pieces,
 * as the plate-map brush leaves it): a field centre is kept when it lies
 * inside an odd number of loops. One loop tiles exactly like
 * generatePolygonScanPositions.
 */
export function generateLoopsScanPositions(loops, fovX, fovY, overlap = 0) {
  const valid = (loops || []).filter((l) => Array.isArray(l) && l.length >= 3);
  if (valid.length === 0) return [];
  if (valid.length === 1) return generatePolygonScanPositions(valid[0], fovX, fovY, overlap);
  return generateAreasScanPositions([valid], fovX, fovY, overlap);
}

const insideEvenOdd = (pt, loops) =>
  loops.reduce((n, loop) => n + (isPointInPolygon(pt, loop) ? 1 : 0), 0) % 2 === 1;

/**
 * Tile several areas on one grid (each area a list of loops, even-odd): a
 * field centre is kept when it lies in any of them. Areas that overlap share
 * their fields this way instead of taking the same place twice. The grid
 * starts at the lower corner of all areas together, so one area tiles exactly
 * like generateLoopsScanPositions.
 */
export function generateAreasScanPositions(areas, fovX, fovY, overlap = 0) {
  const sets = (areas || [])
    .map((loops) => (loops || []).filter((l) => Array.isArray(l) && l.length >= 3))
    .filter((loops) => loops.length > 0);
  if (sets.length === 0 || !(fovX > 0) || !(fovY > 0)) return [];
  const stepX = fovX * (1 - (overlap || 0));
  const stepY = fovY * (1 - (overlap || 0));
  if (!(stepX > 0) || !(stepY > 0)) return [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  sets.forEach((loops) => loops.forEach((loop) => loop.forEach((p) => {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  })));
  const positions = [];
  const nY = Math.floor((maxY - minY) / stepY + 1e-9);
  const nX = Math.floor((maxX - minX) / stepX + 1e-9);
  for (let iY = 0; iY <= nY; iY++) {
    const y = minY + iY * stepY;
    for (let iX = 0; iX <= nX; iX++) {
      const x = minX + iX * stepX;
      if (sets.some((loops) => insideEvenOdd({ x, y }, loops))) positions.push({ x, y, iX, iY });
    }
  }
  return positions;
}

/** Scan positions of a region point: its brushed loops, else its outline. */
export function regionScanPositions(point, fovX, fovY, overlap = 0) {
  if (Array.isArray(point?.polygons) && point.polygons.length > 0) {
    return generateLoopsScanPositions(point.polygons, fovX, fovY, overlap);
  }
  return generatePolygonScanPositions(point?.polygon, fovX, fovY, overlap);
}

//##################################################################################
export function isSquareInsideRect2(x, y, rasterSize, x1, y1, x2, y2) {
  // Normalize the rectangle to ensure x1, y1 is the top-left and x2, y2 is the bottom-right
  const rectX1 = Math.min(x1, x2);
  const rectY1 = Math.min(y1, y2);
  const rectX2 = Math.max(x1, x2);
  const rectY2 = Math.max(y1, y2);

  // Check if the square is overlapping or inside the rectangle
  return !(
    x + rasterSize <= rectX1 || // Square is completely to the left of the rect
    y + rasterSize <= rectY1 || // Square is completely above the rect
    x >= rectX2 || // Square is completely to the right of the rect
    y >= rectY2
  ); // Square is completely below the rect
}

//##################################################################################
export const calcCenterPoint = (pointA, pointB) => {
  const centerX = (pointA.x + pointB.x) / 2;
  const centerY = (pointA.y + pointB.y) / 2;
  return { x: centerX, y: centerY };
};

//##################################################################################
export function isLineIntersectingSquare(
  x1,
  y1,
  x2,
  y2,
  squareX,
  squareY,
  size,
) {
  // Define the square's corners
  const topLeft = { x: squareX, y: squareY };
  const topRight = { x: squareX + size, y: squareY };
  const bottomLeft = { x: squareX, y: squareY + size };
  const bottomRight = { x: squareX + size, y: squareY + size };

  // Helper function to check if a point is inside the square
  function isPointInsideSquare(px, py) {
    return (
      px >= squareX &&
      px <= squareX + size &&
      py >= squareY &&
      py <= squareY + size
    );
  }

  // Helper function to check if two line segments intersect
  function doLinesIntersect(p1, q1, p2, q2) {
    function orientation(p, q, r) {
      const val = (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y);
      if (val === 0) return 0; // Collinear
      return val > 0 ? 1 : 2; // Clockwise or Counterclockwise
    }

    function onSegment(p, q, r) {
      return (
        q.x <= Math.max(p.x, r.x) &&
        q.x >= Math.min(p.x, r.x) &&
        q.y <= Math.max(p.y, r.y) &&
        q.y >= Math.min(p.y, r.y)
      );
    }

    const o1 = orientation(p1, q1, p2);
    const o2 = orientation(p1, q1, q2);
    const o3 = orientation(p2, q2, p1);
    const o4 = orientation(p2, q2, q1);

    // General case
    if (o1 !== o2 && o3 !== o4) return true;

    // Special cases
    if (o1 === 0 && onSegment(p1, p2, q1)) return true;
    if (o2 === 0 && onSegment(p1, q2, q1)) return true;
    if (o3 === 0 && onSegment(p2, p1, q2)) return true;
    if (o4 === 0 && onSegment(p2, q1, q2)) return true;

    return false;
  }

  // Check if either endpoint of the line is inside the square
  if (isPointInsideSquare(x1, y1) || isPointInsideSquare(x2, y2)) {
    return true;
  }

  // Check if the line intersects any of the square's edges
  if (
    doLinesIntersect({ x: x1, y: y1 }, { x: x2, y: y2 }, topLeft, topRight) ||
    doLinesIntersect(
      { x: x1, y: y1 },
      { x: x2, y: y2 },
      topRight,
      bottomRight,
    ) ||
    doLinesIntersect(
      { x: x1, y: y1 },
      { x: x2, y: y2 },
      bottomRight,
      bottomLeft,
    ) ||
    doLinesIntersect({ x: x1, y: y1 }, { x: x2, y: y2 }, bottomLeft, topLeft)
  ) {
    return true;
  }

  return false; // No intersection
}

//##################################################################################
export const wellLayoutDefault = {
  name: "Blank",
  unit: "um",
  width: 120000, // Standard width for 32-well plate
  height: 80000, // Standard height for 32-well plate
  wells: [],
};

export const wellLayoutDevelopment = {
  name: "Heidstar 4x Histosample",
  unit: "um",
  width: 127000,
  height: 84000,
  width_: 170000,
  height_: 130000,
  wells: [
    {
      x: 18400,
      y: 12600 + 37000 - 9000,
      shape: "rectangle",
      width: 27000,
      height: 74000,
      name: "Slide1",
    },
    {
      x: 18400 + 30000,
      y: 12600 + 37000 - 9000,
      shape: "rectangle",
      width: 27000,
      height: 74000,
      name: "Slide2",
    },
    {
      x: 18400 + 2 * 30000,
      y: 12600 + 37000 - 9000,
      shape: "rectangle",
      width: 27000,
      height: 74000,
      name: "Slide3",
    },
    {
      x: 18400 + 3 * 30000,
      y: 12600 + 37000 - 9000,
      shape: "rectangle",
      width: 27000,
      height: 74000,
      name: "Slide4",
    },
    {
      x: 18400,
      y: 12600 + 37000 - 9000,
      shape: "circle",
      radius: 1000,
      name: "calibration",
    },
  ],
};

export const ropodLayout = {
  name: "Ropod Layout",
  unit: "um",
  width: 170000,
  height: 130000,
  wells: [
    {
      x: 85000,
      y: 46000,
      shape: "rectangle",
      width: 66600,
      height: 24100,
      name: "Slide1",
    },
    {
      x: 85000,
      y: 84000,
      shape: "rectangle",
      width: 66600,
      height: 24100,
      name: "Slide2",
    },
    {
      x: 85000,
      y: 65000,
      shape: "circle",
      radius: 1000,
      name: "calibration",
    },
  ],
};

// src/utils/generateWellLayout384.js

export function generateWellLayout384({
  cols = 24,
  rows = 16,
  pitch = 4500, //
  radius = 2000, // 3 mm radius
  startX = 12000,
  startY = 9000,
  width = 127000,
  height = 84000,
  offsetX = 0, // Global offset in X direction (micrometers)
  offsetY = 0, // Global offset in Y direction (micrometers)
} = {}) {
  const wells = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = startX + c * pitch + offsetX;
      const y = startY + r * pitch + offsetY;
      wells.push({
        x: Number(x.toFixed(3)),
        y: Number(y.toFixed(3)),
        shape: "circle",
        radius,
      });
    }
  }

  return {
    name: "Wellplate 384",
    unit: "um",
    width,
    height,
    wells,
  };
}

// Optional: export a ready-to-use layout
export const wellLayout384 = generateWellLayout384();

//##################################################################################
// DEP Chip (Dielectrophoresis Chip) Layout
// 8 columns x 6 rows, 1.5mm diameter (750µm radius), 2.25mm pitch
export function generateWellLayoutDEPChip({
  cols = 8,
  rows = 6,
  pitch = 2250, // 2.25 mm spacing between centers
  radius = 750, // 1.5 mm diameter = 0.75 mm radius
  startX = 127000 / 2 - 4 * 2250, // Start position X (can be adjusted)
  startY = 84000 / 2 - 3 * 2250, // Start position Y (can be adjusted)
  width = 127000, // Total width of chip area
  height = 84000, // Total height of chip area
  offsetX = 0, // Global offset in X direction (micrometers)
  offsetY = 0, // Global offset in Y direction (micrometers)
  /*
    startX = 12000,
  startY = 9000,
  width = 127000,
  height = 84000,*/
} = {}) {
  const wells = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = startX + c * pitch + offsetX;
      const y = startY + r * pitch + offsetY;
      wells.push({
        x: Number(x.toFixed(3)),
        y: Number(y.toFixed(3)),
        shape: "circle",
        radius,
      });
    }
  }

  return {
    name: "DEP Chip",
    unit: "um",
    width,
    height,
    wells,
  };
}

// Optional: export a ready-to-use DEP chip layout
export const wellLayoutDEPChip = generateWellLayoutDEPChip();

//##################################################################################
/**
 * Apply global offset to all wells in a layout
 * @param {Object} layout - Well layout object
 * @param {number} offsetX - X offset in micrometers
 * @param {number} offsetY - Y offset in micrometers
 * @returns {Object} New layout with offset applied
 */
export function applyLayoutOffset(layout, offsetX = 0, offsetY = 0) {
  if (!layout || !layout.wells) {
    return layout;
  }

  return {
    ...layout,
    wells: layout.wells.map((well) => ({
      ...well,
      x: well.x + offsetX,
      y: well.y + offsetY,
    })),
  };
}

//##################################################################################
// New functions for well pattern generation
//##################################################################################

/**
 * Generate center-only positions for selected wells
 * @param {Array} selectedWells - Array of well objects with x, y, shape properties
 * @param {Object} wellLayout - Layout object containing well spacing information
 * @returns {Array} Array of position objects with x, y coordinates
 */
export function generateWellCenterPositions(selectedWells, wellLayout) {
  const positions = [];

  selectedWells.forEach((well, index) => {
    positions.push({
      x: well.x,
      y: well.y,
      name: `Well_${index + 1}_Center`,
      wellId: well.id || index,
      iX: 0,
      iY: 0,
    });
  });

  return positions;
}

/**
 * Generate circular pattern positions within wells
 * @param {Array} selectedWells - Array of well objects
 * @param {number} patternRadius - Radius of the circular pattern in micrometers
 * @param {number} overlap - Overlap factor (0.0 = no overlap, 0.9 = 90% overlap)
 * @param {number} stepSize - Base step size between positions in micrometers
 * @returns {Array} Array of position objects
 */
export function generateWellCirclePattern(
  selectedWells,
  patternRadius,
  overlap,
  stepSize = 10,
) {
  const positions = [];

  // Calculate actual step size based on overlap
  const actualStepSize = stepSize * (1 - overlap);

  selectedWells.forEach((well, wellIndex) => {
    const wellCenterX = well.x;
    const wellCenterY = well.y;

    // Generate circular pattern using the existing calculateRasterOval function
    const circlePositions = calculateRasterOval(
      { x: wellCenterX, y: wellCenterY },
      actualStepSize,
      actualStepSize,
      patternRadius,
      patternRadius,
    );

    // Add each position with well-specific naming
    circlePositions.forEach((pos, posIndex) => {
      positions.push({
        x: pos.x,
        y: pos.y,
        name: `Well_${wellIndex + 1}_Pos_${posIndex + 1}`,
        wellId: well.id || wellIndex,
        iX: pos.iX,
        iY: pos.iY,
        localIndex: posIndex,
      });
    });
  });

  return positions;
}

/**
 * Generate rectangular pattern positions within wells
 * @param {Array} selectedWells - Array of well objects
 * @param {number} patternWidth - Width of the rectangular pattern in micrometers
 * @param {number} patternHeight - Height of the rectangular pattern in micrometers
 * @param {number} overlap - Overlap factor (0.0 = no overlap, 0.9 = 90% overlap)
 * @param {number} stepSize - Base step size between positions in micrometers
 * @returns {Array} Array of position objects
 */
export function generateWellRectanglePattern(
  selectedWells,
  patternWidth,
  patternHeight,
  overlap,
  stepSize = 10,
) {
  const positions = [];

  // Calculate actual step size based on overlap
  const actualStepSize = stepSize * (1 - overlap);

  selectedWells.forEach((well, wellIndex) => {
    const wellCenterX = well.x;
    const wellCenterY = well.y;

    // Generate rectangular pattern using the existing calculateRasterRect function
    const rectPositions = calculateRasterRect(
      { x: wellCenterX, y: wellCenterY },
      actualStepSize,
      actualStepSize,
      patternWidth / 2, // rectPlusX
      patternWidth / 2, // rectMinusX
      patternHeight / 2, // rectPlusY
      patternHeight / 2, // rectMinusY
    );

    // Add each position with well-specific naming
    rectPositions.forEach((pos, posIndex) => {
      positions.push({
        x: pos.x,
        y: pos.y,
        name: `Well_${wellIndex + 1}_Pos_${posIndex + 1}`,
        wellId: well.id || wellIndex,
        iX: pos.iX,
        iY: pos.iY,
        localIndex: posIndex,
      });
    });
  });

  return positions;
}

/**
 * Generate positions based on point list with well patterns
 * @param {Array} pointList - Point list from Redux state with shape configurations
 * @param {Object} wellLayout - Current well layout
 * @returns {Array} Array of final positions for experiment
 */
export function generatePositionsFromPointList(pointList, wellLayout) {
  const allPositions = [];

  pointList.forEach((point, pointIndex) => {
    if (!point.shape || point.shape === "off") {
      // No pattern, just add the original point
      allPositions.push({
        x: point.x,
        y: point.y,
        name: point.name || `Point_${pointIndex + 1}`,
        iX: 0,
        iY: 0,
      });
      return;
    }

    if (point.wellMode === "center_only") {
      // Find wells that intersect with this point and return their centers
      const intersectingWells = findWellsAtPosition(point, wellLayout);
      const centerPositions = generateWellCenterPositions(
        intersectingWells,
        wellLayout,
      );
      allPositions.push(...centerPositions);
    } else if (point.wellMode === "pattern") {
      // Generate pattern within wells
      const intersectingWells = findWellsAtPosition(point, wellLayout);

      if (point.patternType === "circle") {
        const patternPositions = generateWellCirclePattern(
          intersectingWells,
          point.patternRadius || 50,
          point.patternOverlap || 0.1,
        );
        allPositions.push(...patternPositions);
      } else if (point.patternType === "rectangle") {
        const patternPositions = generateWellRectanglePattern(
          intersectingWells,
          point.patternWidth || 100,
          point.patternHeight || 100,
          point.patternOverlap || 0.1,
        );
        allPositions.push(...patternPositions);
      }
    } else {
      // Traditional rectangle or circle patterns (existing functionality)
      if (point.shape === "rectangle") {
        const rectPositions = calculateRasterRect(
          { x: point.x, y: point.y },
          10, // rasterWidth - this should come from experiment settings
          10, // rasterHeight - this should come from experiment settings
          point.rectPlusX || 0,
          point.rectMinusX || 0,
          point.rectPlusY || 0,
          point.rectMinusY || 0,
        );
        allPositions.push(
          ...rectPositions.map((pos, i) => ({
            ...pos,
            name: `${point.name || `Point_${pointIndex + 1}`}_${i + 1}`,
          })),
        );
      } else if (point.shape === "circle") {
        const circlePositions = calculateRasterOval(
          { x: point.x, y: point.y },
          10, // rasterWidth - this should come from experiment settings
          10, // rasterHeight - this should come from experiment settings
          point.circleRadiusX || 0,
          point.circleRadiusY || 0,
        );
        allPositions.push(
          ...circlePositions.map((pos, i) => ({
            ...pos,
            name: `${point.name || `Point_${pointIndex + 1}`}_${i + 1}`,
          })),
        );
      }
    }
  });

  return allPositions;
}

/**
 * Find wells that intersect with a given point/position
 * @param {Object} point - Point with x, y coordinates
 * @param {Object} wellLayout - Well layout with wells array
 * @returns {Array} Array of wells that intersect with the point
 */
export function findWellsAtPosition(point, wellLayout) {
  if (!wellLayout || !wellLayout.wells) {
    return [];
  }

  const intersectingWells = [];

  wellLayout.wells.forEach((well, index) => {
    let isIntersecting = false;

    if (well.shape === "circle") {
      // Check if point is within circle
      const dx = point.x - well.x;
      const dy = point.y - well.y;
      const distance = Math.sqrt(dx * dx + dy * dy);
      isIntersecting = distance <= (well.radius || 0);
    } else if (well.shape === "rectangle") {
      // Check if point is within rectangle
      const halfWidth = (well.width || 0) / 2;
      const halfHeight = (well.height || 0) / 2;
      isIntersecting = isPointInsideRect(
        point,
        { x: well.x, y: well.y },
        well.width || 0,
        well.height || 0,
      );
    }

    if (isIntersecting) {
      intersectingWells.push({
        ...well,
        id: well.id || index,
      });
    }
  });

  return intersectingWells;
}
