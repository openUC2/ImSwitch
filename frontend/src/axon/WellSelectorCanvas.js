import React, { useRef, useEffect, useState, useMemo, useCallback } from "react";
import { forwardRef, useImperativeHandle } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";

import * as wellSelectorSlice from "../state/slices/WellSelectorSlice.js";
import * as experimentSlice from "../state/slices/ExperimentSlice.js";
import * as positionSlice from "../state/slices/PositionSlice.js";
import * as objectiveSlice from "../state/slices/ObjectiveSlice.js";
import * as focusMapSlice from "../state/slices/FocusMapSlice.js";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";
import * as stageMapSlice from "../state/slices/StageMapSlice.js";
import * as experimentStateSlice from "../state/slices/ExperimentStateSlice.js";

import * as wsUtils from "./WellSelectorUtils.js";
import * as areaBrush from "./areaBrush.js";
import useReadPosition from "../hooks/useReadPosition.js";
import { isScanned, scannedPoints } from "./CoordinateCalculator.js";
import { fieldGridPositions, plateLayoutToWellLayout, turnCanvasPoint, wellPoint } from "./plateLayout.js";
import apiExperimentControllerSetPlatePlacement from "../backendapi/apiExperimentControllerSetPlatePlacement.js";
import apiExperimentControllerGetPlateLayout from "../backendapi/apiExperimentControllerGetPlateLayout.js";
import apiPositionerControllerGetPositions from "../backendapi/apiPositionerControllerGetPositions.js";
import {
  computePlannedFocusPoints,
  filterRemovedPlannedPoints,
} from "./experiment-designer/plannedFocusGrid.js";
import apiPositionerControllerMovePositionerXYZ from "../backendapi/apiPositionerControllerMovePositionerXYZ.js";
import { apiStageMapGetScanPicture, apiStageMapGetScanPictureInfo } from "../backendapi/apiStageMapController.js";
import apiPositionerControllerSetStageOffsetAxis from "../backendapi/apiPositionerControllerSetStageOffsetAxis.js";
import apiPositionerControllerGetDevicePositionAxis from "../backendapi/apiPositionerControllerGetDevicePositionAxis.js";

import fetchObjectiveControllerGetStatus from "../middleware/fetchObjectiveControllerGetStatus.js";

import {
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  Button,
  IconButton,
  Paper,
} from "@mui/material";
import ZoomInIcon from "@mui/icons-material/ZoomIn";
import ZoomOutIcon from "@mui/icons-material/ZoomOut";
import FitScreenIcon from "@mui/icons-material/FitScreen";
import { useT } from "../i18n";

//##################################################################################

export const Mode = Object.freeze({
  SINGLE_SELECT: "single",
  CUP_SELECT: "cup",
  AREA_SELECT: "area",
  MOVE_CAMERA: "camera",
  FREEHAND_DRAW: "freehand",
  BRUSH: "brush",
});

export const Shape = Object.freeze({
  EMPTY: "",
  RECTANGLE: "rectangle",
  CIRCLE: "circle",
});

//##################################################################################
// The polygon being drawn is canvas-local until CONVERT puts it in redux, and
// the canvas unmounts whenever the user leaves the page. Keep the draft here
// so leaving and coming back does not throw away a half-traced outline.
const freehandDraft = { points: [], closed: false };

// Map zoom limits (wheel, pinch and the zoom buttons share them).
const ZOOM_MIN = 0.5;
const ZOOM_MAX = 10;
const clampZoom = (s) => Math.min(Math.max(s, ZOOM_MIN), ZOOM_MAX);

// One colour per meaning on the plate map; the legend under the map and the
// Layers menu show the same ones. Red is only ever the microscope.
export const MAP_COLORS = {
  microscope: "#d32f2f", // where the objective is now
  scanArea: "#1e88e5", // outline of what will be scanned
  tile: "rgba(110, 110, 110, 0.45)", // planned tiles: grey, so only "scanned" is blue-filled
  scanned: "rgba(30, 136, 229, 0.45)", // tiles already taken in the run
  tissue: "#2e7d32", // tissue found on the prescan
  tissueFill: "rgba(46, 125, 50, 0.16)",
  glass: "#00838f", // clear-glass spot of the shading reference
  trail: "rgba(211, 47, 47, 0.35)",
};

// Touch gesture thresholds.
const LONG_PRESS_MS = 550; // hold this long without moving -> context menu
const TAP_SLOP_PX = 10; // finger travel still counted as a tap

const WellSelectorCanvas = forwardRef((props, ref) => {
  const t = useT();
  const canvasRef = useRef(null);
  const parentRef = useRef(null);
  const isRendering = useRef(false);

  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });

  const [showMenu, setShowMenu] = useState(false);
  const [menuPosition, setMenuPosition] = useState({ x: 0, y: 0 });
  const [menuPositionLocal, setMenuPositionLocal] = useState({ x: 0, y: 0 });

  const [isCanvasDragging, setIsCanvasDragging] = useState(false);
  const dragCanvasStart = useRef({ x: 0, y: 0 });

  const [mouseDownFlag, setMouseDownFlag] = useState(false);
  const [mouseDownPosition, setMouseDownPosition] = useState({ x: 0, y: 0 });
  const [mouseMovePosition, setMouseMovePosition] = useState({ x: 0, y: 0 });

  // The last 1000 stage positions (Layers: Stage trail)
  const trailRef = useRef([]);

  // "We are here" calibration dialog state. Holds the layout coordinate the
  // user right-clicked. Confirming overwrites the persisted stage offset so
  // the current physical position reports as that layout coordinate.
  const [calibConfirm, setCalibConfirm] = useState(null);
  const [calibBusy, setCalibBusy] = useState(false);
  const [calibError, setCalibError] = useState("");

  const [isCtrlKeyPressed, setIsCtrlKeyPressed] = useState(false);
  const [isShiftKeyPressed, setIsShiftKeyPressed] = useState(false);

  //mode: single
  const [dragPointIndex, setDragPointIndex] = useState(-1);

  //mode: freehand draw – polygon vertices in physical (µm) coordinates
  const [freehandPoints, setFreehandPoints] = useState(() => freehandDraft.points);
  const [isFreehandDrawing, setIsFreehandDrawing] = useState(false);
  const [freehandClosed, setFreehandClosed] = useState(() => freehandDraft.closed);
  useEffect(() => {
    freehandDraft.points = freehandPoints;
    freehandDraft.closed = freehandClosed;
  }, [freehandPoints, freehandClosed]);
  // Did the pointer actually move between press and release? Distinguishes a
  // click (append a vertex) from a drag (trace and close).
  const freehandDragRef = useRef(false);
  // Throttle: minimum stage distance between recorded freehand points (µm).
  const FREEHAND_MIN_STEP_UM = 500;

  // Brush (Mode.BRUSH): the stroke being painted. It lives here, not in redux,
  // until the button is released; the tick redraws the map while painting.
  const brushRef = useRef(null);
  const [, setBrushTick] = useState(0);

  // Touch gesture state (see handleTouchStart): mode is null | "single" |
  // "pinch" | "menu" | "ignore".
  const touchRef = useRef({ mode: null, longPressTimer: null });
  useEffect(() => () => clearTimeout(touchRef.current.longPressTimer), []);

  //##################################################################################

  // redux dispatcher
  const dispatch = useDispatch();

  // Access global Redux state
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const experimentState = useSelector(experimentSlice.getExperimentState);
  // The map turned round (180°) for a stage whose origin is at the front right
  // as seen by the user (FRAME), so plates look the way they lie.
  const mapTurnDeg = wellSelectorState.mapRotationDeg === 180 ? 180 : 0;
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const focusMapState = useSelector(focusMapSlice.getFocusMapState);
  const focusMapManualPoints = useSelector(focusMapSlice.getManualPoints);
  const overviewRegState = useSelector(overviewRegSlice.getOverviewRegistrationState);
  const stageMapState = useSelector(stageMapSlice.getStageMapState);
  const scanPicture = useSelector(
    (state) => experimentStateSlice.getExperimentState(state)?.scanPicture,
  );
  // The stage position and the tiles taken change several times a second during
  // a run: they are read from the store when the map is painted (see below) or
  // a point is made, not by rendering this component.
  const store = useStore();
  const readPosition = useReadPosition();
  const readScannedTiles = () =>
    experimentStateSlice.getExperimentState(store.getState())?.scannedTiles || [];

  // Preloaded overlay images cache (HTML Image objects)
  const overlayImagesRef = useRef({});
  // Stage map tile previews cache, keyed by tile id
  const stageMapTileImagesRef = useRef({});
  // The scan's picture over the prescan: one decoded bitmap, fetched once per
  // revision the backend announces (sigScanPictureUpdated), one fetch at a time.
  const scanPictureRef = useRef({ bitmap: null, bbox: null, rev: -1 });
  const scanPictureFetch = useRef({ busy: false, wanted: 0 });

  // Planned automatic focus-grid points (crosses shown BEFORE measurement so
  // the user can prune them in the Focus Map panel). Mirrors the backend grid
  // for the current selection; user deletions are subtracted via their keys.
  const plannedFocusPoints = useMemo(() => {
    const cfg = focusMapState?.config;
    if (!cfg?.enabled || cfg?.use_manual_map) return [];
    return filterRemovedPlannedPoints(
      computePlannedFocusPoints(
        experimentState,
        objectiveState,
        wellSelectorState,
        cfg,
      ),
      focusMapState?.plannedRemovedKeys,
    );
  }, [
    experimentState,
    objectiveState,
    wellSelectorState,
    focusMapState?.config,
    focusMapState?.plannedRemovedKeys,
  ]);

  //##################################################################################
  useImperativeHandle(ref, () => ({
    resetView: () => {
      //reset scale and offset
      setScale(1);
      setOffset({ x: 0, y: 0 });
    },
    resetHistory: () => {
      //clear position history
      trailRef.current = [];
      repaint(false);
    },
    clearFreehand: () => {
      setFreehandPoints([]);
      setIsFreehandDrawing(false);
      setFreehandClosed(false);
    },
    /** Append a vertex at an absolute stage position (µm). */
    addFreehandVertex: ({ x, y }) => {
      setFreehandPoints((prev) => (freehandClosed ? [{ x, y }] : [...prev, { x, y }]));
      setFreehandClosed(false);
    },
    /** Close the polygon being built (needs at least 3 vertices). */
    closeFreehand: () => {
      setIsFreehandDrawing(false);
      setFreehandClosed(freehandPoints.length >= 3);
      return freehandPoints.length >= 3;
    },
    /**
     * Build the polygon as the convex hull of the current point list, so a
     * handful of points dropped around the tissue become a region to scan.
     * Monotone chain; returns the number of hull vertices.
     */
    wrapPointsIntoFreehand: () => {
      const pts = (experimentState.pointList || []).map((p) => ({ x: p.x, y: p.y }));
      if (pts.length < 3) return 0;
      const sorted = [...pts].sort((a, b) => a.x - b.x || a.y - b.y);
      const cross = (o, a, b) =>
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
      const half = (input) => {
        const out = [];
        for (const p of input) {
          while (out.length >= 2 && cross(out[out.length - 2], out[out.length - 1], p) <= 0) {
            out.pop();
          }
          out.push(p);
        }
        out.pop();
        return out;
      };
      const hull = [...half(sorted), ...half([...sorted].reverse())];
      if (hull.length < 3) return 0;
      setFreehandPoints(hull);
      setIsFreehandDrawing(false);
      setFreehandClosed(true);
      return hull.length;
    },
    freehandVertexCount: () => freehandPoints.length,
    /**
     * Generate scan positions inside the closed freehand polygon using
     * the current objective FOV (with optional overlap).
     * Returns an array of {x, y} in physical (µm) coordinates.
     */
    generateFreehandScanPositions: (overlap = 0) =>
      wsUtils.generatePolygonScanPositions(
        freehandPoints,
        objectiveState?.fovX || 0,
        objectiveState?.fovY || 0,
        overlap,
      ),
    /** The closed freehand polygon as drawn, in physical (µm) coordinates. */
    getFreehandPolygon: () => freehandPoints.map((p) => ({ x: p.x, y: p.y })),
  }));

  //##################################################################################
  useEffect(() => {
    //get canvas ref
    const canvas = canvasRef.current;

    //focus canvas
    canvas.focus();

    // Add event listener to prevent default scrolling for the canvas
    const preventDefaultScroll = (e) => {
      if (e.ctrlKey) e.preventDefault();
    };
    canvas.addEventListener("wheel", preventDefaultScroll, { passive: false });

    return () => {
      canvas.removeEventListener("wheel", preventDefaultScroll);
    };
  }, []); //Triggered on component startup

  //##################################################################################
  useEffect(() => {
    //initial fov request
    //console.log("initial fov request ");
    fetchObjectiveControllerGetStatus(dispatch);
  }, []); //TODO maybe add connection change

  //##################################################################################
  // The map is painted in two layers. The base (plate, images, planned tiles:
  // thousands of rectangles at 20x) is kept in a canvas of its own and painted
  // again only when one of its inputs changed. What moves during a run (tiles
  // taken, trail, microscope) and what follows the mouse is drawn over it at
  // every repaint. At most one repaint per animation frame, with the latest
  // closure: mouse moves change state far faster than the screen refreshes.
  const baseRef = useRef({ canvas: null, dirty: true });
  const renderCanvasRef = useRef(null);
  useEffect(() => {
    renderCanvasRef.current = renderCanvas; // after render: renderCanvas is declared below
  });
  const renderFrameRef = useRef(0);
  const repaint = useCallback((base = true) => {
    if (base) baseRef.current.dirty = true;
    if (renderFrameRef.current) return;
    renderFrameRef.current = requestAnimationFrame(() => {
      renderFrameRef.current = 0;
      if (canvasRef.current) renderCanvasRef.current?.();
    });
  }, []);
  useEffect(
    () => () => {
      cancelAnimationFrame(renderFrameRef.current);
      renderFrameRef.current = 0;
    },
    [],
  );

  // Follow the stage and the tiles taken without rendering
  useEffect(() => {
    // Not into the trail: what the store holds now may be the last session's.
    let position = positionSlice.getPositionState(store.getState());
    let tiles = experimentStateSlice.getExperimentState(store.getState())?.scannedTiles;
    const follow = () => {
      const state = store.getState();
      const nextPosition = positionSlice.getPositionState(state);
      const nextTiles = experimentStateSlice.getExperimentState(state)?.scannedTiles;
      if (nextPosition === position && nextTiles === tiles) return;
      // The scan's picture in the base is clipped to the tiles: a new run or
      // "Clear scanned tiles" empties it, new tiles come with a new picture.
      const fewer = (nextTiles?.length || 0) < (tiles?.length || 0);
      position = nextPosition;
      tiles = nextTiles;
      const { x, y } = position || {};
      const trail = trailRef.current;
      const last = trail[trail.length - 1];
      if (x != null && y != null && (last?.x !== x || last?.y !== y)) {
        trail.push({ x, y });
        if (trail.length > 1000) trail.shift();
      }
      repaint(fewer);
    };
    return store.subscribe(follow);
  }, [store, repaint]);

  // The canvas takes its size from its box only when it repaints. A window
  // resize, the browser's zoom or another UI size change that box without a
  // state change: until the next repaint the old drawing was stretched over
  // the new box and every click landed off by the stretch.
  useEffect(() => {
    const box = canvasRef.current?.parentElement;
    if (!box || typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(() => repaint());
    observer.observe(box);
    return () => observer.disconnect();
  }, [repaint]);

  // the point under the mouse is darker in this mode, and points are in the base
  const hoverPosition = wellSelectorState.mode === Mode.SINGLE_SELECT ? mouseMovePosition : null;
  useEffect(() => {
    repaint();
  }, [
    repaint,
    scale,
    offset,
    wellSelectorState,
    experimentState,
    objectiveState,
    mouseDownFlag, // the area under the brush leaves the base while it is painted
    dragPointIndex,
    hoverPosition,
    overviewRegState.overlayEnabled,
    overviewRegState.overlayOpacity,
    overviewRegState.overlayData,
    stageMapState.showOnWellplate,
    stageMapState.tiles,
    stageMapState.channels,
  ]);
  useEffect(() => {
    repaint(false);
  }, [
    repaint,
    freehandPoints,
    freehandClosed,
    mouseDownPosition,
    mouseMovePosition,
    focusMapState,
    focusMapManualPoints,
  ]);

  // The scan's picture: fetched when the backend says it changed, one request
  // at a time (a newer revision is fetched when it returns), one bitmap kept.
  const scanPictureRev = scanPicture?.rev ?? 0;
  const scanPictureHasBox = !!scanPicture?.bbox;
  useEffect(() => {
    apiStageMapGetScanPictureInfo()
      .then((info) => info && dispatch(experimentStateSlice.setScanPicture(info)))
      .catch(() => {});
  }, [dispatch]);
  useEffect(() => {
    const f = scanPictureFetch.current;
    f.wanted = scanPictureRev;
    if (!scanPictureHasBox) {
      scanPictureRef.current.bitmap?.close?.();
      scanPictureRef.current = { bitmap: null, bbox: null, rev: scanPictureRev };
      repaint();
      return;
    }
    if (f.busy) return;
    f.busy = true;
    (async () => {
      try {
        while (scanPictureRef.current.rev !== f.wanted) {
          const rev = f.wanted;
          const { blob, bbox } = await apiStageMapGetScanPicture(1600);
          const bitmap = bbox ? await createImageBitmap(blob) : null;
          scanPictureRef.current.bitmap?.close?.();
          scanPictureRef.current = { bitmap, bbox, rev };
          repaint();
        }
      } catch (e) {
        scanPictureRef.current.rev = f.wanted; // e.g. 404 before a scan: wait for the next one
      } finally {
        f.busy = false;
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scanPictureRev, scanPictureHasBox]);

  //##################################################################################

  //##################################################################################
  const calcPixelToPhysicalRatio = () => {
    return canvasRef.current.width / experimentState.wellLayout.width;
    //return canvasRef.current.height / experimentState.wellLayout.height; // should be the same like width ratio
  };

  const calcPhy2Px = (physical) => {
    return physical * calcPixelToPhysicalRatio();
  };

  const calcPx2Phy = (pixel) => {
    return pixel / calcPixelToPhysicalRatio();
  };

  // Labels stay readable on a turned map: drawn upright at their anchor.
  const fillTextUpright = (ctx, text, x, y) => {
    if (mapTurnDeg !== 180) {
      ctx.fillText(text, x, y);
      return;
    }
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.PI);
    ctx.fillText(text, 0, 0);
    ctx.restore();
  };

  const calcPhyPoint2PxPoint = (point) => ({
    x: point.x * calcPixelToPhysicalRatio(),
    y: point.y * calcPixelToPhysicalRatio(),
  });

  const calcPxPoint2PhyPoint = (point) => ({
    x: point.x / calcPixelToPhysicalRatio(),
    y: point.y / calcPixelToPhysicalRatio(),
  });

  //##################################################################################
  const drawWell = (ctx, well, strokeStyle = "black", lineWidth = 2) => {
    // Convert physical values into pixel space
    const x = calcPhy2Px(well.x);
    const y = calcPhy2Px(well.y);
    const radius = calcPhy2Px(well.radius);
    const width = calcPhy2Px(well.width);
    const height = calcPhy2Px(well.height);

    // Set the drawing style (use defaults if not provided)
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;

    // Draw well based on its shape
    if (well.shape === "circle") {
      // Draw a circle
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.stroke();
    } else if (well.shape === "rectangle") {
      // Draw a rectangle
      const topLeftX = x - width / 2;
      const topLeftY = y - height / 2;
      ctx.strokeRect(topLeftX, topLeftY, width, height);
    }

    //draw name if exsists
    if (well.name) {
      ctx.font = "12px Arial";
      ctx.fillStyle = strokeStyle;
      ctx.textAlign = "center";
      // A small circle inside another well (the slide holder's calibration mark
      // in the middle of slide 1) would print its name over that well's name:
      // its name goes under the circle instead.
      const nested =
        well.shape === "circle" &&
        (experimentState.wellLayout?.wells || []).some(
          (o) =>
            o !== well &&
            o.shape === "rectangle" &&
            Math.abs(well.x - o.x) < o.width / 2 &&
            Math.abs(well.y - o.y) < o.height / 2,
        );
      fillTextUpright(ctx, well.name, x, nested ? y + radius + 14 : y);
    }
  };

  //##################################################################################
  function drawRectangleWithCross(ctx, rectPosition, rectWidth, rectHeight) {
    // Define the center of the rectangle
    const rectCenterX = rectPosition.x;
    const rectCenterY = rectPosition.y;

    // Define cross dimensions (half of the smallest dimension of the rectangle)
    const crossSize = Math.min(rectWidth, rectHeight) / 2;

    // Draw the rectangle (centered at rectCenterX, rectCenterY)
    ctx.beginPath();
    ctx.rect(
      rectCenterX - rectWidth / 2,
      rectCenterY - rectHeight / 2,
      rectWidth,
      rectHeight
    );
    ctx.stroke(); // Stroke the rectangle

    // Draw the cross inside the rectangle, centered
    // Vertical line of the cross
    ctx.beginPath();
    ctx.moveTo(rectCenterX, rectCenterY - crossSize / 2);
    ctx.lineTo(rectCenterX, rectCenterY + crossSize / 2);
    ctx.stroke();

    // Horizontal line of the cross
    ctx.beginPath();
    ctx.moveTo(rectCenterX - crossSize / 2, rectCenterY);
    ctx.lineTo(rectCenterX + crossSize / 2, rectCenterY);
    ctx.stroke();
  }

  //##################################################################################
  function isWellInsideSelection(well, fromPositionPx, toPositionPx) {
    // Convert positions using calcPx2Phy
    const fromX = calcPx2Phy(fromPositionPx.x);
    const fromY = calcPx2Phy(fromPositionPx.y);
    const toX = calcPx2Phy(toPositionPx.x);
    const toY = calcPx2Phy(toPositionPx.y);

    //shape
    let isInside = false;
    if (well.shape == "circle") {
      isInside = wsUtils.isCircleInsideRect(
        well.x,
        well.y,
        well.radius,
        fromX,
        fromY,
        toX,
        toY
      );
    } else if (well.shape == "rectangle") {
      isInside = wsUtils.isRectInsideRect(
        well.x,
        well.y,
        well.width,
        well.height,
        fromX,
        fromY,
        toX,
        toY
      );
      //console.log("isWellInsideSelection::isRectInsideRect", isInside)
    }

    // Check if the well (circle) is inside the rectangle using wsUtils
    return isInside;
  }

  //##################################################################################

  function getRasterWidthAsPx() {
    return calcPhy2Px(objectiveState.fovX);
  }

  function getRasterHeightAsPx() {
    return calcPhy2Px(objectiveState.fovY);
  }

  //##################################################################################
  const renderCanvas = () => {

    //------------ create canvas

    // Gone (an image decoded after the map closed) or hidden (the plate map
    // stays mounted under another viewport tab, its box 0 px wide): nothing to
    // draw, and every µm would map to 0 px. The ResizeObserver repaints it
    // when it is shown again.
    const canvas = canvasRef.current;
    const clientWidth = canvas?.parentElement?.clientWidth || 0;
    if (!canvas || clientWidth <= 0 || !(experimentState.wellLayout?.width > 0)) return;

    //set canvas dimensions
    const aspectRatio =
      experimentState.wellLayout.width / experimentState.wellLayout.height;
    const width = clientWidth;
    const height = Math.floor(clientWidth / aspectRatio);
    const base = baseRef.current;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      base.dirty = true;
    }

    if (base.dirty) {
      base.dirty = false;
      base.canvas = base.canvas || document.createElement("canvas");
      base.canvas.width = width; // also clears it and resets its drawing state
      base.canvas.height = height;
      drawBase(base.canvas.getContext("2d"));
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(base.canvas, 0, 0);
    ctx.translate(offset.x, offset.y);
    ctx.scale(scale, scale);
    turnMap(ctx);
    drawFront(ctx);
    ctx.restore();
  };

  // The drawing turned round (Layers: "Stage origin at the bottom right"):
  // everything after it is drawn in stage µm as before and the mouse is turned
  // back in getLocalMousePosition.
  const turnMap = (ctx) => {
    if (mapTurnDeg !== 180) return;
    ctx.translate(ctx.canvas.width, ctx.canvas.height);
    ctx.rotate(Math.PI);
  };

  // The base layer: plate, images, planned tiles (see baseRef)
  const drawBase = (ctx) => {
    const { canvas } = ctx;
    ctx.translate(offset.x, offset.y);
    ctx.scale(scale, scale);

    //------------  draw background

    //ctx.fillStyle = "white"; // Replace with your desired background color
    //ctx.fillRect(0, 0, canvas.width, canvas.height);

    //------------ draw the border

    ctx.beginPath();
    ctx.fillStyle = "white";
    ctx.strokeStyle = "darkgray"; // Border color
    ctx.lineWidth = 8; // Border thickness

    // Draw three sides: left, right, and bottom
    const boffset = 4;
    const triangleSize = ctx.canvas.height * 0.05;
    ctx.moveTo(boffset, triangleSize);
    ctx.lineTo(triangleSize + boffset, boffset);
    ctx.lineTo(canvas.width - boffset, boffset); // Top (not drawn here, so no need for this)
    ctx.lineTo(canvas.width - boffset, canvas.height - boffset); // Right
    ctx.lineTo(boffset, canvas.height - boffset); // Bottom
    ctx.closePath();

    ctx.stroke(); // Apply the stroke
    ctx.fill();

    // The plate outline above is not turned: its notch marks where A1 lies.
    turnMap(ctx);

    //------------ draw raster
    /*
    ctx.strokeStyle = "rgb(230, 230, 230)"; // Grid line color
    ctx.lineWidth = 1;
    for (let x = 0; x < canvas.width; x += getRasterWidthAsPx()) {
      for (let y = 0; y < canvas.height; y += getRasterHeightAsPx()) {
        ctx.strokeRect(
          x,
          y,
          getRasterWidthAsPx(),
          getRasterHeightAsPx()
        );
      }
    } */

    //------------ draw wells

    experimentState.wellLayout.wells.forEach((well) => {
      //draw well
      drawWell(ctx, well, "darkgray", 2);
    });

    //------------ images under everything else: overview camera, prescan/map tiles
    drawOverviewOverlay(ctx);
    drawStageMapTilesOverlay(ctx);

    //------------  draw global point list path (scan order, faint)

    // through the rows checked for the scan only
    const scanPath = scannedPoints(experimentState.pointList);
    if (scanPath.length > 1) {
      ctx.strokeStyle = MAP_COLORS.tile;
      ctx.lineWidth = 1 / scale;
      ctx.setLineDash([4 / scale, 4 / scale]);
      ctx.beginPath();
      ctx.moveTo(calcPhy2Px(scanPath[0].x), calcPhy2Px(scanPath[0].y)); // Move to the first point
      scanPath.forEach((itPoint) => {
        ctx.lineTo(calcPhy2Px(itPoint.x), calcPhy2Px(itPoint.y)); // Draw lines to each point
      });
      ctx.stroke(); // Apply the stroke to actually draw the path
      ctx.setLineDash([]);
    }

    //------------ draw global point list

    experimentState.pointList.forEach((itPoint, index) => {
      // The area under the brush is drawn as its mask (drawBrushMask) instead.
      if (brushRef.current && brushRef.current.pointId && itPoint.id === brushRef.current.pointId) return;

      // Unchecked in the position list: kept on the map, dimmed, not scanned.
      // Set for every point because the branches below return early.
      ctx.globalAlpha = isScanned(itPoint) ? 1 : 0.3;

      // Define the square's position and size
      const rasterWidthOverlapedPx =
        getRasterWidthAsPx() * (1 - (experimentState.parameterValue.overlapWidth || 0));
      const rasterHeightOverlapedPx =
        getRasterHeightAsPx() * (1 - (experimentState.parameterValue.overlapHeight || 0));
      // No field yet (objective status not in) or an overlap of 100 %: no
      // tiles to lay out; the rasters below refuse a step of 0.
      const rasterOk = rasterWidthOverlapedPx > 0 && rasterHeightOverlapedPx > 0;

      //center square
      const pointCenterXpx = calcPhy2Px(itPoint.x); // - Math.min(squareWidth, getRasterWidthAsPx()) / 2;
      const pointCenterYpx = calcPhy2Px(itPoint.y); // - Math.min(squareHeight, getRasterHeightAsPx()) / 2;

      // Planned tiles: thin, light, the same width at any zoom
      ctx.strokeStyle = MAP_COLORS.tile;
      ctx.lineWidth = 1 / scale;
      ctx.lineCap = "round";

      //calc neighbors
      let neighborPointList = [];

      // Pre-computed scan positions (e.g. a freehand region converted to scan
      // points) ride along on the point itself in physical µm. Draw each one as
      // a full-FOV tile so the individual scan points inside the group are
      // visible — otherwise the shape/wellMode branches below find nothing to
      // render and the converted region shows up as empty.
      if (Array.isArray(itPoint.neighborPointList) && itPoint.neighborPointList.length > 0) {
        neighborPointList = itPoint.neighborPointList.map((pos) => ({
          x: calcPhy2Px(pos.x),
          y: calcPhy2Px(pos.y),
          iX: pos.iX,
          iY: pos.iY,
        }));

      // n x n fields around a well's centre (plateLayout.wellPoint)
      } else if (rasterOk && itPoint.fieldGrid) {
        neighborPointList = fieldGridPositions(
          itPoint,
          calcPx2Phy(rasterWidthOverlapedPx),
          calcPx2Phy(rasterHeightOverlapedPx),
        ).map((pos) => ({ x: calcPhy2Px(pos.x), y: calcPhy2Px(pos.y), iX: pos.iX, iY: pos.iY }));

      // Check for new well-based patterns first
      } else if (itPoint.wellMode === "center_only") {
        // Find wells that intersect with this point and return their centers
        const intersectingWells = wsUtils.findWellsAtPosition(itPoint, experimentState.wellLayout);
        const centerPositions = wsUtils.generateWellCenterPositions(intersectingWells, experimentState.wellLayout);
        neighborPointList = centerPositions.map(pos => ({
          x: calcPhy2Px(pos.x),
          y: calcPhy2Px(pos.y),
          iX: pos.iX,
          iY: pos.iY
        }));
        
      } else if (rasterOk && itPoint.wellMode === "pattern") {
        // Generate pattern within wells
        const intersectingWells = wsUtils.findWellsAtPosition(itPoint, experimentState.wellLayout);
        let patternPositions = [];
        
        if (itPoint.patternType === "circle") {
          patternPositions = wsUtils.generateWellCirclePattern(
            intersectingWells,
            itPoint.patternRadius || 50,
            itPoint.patternOverlap || 0.1,
            Math.min(objectiveState.fovX, objectiveState.fovY) * (1 - (experimentState.parameterValue.overlapWidth || 0))
          );
        } else if (itPoint.patternType === "rectangle") {
          patternPositions = wsUtils.generateWellRectanglePattern(
            intersectingWells,
            itPoint.patternWidth || 100,
            itPoint.patternHeight || 100,
            itPoint.patternOverlap || 0.1,
            Math.min(objectiveState.fovX, objectiveState.fovY) * (1 - (experimentState.parameterValue.overlapWidth || 0))
          );
        }
        
        neighborPointList = patternPositions.map(pos => ({
          x: calcPhy2Px(pos.x),
          y: calcPhy2Px(pos.y),
          iX: pos.iX,
          iY: pos.iY
        }));
        
      } else if (rasterOk && itPoint.shape == Shape.CIRCLE) {
        //calc neighbors
        const rasterCenterPx = {
          x: calcPhy2Px(itPoint.x),
          y: calcPhy2Px(itPoint.y),
        };

        neighborPointList = wsUtils.calculateRasterOval(
          rasterCenterPx,
          rasterWidthOverlapedPx,
          rasterHeightOverlapedPx,
          calcPhy2Px(itPoint.circleRadiusX),
          calcPhy2Px(itPoint.circleRadiusY)
        );
      } else if (rasterOk && itPoint.shape == Shape.RECTANGLE) {
        //calc neighbors
        const rasterCenterPx = {
          x: calcPhy2Px(itPoint.x),
          y: calcPhy2Px(itPoint.y),
        };

        neighborPointList = wsUtils.calculateRasterRect(
          rasterCenterPx,
          rasterWidthOverlapedPx,
          rasterHeightOverlapedPx,
          calcPhy2Px(itPoint.rectPlusX),
          calcPhy2Px(itPoint.rectMinusX),
          calcPhy2Px(itPoint.rectPlusY),
          calcPhy2Px(itPoint.rectMinusY)
        );
      }

      // Tiles smaller than ~8 screen pixels merge into a solid block that reads
      // as "scanned" (a whole slide at 20x is 18000 tiles): draw only the
      // area's outline then.
      const denseTiles = getRasterWidthAsPx() * scale < 8;

      // draw the neighbors
      (denseTiles ? [] : neighborPointList).forEach((point) => {
        // Tiles should always be the same size (full FOV)
        // Only the spacing between them changes based on overlap
        const neighborWidth = getRasterWidthAsPx();
        const neighborHeight = getRasterHeightAsPx();
        
        ctx.strokeRect(
          point.x - neighborWidth / 2,
          point.y - neighborHeight / 2,
          neighborWidth,
          neighborHeight
        );
      });

      // Tissue found on the prescan (green), under the scan outline
      if (wellSelectorState.showTissue !== false && Array.isArray(itPoint.tissueOutlines)) {
        drawPolygons(ctx, itPoint.tissueOutlines, MAP_COLORS.tissue, MAP_COLORS.tissueFill);
      }

      //draw the point area shape (blue, dashed: what will be scanned)
      const isRegion =
        Array.isArray(itPoint.neighborPointList) && itPoint.neighborPointList.length > 0;
      if (wellSelectorState.showShape || isRegion || denseTiles) {
        ctx.strokeStyle = MAP_COLORS.scanArea;
        ctx.lineWidth = 1.5 / scale;
        ctx.setLineDash([6 / scale, 4 / scale]);
        if (Array.isArray(itPoint.polygon) && itPoint.polygon.length > 2) {
          drawPolygons(ctx, areaBrush.regionLoops(itPoint), MAP_COLORS.scanArea, null);
        } else if (itPoint.shape == Shape.CIRCLE) {
          // Draw circle
          ctx.beginPath();
          ctx.ellipse(
            calcPhy2Px(itPoint.x), // center x
            calcPhy2Px(itPoint.y), // center y
            calcPhy2Px(itPoint.circleRadiusX),
            calcPhy2Px(itPoint.circleRadiusY),
            0, // rotation
            0, // start angle
            2 * Math.PI // end angle
          );
          ctx.stroke();
        } else if (itPoint.shape == Shape.RECTANGLE) {
          // Draw rectangle
          ctx.strokeRect(
            calcPhy2Px(itPoint.x - itPoint.rectMinusX),
            calcPhy2Px(itPoint.y - itPoint.rectMinusY),
            calcPhy2Px(itPoint.rectPlusX + itPoint.rectMinusX),
            calcPhy2Px(itPoint.rectPlusY + itPoint.rectMinusY)
          );
        }
        ctx.setLineDash([]);
      }

      // A region (freehand, tissue) is its outline and tiles: no centre square,
      // its name at the top-left corner of its tiles instead.
      if (isRegion) {
        const xs = itPoint.neighborPointList.map((n) => calcPhy2Px(n.x));
        const ys = itPoint.neighborPointList.map((n) => calcPhy2Px(n.y));
        const regionFont = 11 / scale;
        ctx.font = `${regionFont}px Arial`;
        ctx.fillStyle = MAP_COLORS.scanArea;
        fillTextUpright(
          ctx,
          `${index} ${itPoint.name || ""}`.trim(),
          Math.min(...xs) - getRasterWidthAsPx() / 2,
          Math.min(...ys) - getRasterHeightAsPx() / 2 - 3 / scale,
        );
        return;
      }

      // Draw center square (a single position): blue like the scan areas
      ctx.strokeStyle = MAP_COLORS.scanArea;
      ctx.fillStyle = "rgba(30, 136, 229, 0.06)";
      ctx.lineWidth = 1.5 / scale;
      ctx.lineCap = "round";

      // check if center square selected
      if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
        //check if mouse down
        if (mouseDownFlag) {
          //check if point is dragged by the user
          if (dragPointIndex == index) {
            ctx.strokeStyle = "#0d47a1"; // darker while dragged by the user
            ctx.fillStyle = "rgba(13, 71, 161, 0.4)";
          }
        } else {
          //check if mouse is over point while moving without dragging
          if (
            wsUtils.isPointInsideRect(
              mouseMovePosition,
              calcPhyPoint2PxPoint(itPoint),
              rasterWidthOverlapedPx,
              rasterHeightOverlapedPx
            )
          ) {
            ctx.strokeStyle = "#0d47a1"; // darker under the mouse
            ctx.fillStyle = "rgba(13, 71, 161, 0.15)";
          }
        }
      }

      // Draw the square
      const centerWidth = wellSelectorState.showOverlap
        ? getRasterWidthAsPx()
        : Math.min(rasterWidthOverlapedPx, getRasterWidthAsPx());
      const centerHeight = wellSelectorState.showOverlap
        ? getRasterHeightAsPx()
        : Math.min(rasterHeightOverlapedPx, getRasterHeightAsPx());
      //const centerWidth = getRasterWidthAsPx();
      //const centerHeight = getRasterHeightAsPx();
      ctx.beginPath();
      ctx.rect(
        pointCenterXpx - centerWidth / 2,
        pointCenterYpx - centerHeight / 2,
        centerWidth,
        centerHeight
      );
      ctx.fill();
      ctx.stroke();

      // draw the index as label
      const fontSize = 10 / scale;
      ctx.font = `${fontSize}px Arial`;
      ctx.fillStyle = ctx.strokeStyle; //"black"; use same color for text
      const textWidth = ctx.measureText(index).width;
      const textX = pointCenterXpx - centerWidth / 2 + 2;
      const textY = pointCenterYpx - centerHeight / 2 - 2; // "-2" Adjust for vertical alignment
      fillTextUpright(ctx, index, textX, textY);
    });
    ctx.globalAlpha = 1;
  };

  // What moves or follows the mouse, over the base layer
  const drawFront = (ctx) => {
    //------------ tiles already taken in the run (filled = done)
    if (wellSelectorState.showScanned !== false) drawScannedTiles(ctx);

    //------------ clear-glass spot of the shading reference
    drawGlassSpot(ctx);

    //------------ draw mode area select

    if (wellSelectorState.mode == Mode.AREA_SELECT) {
      // Use area select overlap settings from wellSelectorState
      const areaOverlap = wellSelectorState.areaSelectOverlap || 0;
      if (mouseDownFlag && getRasterWidthAsPx() > 0 && getRasterHeightAsPx() > 0 && areaOverlap < 1) {
        
        // Define the square's position and size
        const rasterWidthOverlaped =
          getRasterWidthAsPx() * (1 - areaOverlap);
        const rasterHeightOverlaped =
          getRasterHeightAsPx() * (1 - areaOverlap);

        //draw the tiles
        ctx.strokeStyle = "red"; // Grid line color
        ctx.lineWidth = 1 / scale;

        //generate points in rect
        const pointsInRectList = wsUtils.generateCenterPointsInRect(
          mouseDownPosition,
          mouseMovePosition,
          rasterWidthOverlaped,
          rasterHeightOverlaped
        );

        // Draw squares inside the bounding box
        if (isShiftKeyPressed) {
          //shift: create multiple points
          //create multiple points
          pointsInRectList.forEach((point) => {
            // Tiles should always be the same size (full FOV)
            const insideWidth = getRasterWidthAsPx();
            const insideHeight = getRasterHeightAsPx();
            ctx.strokeRect(
              point.x, // - insideWidth/2,
              point.y, // - insideHeight/2,
              insideWidth,
              insideHeight
            );
          });
        } else {
          //without shift: create single point
          //calc and draw center rect
          const centerPoint = wsUtils.calcCenterPoint(
            mouseDownPosition,
            mouseMovePosition
          );
          // Tiles should always be the same size (full FOV)
          const usedWidth = getRasterWidthAsPx();
          const usedHeight = getRasterHeightAsPx();
          ctx.strokeRect(
            centerPoint.x - usedWidth / 2,
            centerPoint.y - usedHeight / 2,
            usedWidth,
            usedHeight
          );

          //calc neighbors
          const rectangleWidth = Math.abs(
            mouseMovePosition.x - mouseDownPosition.x
          );
          const rectangleHeight = Math.abs(
            mouseMovePosition.y - mouseDownPosition.y
          );

          const timesWidth = Math.floor(rectangleWidth / rasterWidthOverlaped);
          const timesHeight = Math.floor(
            rectangleHeight / rasterHeightOverlaped
          );
          const neighborsWidth = Math.ceil(timesWidth / 2);
          const neighborsHeight = Math.ceil(timesHeight / 2);

          // calc neighbor poitn list
          const neighborPointList = wsUtils.calculateNeighborPointsSquare(
            centerPoint.x,
            centerPoint.y,
            rasterWidthOverlaped,
            rasterHeightOverlaped,
            neighborsWidth,
            neighborsHeight
          );

          // draw neighbors
          neighborPointList.forEach((point) => {
            // Tiles should always be the same size (full FOV)
            const neighborWidth = getRasterWidthAsPx();
            const neighborHeight = getRasterHeightAsPx();

            ctx.strokeRect(
              point.x - neighborWidth / 2,
              point.y - neighborHeight / 2,
              neighborWidth,
              neighborHeight
            );
          });
        }

        //draw the bounding box
        ctx.strokeStyle = "blue";
        ctx.lineWidth = 2;
        ctx.strokeRect(
          mouseDownPosition.x,
          mouseDownPosition.y,
          mouseMovePosition.x - mouseDownPosition.x,
          mouseMovePosition.y - mouseDownPosition.y
        );
      }
    }

    //------------ draw mode cup select

    if (wellSelectorState.mode == Mode.CUP_SELECT) {
      if (mouseDownFlag) {
        //draw selected wells (simply overdraw the wells)
        experimentState.wellLayout.wells.forEach((well) => {
          if (
            isWellInsideSelection(well, mouseDownPosition, mouseMovePosition)
          ) {
            drawWell(ctx, well, "red", 2);
          }
        });

        //draw the bounding box
        ctx.strokeStyle = "blue";
        ctx.lineWidth = 2;
        ctx.strokeRect(
          mouseDownPosition.x,
          mouseDownPosition.y,
          mouseMovePosition.x - mouseDownPosition.x,
          mouseMovePosition.y - mouseDownPosition.y
        );
      }
    }

    //------------ draw mode move camera

    if (wellSelectorState.mode == Mode.MOVE_CAMERA) {
      // draw mouse position
      ctx.strokeStyle = "black";
      drawRectangleWithCross(
        ctx,
        mouseMovePosition,
        getRasterWidthAsPx(),
        getRasterHeightAsPx()
      );
      // draw target camera position
      ctx.strokeStyle = "green";
      drawRectangleWithCross(
        ctx,
        calcPhyPoint2PxPoint(wellSelectorState.cameraTargetPosition),
        getRasterWidthAsPx(),
        getRasterHeightAsPx()
      );
    }

    //------------ draw global position

    /*ctx.beginPath();
    ctx.arc(position.x, position.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = "red";
    ctx.fill();*/

    //------------  draw mode

    /*ctx.font = "20px Arial";
    ctx.fillStyle = "black";
    ctx.fillText(wellSelectorState.mode, 10, 30);*/

    //------------  draw mouse up or down

    /*const status = mouseDownFlag
      ? `Mouse Down: ${Math.floor(mouseDownPosition.x)}x${Math.floor(
          mouseDownPosition.y
        )}`
      : "Mouse Up";
    ctx.fillText(status, 10, 50);*/

    //------------ draw mouse move

    /*if (mouseDownFlag) {
      ctx.fillText(
        `Mouse Move: ${Math.floor(mouseMovePosition.x)}x${Math.floor(
          mouseMovePosition.y
        )}`,
        10,
        70
      );
    }*/

    //------------ the stage's path (Layers: Stage trail, off by default)
    if (wellSelectorState.showTrail === true) drawPositionTrace(ctx);

    //------------ draw freehand polygon
    drawFreehandPolygon(ctx);

    //------------ the area being brushed
    drawBrushMask(ctx);

    //------------ draw focus map points overlay
    drawFocusMapOverlay(ctx);

    //------------ the microscope, on top of everything
    drawMicroscope(ctx);

    //------------ the brush ring follows the mouse
    drawBrushCursor(ctx);
  };

  //##################################################################################
  // Draw the user's freehand polygon (and a closed-fill once finished).
  const drawFreehandPolygon = (ctx) => {
    if (!freehandPoints || freehandPoints.length === 0) return;
    ctx.save();
    ctx.beginPath();
    freehandPoints.forEach((p, i) => {
      const px = calcPhyPoint2PxPoint(p);
      if (i === 0) ctx.moveTo(px.x, px.y);
      else ctx.lineTo(px.x, px.y);
    });
    if (freehandClosed) {
      ctx.closePath();
      ctx.fillStyle = "rgba(255, 200, 0, 0.15)";
      ctx.fill();
    }
    ctx.strokeStyle = freehandClosed ? "rgba(255, 150, 0, 0.9)" : "rgba(0, 150, 255, 0.9)";
    ctx.lineWidth = 2;
    ctx.stroke();
    // Vertices
    ctx.fillStyle = "rgba(0, 100, 200, 0.9)";
    freehandPoints.forEach((p) => {
      const px = calcPhyPoint2PxPoint(p);
      ctx.beginPath();
      ctx.arc(px.x, px.y, 3, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  };

  //##################################################################################
  // Draw overview camera overlay images on the well selector canvas
  const drawOverviewOverlay = (ctx) => {
    if (!overviewRegState.overlayEnabled) return;
    const overlayData = overviewRegState.overlayData;
    if (!overlayData || !overlayData.slides) return;

    const alpha = overviewRegState.overlayOpacity;
    ctx.save();
    ctx.globalAlpha = alpha;

    Object.values(overlayData.slides).forEach((slideData) => {
      if (!slideData.imageBase64 || !slideData.stageBounds) return;

      const bounds = slideData.stageBounds;
      // Keyed on the picture too: a line-up cuts the slide from another part of
      // the overview with the same timestamp, and the old crop stayed on the map.
      const b64 = slideData.imageBase64;
      const imgKey = `${slideData.slotId}_${slideData.updatedAt || ""}_${b64.length}_${b64.slice(-32)}`;

      // Check if image is already cached
      let cachedImg = overlayImagesRef.current[imgKey];
      if (!cachedImg) {
        // Load image and cache it
        const img = new Image();
        img.src = `data:${slideData.imageMimeType || "image/png"};base64,${slideData.imageBase64}`;
        img.onload = () => {
          overlayImagesRef.current[imgKey] = img;
          repaint();
        };
        return; // Skip this slide until image is loaded
      }

      // Convert stage bounds to canvas pixel coordinates
      const px = calcPhy2Px(bounds.minX);
      const py = calcPhy2Px(bounds.minY);
      const pw = calcPhy2Px(bounds.width);
      const ph = calcPhy2Px(bounds.height);

      try {
        ctx.drawImage(cachedImg, px, py, pw, ph);
      } catch (e) {
        // Image may not be loaded yet
      }
    });

    ctx.restore();
  };

  //##################################################################################
  // Draw the tiles collected by the StageMapController (e.g. a 4x overview
  // tilescan) at their true stage positions, underneath the selection/focus
  // layers, so a ROI for a higher-magnification scan can be picked on the
  // actual sample image. Tiles are centre-based stage µm rectangles with
  // downscaled JPEG previews (same data StageMapController.jsx renders).
  const drawStageMapTilesOverlay = (ctx) => {
    if (!stageMapState?.showOnWellplate) return;
    const tiles = stageMapState.tiles || [];
    if (tiles.length === 0) return;

    ctx.save();
    ctx.globalAlpha = 0.9;

    // Drop decoded bitmaps for tiles that are gone: the cache is one Image per
    // tile and a long mapping session would otherwise hold them all.
    const liveIds = new Set(tiles.map((t) => t.id));
    Object.keys(stageMapTileImagesRef.current).forEach((id) => {
      if (!liveIds.has(Number(id))) delete stageMapTileImagesRef.current[id];
    });

    tiles.forEach((tile) => {
      if (tile.x == null || tile.y == null || !tile.image) return;
      // The overview camera's tray picture is the map's prescan too (tissue
      // detection works from it), but on the plate map it belongs to the
      // "Overview camera image" layer, cut into slides and with its opacity.
      if (tile.source === "overview") return;
      // Respect the channel visibility toggles from the StageMap app
      const channel = stageMapState.channels?.[tile.channel || "default"];
      if (channel && channel.visible === false) return;

      let cachedImg = stageMapTileImagesRef.current[tile.id];
      if (!cachedImg) {
        const img = new Image();
        img.src = `data:image/jpeg;base64,${tile.image}`;
        img.onload = () => {
          stageMapTileImagesRef.current[tile.id] = img;
          repaint();
        };
        return; // Skip this tile until its preview is decoded
      }

      const px = calcPhy2Px(tile.x - tile.widthUm / 2);
      const py = calcPhy2Px(tile.y - tile.heightUm / 2);
      const pw = calcPhy2Px(tile.widthUm);
      const ph = calcPhy2Px(tile.heightUm);

      try {
        ctx.drawImage(cachedImg, px, py, pw, ph);
      } catch (e) {
        // Image may have been evicted/not decodable
      }
    });

    ctx.restore();
    drawScanPicture(ctx);
  };

  // The running or last scan over the prescan, only inside the tiles taken
  // (the picture is a rectangle; outside the tiles it holds nothing).
  const drawScanPicture = (ctx) => {
    const { bitmap, bbox } = scanPictureRef.current;
    const tiles = readScannedTiles();
    if (!bitmap || !bbox || tiles.length === 0) return;
    ctx.save();
    ctx.beginPath();
    tiles.forEach((t) => {
      if (!(t.w > 0 && t.h > 0)) return;
      ctx.rect(calcPhy2Px(t.x - t.w / 2), calcPhy2Px(t.y - t.h / 2), calcPhy2Px(t.w), calcPhy2Px(t.h));
    });
    ctx.clip();
    const [x0, y0, x1, y1] = bbox;
    ctx.drawImage(bitmap, calcPhy2Px(x0), calcPhy2Px(y0), calcPhy2Px(x1 - x0), calcPhy2Px(y1 - y0));
    ctx.restore();
  };

  //##################################################################################
  // Draw focus map grid points as black crosses and manual points as blue circles
  const drawFocusMapOverlay = (ctx) => {
    if (!focusMapState?.config?.enabled) return;
    // Check the overlay toggle (default to visible if property not yet in state)
    if (focusMapState?.ui?.showOverlayOnWellplate === false) return;

    const results = focusMapState.results || {};
    const crossSize = 3; // px half-size of each cross arm
    // Point hovered in the FocusMapDimension lists – emphasised here so the
    // user can see which cross/circle a list row corresponds to.
    const highlighted = focusMapState?.ui?.highlightedPoint || null;

    ctx.save();
    ctx.lineWidth = 2;
    ctx.lineCap = "round";

    // Draw PLANNED (not yet measured) automatic grid points as gray crosses,
    // so the grid is visible — and can be pruned in the Focus Map panel —
    // before the automatic measurement starts. Groups that already have
    // measured points draw their black crosses below instead.
    if (!focusMapState?.config?.use_manual_map && plannedFocusPoints.length > 0) {
      plannedFocusPoints.forEach((pt, idx) => {
        if (results[pt.groupId]?.points?.length > 0) return;
        const px = calcPhy2Px(pt.x);
        const py = calcPhy2Px(pt.y);

        const isHighlighted =
          highlighted &&
          highlighted.source === "planned" &&
          highlighted.index === idx;

        if (isHighlighted) {
          ctx.strokeStyle = "#FF9800";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(px, py, crossSize * 3, 0, 2 * Math.PI);
          ctx.stroke();
        }

        ctx.strokeStyle = isHighlighted ? "#FF9800" : "rgba(70, 70, 70, 0.8)";
        ctx.lineWidth = 2;
        const s = isHighlighted ? crossSize * 2 : crossSize;
        ctx.beginPath();
        ctx.moveTo(px - s, py - s);
        ctx.lineTo(px + s, py + s);
        ctx.moveTo(px + s, py - s);
        ctx.lineTo(px - s, py + s);
        ctx.stroke();
      });
    }

    // Draw measured grid points from computed results as black crosses.
    // In manual-map mode the per-region auto grid is not used, so skip these
    // crosses (they otherwise clutter the map with a grid) — only the manual
    // points below matter.
    if (!focusMapState?.config?.use_manual_map) {
      Object.entries(results).forEach(([groupId, group]) => {
        const points = group?.points || [];
        points.forEach((pt, idx) => {
          if (pt.x == null || pt.y == null) return;
          const px = calcPhy2Px(pt.x);
          const py = calcPhy2Px(pt.y);

          const isHighlighted =
            highlighted &&
            highlighted.source === "measured" &&
            highlighted.groupId === groupId &&
            highlighted.index === idx;

          if (isHighlighted) {
            // Orange ring + enlarged cross for the hovered list row
            ctx.strokeStyle = "#FF9800";
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(px, py, crossSize * 3, 0, 2 * Math.PI);
            ctx.stroke();
          }

          ctx.strokeStyle = isHighlighted ? "#FF9800" : "#000000";
          ctx.lineWidth = 2;
          const s = isHighlighted ? crossSize * 2 : crossSize;
          ctx.beginPath();
          ctx.moveTo(px - s, py - s);
          ctx.lineTo(px + s, py + s);
          ctx.moveTo(px + s, py - s);
          ctx.lineTo(px - s, py + s);
          ctx.stroke();
        });
      });
    }

    // Draw manual points as blue filled circles with white border
    if (focusMapManualPoints && focusMapManualPoints.length > 0) {
      focusMapManualPoints.forEach((pt, idx) => {
        if (pt.x == null || pt.y == null) return;
        const px = calcPhy2Px(pt.x);
        const py = calcPhy2Px(pt.y);

        const isHighlighted =
          highlighted &&
          highlighted.source === "manual" &&
          highlighted.index === idx;

        if (isHighlighted) {
          ctx.strokeStyle = "#FF9800";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(px, py, 9, 0, 2 * Math.PI);
          ctx.stroke();
        }

        // Blue filled circle
        ctx.fillStyle = "rgba(33, 150, 243, 0.8)";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        // Label index
        ctx.fillStyle = "#000000";
        ctx.font = "10px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        fillTextUpright(ctx, `M${idx + 1}`, px + 7, py - 2);
      });
    }

    ctx.restore();
  };

  //##################################################################################
  // Closed polygons (stage µm points); filled when ``fill`` is given. Line
  // width and dash are left as the caller set them, colour as given.
  // One path, filled even-odd: a hole the brush erased stays empty.
  const drawPolygons = (ctx, polygons, stroke, fill) => {
    const loops = (polygons || []).filter((poly) => Array.isArray(poly) && poly.length >= 3);
    if (!loops.length) return;
    ctx.beginPath();
    loops.forEach((poly) => {
      ctx.moveTo(calcPhy2Px(poly[0].x), calcPhy2Px(poly[0].y));
      for (let i = 1; i < poly.length; i++) ctx.lineTo(calcPhy2Px(poly[i].x), calcPhy2Px(poly[i].y));
      ctx.closePath();
    });
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill("evenodd");
    }
    ctx.strokeStyle = stroke;
    if (fill) ctx.lineWidth = 1.2 / scale;
    ctx.stroke();
  };

  //##################################################################################
  // Brush: paint what an area is made of (its tissue, else its outline) with
  // Add or Erase; on release the area, its tiles and focus points follow.
  // A stroke that starts outside every area and adds makes a new area.
  const brushRadiusUm = () => wellSelectorState.brushRadiusUm || 300;

  const startBrushStroke = (phy, invert) => {
    if (brushRef.current) finishBrushStroke();
    const erase = Boolean(wellSelectorState.brushErase) !== Boolean(invert);
    const r = brushRadiusUm();
    const list = experimentState.pointList;
    const index = areaBrush.brushTarget(list, phy, erase ? 0 : r);
    if (index < 0 && erase) return;
    const point = index >= 0 ? list[index] : null;
    const mask =
      (point && areaBrush.areaMask(point)) ||
      areaBrush.createMask(
        { minX: phy.x - r, minY: phy.y - r, maxX: phy.x + r, maxY: phy.y + r },
        areaBrush.DEFAULT_CELL_UM,
      );
    brushRef.current = {
      index,
      pointId: point ? point.id : null,
      tissue: point ? areaBrush.isTissueArea(point) : true,
      value: erase ? 0 : 1,
      mask: areaBrush.paintDisc(mask, phy.x, phy.y, r, erase ? 0 : 1),
      last: phy,
      box: { minX: phy.x - r, minY: phy.y - r, maxX: phy.x + r, maxY: phy.y + r },
      overlay: null,
    };
    setBrushTick((t) => t + 1);
  };

  const continueBrushStroke = (phy) => {
    const stroke = brushRef.current;
    const r = brushRadiusUm();
    stroke.mask = areaBrush.paintSegment(stroke.mask, stroke.last, phy, r, stroke.value);
    stroke.last = phy;
    stroke.box = {
      minX: Math.min(stroke.box.minX, phy.x - r),
      minY: Math.min(stroke.box.minY, phy.y - r),
      maxX: Math.max(stroke.box.maxX, phy.x + r),
      maxY: Math.max(stroke.box.maxY, phy.y + r),
    };
    stroke.overlay = null;
    setBrushTick((t) => t + 1);
  };

  const finishBrushStroke = () => {
    const stroke = brushRef.current;
    brushRef.current = null;
    // An eraser that only just reached an edge leaves a sliver; clear it.
    if (!stroke.value) areaBrush.openMask(stroke.mask, stroke.box);
    const options = {
      fovX: objectiveState.fovX,
      fovY: objectiveState.fovY,
      overlap: wellSelectorState.areaSelectOverlap || 0,
      tissue: stroke.tissue,
    };
    const list = experimentState.pointList;
    // Painted into another area of its kind: the two become one (one region,
    // one image) instead of scanning the same tissue twice.
    const removeAbsorbed = (absorbed) =>
      [...absorbed].sort((a, b) => b - a).forEach((i) => dispatch(experimentSlice.removePoint(i)));
    if (stroke.index < 0) {
      const id = `brush_${Date.now()}`;
      const n = list.filter((p) => String(p.areaId || "").startsWith("brush_")).length + 1;
      const base = { name: `Brushed area ${n}`, z: readPosition().z ?? 0, areaType: "free_scan", areaId: id, groupId: id };
      const painted = areaBrush.brushedArea(base, stroke.mask, options);
      if (painted) {
        const { area, absorbed } = areaBrush.absorbOverlapping(list, -1, painted, options);
        dispatch(experimentSlice.createPoint(area));
        removeAbsorbed(absorbed);
      }
    } else {
      const index = stroke.pointId ? list.findIndex((p) => p.id === stroke.pointId) : stroke.index;
      if (index >= 0) {
        const painted = areaBrush.brushedArea(list[index], stroke.mask, options);
        if (painted) {
          const { area, absorbed } = areaBrush.absorbOverlapping(list, index, painted, options);
          dispatch(experimentSlice.replacePoint({ index, newPoint: area }));
          removeAbsorbed(absorbed);
        } else dispatch(experimentSlice.removePoint(index));
      }
    }
    setBrushTick((t) => t + 1);
  };

  // The stroke's mask, translucent green (tissue) or blue (an outline).
  const drawBrushMask = (ctx) => {
    const stroke = brushRef.current;
    if (!stroke) return;
    const { mask } = stroke;
    if (!stroke.overlay) {
      const off = document.createElement("canvas");
      off.width = mask.w;
      off.height = mask.h;
      const octx = off.getContext("2d");
      const img = octx.createImageData(mask.w, mask.h);
      const [r, g, b] = stroke.tissue ? [46, 125, 50] : [30, 136, 229];
      for (let i = 0; i < mask.data.length; i++) {
        if (!mask.data[i]) continue;
        img.data[4 * i] = r;
        img.data[4 * i + 1] = g;
        img.data[4 * i + 2] = b;
        img.data[4 * i + 3] = 120;
      }
      octx.putImageData(img, 0, 0);
      stroke.overlay = off;
    }
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      stroke.overlay,
      calcPhy2Px(mask.x0),
      calcPhy2Px(mask.y0),
      calcPhy2Px(mask.w * mask.cell),
      calcPhy2Px(mask.h * mask.cell),
    );
    ctx.restore();
  };

  const drawBrushCursor = (ctx) => {
    if (wellSelectorState.mode !== Mode.BRUSH || !mouseMovePosition) return;
    const erase = Boolean(wellSelectorState.brushErase);
    ctx.save();
    ctx.beginPath();
    ctx.arc(mouseMovePosition.x, mouseMovePosition.y, calcPhy2Px(brushRadiusUm()), 0, 2 * Math.PI);
    ctx.lineWidth = 1.5 / scale;
    ctx.strokeStyle = erase ? "#424242" : MAP_COLORS.tissue;
    ctx.setLineDash(erase ? [4 / scale, 3 / scale] : []);
    ctx.stroke();
    ctx.restore();
  };

  // Tiles the run has taken (sigExperimentTileAcquired), filled.
  const drawScannedTiles = (ctx) => {
    const tiles = readScannedTiles();
    if (!tiles.length) return;
    ctx.fillStyle = MAP_COLORS.scanned;
    tiles.forEach((t) => {
      const w = t.w > 0 ? calcPhy2Px(t.w) : getRasterWidthAsPx();
      const h = t.h > 0 ? calcPhy2Px(t.h) : getRasterHeightAsPx();
      ctx.fillRect(calcPhy2Px(t.x) - w / 2, calcPhy2Px(t.y) - h / 2, w, h);
    });
  };

  // Where the shading reference is taken (set by Detect tissue), when it is on.
  const drawGlassSpot = (ctx) => {
    const pv = experimentState.parameterValue || {};
    if (!pv.flatField || pv.flatFieldX == null || pv.flatFieldY == null) return;
    const x = calcPhy2Px(pv.flatFieldX);
    const y = calcPhy2Px(pv.flatFieldY);
    const r = Math.max(getRasterWidthAsPx(), getRasterHeightAsPx()) / 2;
    ctx.strokeStyle = MAP_COLORS.glass;
    ctx.lineWidth = 1.5 / scale;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.font = `${10 / scale}px Arial`;
    ctx.fillStyle = MAP_COLORS.glass;
    fillTextUpright(ctx, "glass", x + r + 2 / scale, y + 3 / scale);
  };

  // The microscope: its field of view and a dot with a white rim at the centre,
  // the same size at any zoom. Red is used for nothing else on the map.
  const drawMicroscope = (ctx) => {
    const position = readPosition();
    if (position.x == null || position.y == null) return;
    const x = calcPhy2Px(position.x);
    const y = calcPhy2Px(position.y);
    const w = getRasterWidthAsPx();
    const h = getRasterHeightAsPx();
    ctx.strokeStyle = MAP_COLORS.microscope;
    ctx.lineWidth = 2 / scale;
    ctx.strokeRect(x - w / 2, y - h / 2, w, h);
    ctx.beginPath();
    ctx.arc(x, y, 4.5 / scale, 0, Math.PI * 2);
    ctx.fillStyle = MAP_COLORS.microscope;
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
  };

  const drawPositionTrace = (ctx) => {
    const trail = trailRef.current;
    if (trail.length < 2) return; // Need at least 2 points to draw a line
    
    ctx.strokeStyle = MAP_COLORS.trail;
    ctx.lineWidth = 1.5 / scale;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    
    ctx.beginPath();
    
    // Convert first position to pixel coordinates and move to it
    const firstPos = trail[0];
    ctx.moveTo(calcPhy2Px(firstPos.x), calcPhy2Px(firstPos.y));
    
    // Draw lines to all subsequent positions
    for (let i = 1; i < trail.length; i++) {
      const pos = trail[i];
      ctx.lineTo(calcPhy2Px(pos.x), calcPhy2Px(pos.y));
    }
    
    ctx.stroke();
  };

  //##################################################################################
  const handleWheel = (e) => {
    if (!e.ctrlKey) return; // Allow zoom only if Ctrl is pressed
    e.preventDefault();

    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();

    // Mouse position relative to the canvas
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    // Convert mouse position to canvas coordinates
    const canvasX = (mouseX - offset.x) / scale;
    const canvasY = (mouseY - offset.y) / scale;

    // Calculate the new scale
    const zoomFactor = 0.5; // Zoom sensitivity – higher = faster zoom
    const newScale = clampZoom(scale - e.deltaY * zoomFactor * 0.01);

    // Adjust the offset so the zoom centers around the mouse position
    const scaleChange = newScale / scale;

    // Correct offset adjustment to zoom around the mouse
    const newOffsetX = mouseX - canvasX * newScale;
    const newOffsetY = mouseY - canvasY * newScale;

    // Update state
    setOffset({ x: newOffsetX, y: newOffsetY });
    setScale(newScale);
  };

  //##################################################################################
  // Touch. One finger behaves like the left mouse button (press, drag,
  // release; a tap is also a click), a long press opens the context menu
  // (there is no right button), and two fingers pinch-zoom and pan the map
  // (there is no Ctrl+wheel / Ctrl+drag).
  //
  // touchend calls preventDefault, so the browser does not emulate mouse
  // events afterwards; the click is dispatched here instead, for taps only —
  // a finger dragged across the map must not drive the stage (Move mode).
  const fakeMouseEvent = (touch) => ({
    button: 0,
    clientX: touch.clientX,
    clientY: touch.clientY,
    preventDefault: () => {},
    ctrlKey: false,
    shiftKey: false,
  });

  const clearLongPress = () => {
    clearTimeout(touchRef.current.longPressTimer);
    touchRef.current.longPressTimer = null;
  };

  // A press that turns into a pinch or a long press must not leave anything
  // behind: no point drag, no area on release, no stray freehand vertex.
  const cancelSingleTouch = () => {
    const t = touchRef.current;
    clearLongPress();
    if (t.mode !== "single") return;
    setMouseDownFlag(false);
    setDragPointIndex(-1);
    if (wellSelectorState.mode == Mode.FREEHAND_DRAW && t.freehandBefore) {
      setFreehandPoints(t.freehandBefore.points);
      setFreehandClosed(t.freehandBefore.closed);
      setIsFreehandDrawing(false);
    }
  };

  const openContextMenuAt = (clientX, clientY) => {
    const bounds = canvasRef.current.getBoundingClientRect();
    const local = getLocalMousePosition({ clientX, clientY });
    setMenuPosition({ x: clientX - bounds.left, y: clientY - bounds.top });
    setMenuPositionLocal(local);
    // The menu looks for a point under the pointer; touch has no hover.
    setMouseMovePosition(local);
    setShowMenu(true);
  };

  const handleTouchStart = (e) => {
    const t = touchRef.current;
    if (e.touches.length >= 2) {
      cancelSingleTouch();
      const rect = canvasRef.current.getBoundingClientRect();
      const [a, b] = [e.touches[0], e.touches[1]];
      t.mode = "pinch";
      t.pinch = {
        distance: Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY) || 1,
        // map point under the fingers' midpoint, in unscaled canvas units
        anchor: {
          x: ((a.clientX + b.clientX) / 2 - rect.left - offset.x) / scale,
          y: ((a.clientY + b.clientY) / 2 - rect.top - offset.y) / scale,
        },
        scale,
      };
      return;
    }
    if (e.touches.length !== 1 || t.mode === "pinch") return;
    if (showMenu) {
      // A tap next to the open menu only closes it.
      setShowMenu(false);
      t.mode = "ignore";
      return;
    }
    const touch = e.touches[0];
    t.mode = "single";
    t.start = { x: touch.clientX, y: touch.clientY };
    t.moved = false;
    t.freehandBefore = { points: freehandPoints, closed: freehandClosed };
    handleMouseDown(fakeMouseEvent(touch));
    clearLongPress();
    t.longPressTimer = setTimeout(() => {
      t.longPressTimer = null;
      if (t.mode !== "single" || t.moved) return;
      cancelSingleTouch();
      t.mode = "menu";
      openContextMenuAt(touch.clientX, touch.clientY);
    }, LONG_PRESS_MS);
  };

  const handleTouchMove = (e) => {
    const t = touchRef.current;
    if (t.mode === "pinch") {
      if (e.touches.length < 2) return;
      const rect = canvasRef.current.getBoundingClientRect();
      const [a, b] = [e.touches[0], e.touches[1]];
      const distance = Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY) || 1;
      const newScale = clampZoom((t.pinch.scale * distance) / t.pinch.distance);
      const midX = (a.clientX + b.clientX) / 2 - rect.left;
      const midY = (a.clientY + b.clientY) / 2 - rect.top;
      setScale(newScale);
      setOffset({
        x: midX - t.pinch.anchor.x * newScale,
        y: midY - t.pinch.anchor.y * newScale,
      });
      return;
    }
    if (t.mode !== "single" || e.touches.length !== 1) return;
    const touch = e.touches[0];
    if (
      !t.moved &&
      Math.hypot(touch.clientX - t.start.x, touch.clientY - t.start.y) > TAP_SLOP_PX
    ) {
      t.moved = true;
      clearLongPress();
    }
    handleMouseMove(fakeMouseEvent(touch));
  };

  const handleTouchEnd = (e) => {
    e.preventDefault(); // no emulated mousedown/mouseup/click afterwards
    const t = touchRef.current;
    clearLongPress();
    if (e.touches.length > 0) return; // wait until every finger is up
    const mode = t.mode;
    t.mode = null;
    if (mode !== "single") return;
    const fake = fakeMouseEvent(e.changedTouches[0]);
    handleMouseUp(fake);
    if (!t.moved) handleClick(fake);
  };

  const handleTouchCancel = () => {
    cancelSingleTouch();
    touchRef.current.mode = null;
  };

  // Zoom buttons (touch has no Ctrl+wheel): zoom around the canvas centre.
  const zoomBy = (factor) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const newScale = clampZoom(scale * factor);
    setScale(newScale);
    setOffset({
      x: cx - ((cx - offset.x) / scale) * newScale,
      y: cy - ((cy - offset.y) / scale) * newScale,
    });
  };

  //##################################################################################
  const handleMouseDown = (e) => {
    console.log("handleMouseDown");

    //filter only left mouse
    if (e.button != 0) return;

    //drag mouse down
    //const canvasRect = canvasRef.current.getBoundingClientRect();
    const newMousePosition = getLocalMousePosition(e);
    setMouseDownPosition(newMousePosition);
    // A finger has no hover, so the last move position is stale on touch.
    setMouseMovePosition(newMousePosition);

    // Ctrl+drag pans the map. Not a press of the active tool: with the flag
    // set, releasing a pan in the Area or Well tool added an area or wells.
    if (e.ctrlKey) {
      setIsCanvasDragging(true);
      dragCanvasStart.current = {
        x: e.clientX - offset.x,
        y: e.clientY - offset.y,
      };
      return;
    }
    setMouseDownFlag(true);

    if (wellSelectorState.mode === Mode.BRUSH) {
      startBrushStroke(calcPxPoint2PhyPoint(newMousePosition), e.altKey);
      return;
    }

    //handle mode
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      //for each point
      experimentState.pointList.forEach((itPoint, index) => {
        //check if the press is on the point
        if (
          wsUtils.isPointInsideRect(
            newMousePosition,
            calcPhyPoint2PxPoint(itPoint),
            getRasterWidthAsPx(),
            getRasterHeightAsPx()
          )
        ) {
          console.log("setDragPointIndex");
          //start drag
          setDragPointIndex(index);
          return;
        }
      });
    }

    // Freehand: a press APPENDS a vertex to the polygon being built. Dragging
    // still traces a continuous outline (handleMouseMove); releasing without
    // having dragged leaves the vertex in place, so a boundary can be built one
    // tap at a time. Every press used to discard the polygon so far, which is
    // why tracing round a slide meant one unbroken drag or nothing.
    if (wellSelectorState.mode == Mode.FREEHAND_DRAW) {
      const phy = calcPxPoint2PhyPoint(newMousePosition);
      setFreehandPoints((prev) => (freehandClosed ? [phy] : [...prev, phy]));
      setIsFreehandDrawing(true);
      setFreehandClosed(false);
      freehandDragRef.current = false;
    }
  };

  //##################################################################################
  const handleMouseMove = (e) => {
    //console.log("handleMouseMove");
    //handle mouse move
    const newMousePosition = getLocalMousePosition(e);
    const canvasRect = canvasRef.current.getBoundingClientRect();
    setMouseMovePosition(newMousePosition);
    //dispatch(positionSlice.setPosition({ ...newMousePosition, z: 0 }));

    if (brushRef.current) continueBrushStroke(calcPxPoint2PhyPoint(newMousePosition));

    //handle mode
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      if (mouseDownFlag && dragPointIndex != -1) {
        //copy and update point
        let newPoint = { ...experimentState.pointList[dragPointIndex] };
        newPoint.x = calcPx2Phy(newMousePosition.x);
        newPoint.y = calcPx2Phy(newMousePosition.y);
        //save point in redux
        dispatch(
          experimentSlice.replacePoint({
            index: dragPointIndex,
            newPoint: newPoint,
          })
        );
      }
    }

    // Freehand drawing: append a vertex when the cursor moved far enough
    if (
      wellSelectorState.mode == Mode.FREEHAND_DRAW &&
      isFreehandDrawing &&
      mouseDownFlag
    ) {
      const phy = calcPxPoint2PhyPoint(newMousePosition);
      const last = freehandPoints[freehandPoints.length - 1];
      if (!last) {
        setFreehandPoints([phy]);
      } else {
        const dx = phy.x - last.x;
        const dy = phy.y - last.y;
        if (Math.hypot(dx, dy) >= FREEHAND_MIN_STEP_UM) {
          freehandDragRef.current = true;
          setFreehandPoints([...freehandPoints, phy]);
        }
      }
    }

    //handle offset
    if (!isCanvasDragging) return;
    setOffset({
      x: e.clientX - dragCanvasStart.current.x,
      y: e.clientY - dragCanvasStart.current.y,
    });
  };

  //##################################################################################
  const handleMouseUp = (e) => {
    if (brushRef.current) finishBrushStroke();

    //handle mode single select
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      setDragPointIndex(-1);
    }

    // Freehand: a drag closes the polygon on release, exactly as before. A
    // click (no movement) leaves it open so the next click adds another vertex;
    // "Close region" finishes it.
    if (wellSelectorState.mode == Mode.FREEHAND_DRAW && isFreehandDrawing) {
      setIsFreehandDrawing(false);
      if (freehandDragRef.current && freehandPoints.length >= 3) {
        setFreehandClosed(true);
      }
    }

    //handle mode cup select
    if (wellSelectorState.mode == Mode.CUP_SELECT) {
      //check mouse
      if (mouseDownFlag) {
        //check selected wells
        experimentState.wellLayout.wells.forEach((well) => {
          //create point if it is selected
          if (
            isWellInsideSelection(well, mouseDownPosition, mouseMovePosition)
          ) {
            // The well's centre, a grid of fields around it or the whole well
            // (Well tool options); a slide is imaged as its rectangle.
            dispatch(
              experimentSlice.createPoint(
                wellPoint(well, {
                  mode: wellSelectorState.wellScanMode || "whole",
                  grid: wellSelectorState.wellGridFields || 2,
                  z: readPosition().z ?? 0,
                  condition: wellSelectorState.wellCondition || "",
                  loadName: experimentState.wellLayout?.labwareLoadName,
                  cupShape: wellSelectorState.cupSelectShape,
                  coverage: wellSelectorState.wellCoverage ?? 100,
                })
              )
            );
          }
        });
      }
    }

    //handle mode area select
    if (wellSelectorState.mode == Mode.AREA_SELECT) {
      //check mouse
      if (mouseDownFlag) {
        //mode
        if (e.shiftKey) {
          // Use area select overlap settings from wellSelectorState
          const areaOverlap = wellSelectorState.areaSelectOverlap || 0;
          
          // Define the square's position and size
          const squareWidthPx =
            getRasterWidthAsPx() * (1 - areaOverlap);
          const squareHeightPx =
            getRasterHeightAsPx() * (1 - areaOverlap);

          //generate points in rect
          const pointsInRectList = wsUtils.generateCenterPointsInRect(
            mouseDownPosition,
            mouseMovePosition,
            squareWidthPx,
            squareHeightPx
          );

          // create points
          pointsInRectList.forEach((point) => {
            let shiftedPoint = point; //
            shiftedPoint.x += getRasterWidthAsPx() / 2;
            shiftedPoint.y += getRasterHeightAsPx() / 2;
            //createNewPoint(calcPxPoint2PhyPoint(shiftedPoint));
            dispatch(
              experimentSlice.createPoint({
                ...calcPxPoint2PhyPoint(shiftedPoint),
                z: readPosition().z ?? 0,
              })
            );
          });
        } else {
          //calc center rect
          const centerPointPx = wsUtils.calcCenterPoint(
            mouseDownPosition,
            mouseMovePosition
          );

          //create the point
          const centerPointPhy = calcPxPoint2PhyPoint(centerPointPx);
          const mouseDownPositionPhy = calcPxPoint2PhyPoint(mouseDownPosition);
          const mouseMovePositionPhy = calcPxPoint2PhyPoint(mouseMovePosition);

          //calc area
          const leftEdge = Math.min(
            mouseDownPositionPhy.x,
            mouseMovePositionPhy.x
          );
          const rightEdge = Math.max(
            mouseDownPositionPhy.x,
            mouseMovePositionPhy.x
          );
          const topEdge = Math.min(
            mouseDownPositionPhy.y,
            mouseMovePositionPhy.y
          );
          const bottomEdge = Math.max(
            mouseDownPositionPhy.y,
            mouseMovePositionPhy.y
          );

          const xMinus = Math.round(centerPointPhy.x - leftEdge); //Note: round value
          const xPlus = Math.round(rightEdge - centerPointPhy.x);
          const yMinus = Math.round(centerPointPhy.y - topEdge);
          const yPlus = Math.round(bottomEdge - centerPointPhy.y);

          //create point
          dispatch(
            experimentSlice.createPoint({
              x: centerPointPhy.x,
              y: centerPointPhy.y,
              z: readPosition().z ?? 0,
              shape: Shape.RECTANGLE,
              rectPlusX: xPlus,
              rectMinusX: xMinus,
              rectPlusY: yPlus,
              rectMinusY: yMinus,
            })
          );
        }
      }
    }

    if (wellSelectorState.mode === Mode.AREA_SELECT && mouseDownFlag) {
      // Bounding-Box in Redux ablegen
      dispatch(
        wellSelectorSlice.setSavedBoundingBox({
          fromPos: mouseDownPosition,
          toPos: mouseMovePosition,
        })
      );
    }

    //set flags
    setMouseDownFlag(false);
    setIsCanvasDragging(false);
  };

  //##################################################################################
  const handleClick = (e) => {
    const localPos = getLocalMousePosition(e);
    console.log(`handleClick: X: ${localPos.x}, Y: ${localPos.y}`);

    //avoid strg
    if (e.ctrlKey) return;

    // Add a manual focus-map point at the clicked XY (uses the current stage Z).
    // Triggered either by the "Place points on map" toggle in the Manual Focus
    // Points menu (manualPlacementActive), or as a Shift+Click shortcut while
    // focus mapping is enabled.
    const focusPlacementArmed =
      focusMapState?.manualPlacementActive ||
      (e.shiftKey && focusMapState?.config?.enabled);
    if (focusPlacementArmed) {
      const phyPos = calcPxPoint2PhyPoint(localPos);
      // Z is intentionally left null for map-placed points: a single stage Z is
      // meaningless across the map. Z is filled in by autofocus during the
      // "Measure Z & Fit" step (or the per-row autofocus icon) before the run.
      dispatch(
        focusMapSlice.addManualPoint({
          x: phyPos.x,
          y: phyPos.y,
          z: null,
        })
      );
      console.log(`Added focus map manual point: X=${phyPos.x}, Y=${phyPos.y}, Z=auto`);
      return;
    }

    //handle mode
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      // A clean click adds a new point; a drag (repositioning an existing point)
      // must not create a spurious second point. Distinguish the two by checking
      // how far the pointer moved since mouseDown.
      const dx = localPos.x - mouseDownPosition.x;
      const dy = localPos.y - mouseDownPosition.y;
      if (Math.hypot(dx, dy) < 5) {
        // Skip if the click landed on an existing point (user was repositioning it).
        const clickedOnExisting = experimentState.pointList.some((itPoint) =>
          wsUtils.isPointInsideRect(
            localPos,
            calcPhyPoint2PxPoint(itPoint),
            getRasterWidthAsPx(),
            getRasterHeightAsPx()
          )
        );
        if (!clickedOnExisting) {
          dispatch(
            experimentSlice.createPoint({
              ...calcPxPoint2PhyPoint(localPos),
              z: readPosition().z ?? 0,
            })
          );
        }
      }
      return;
    }

    if (wellSelectorState.mode == Mode.MOVE_CAMERA) {
      const xySpeed = wellSelectorState.moveCameraSpeedXY ?? 20000;
      // Move the camera with ONE coordinated XY command — the previous pair of
      // fire-and-forget single-axis requests arrived in an undefined order and
      // made the stage dog-leg/stutter across the plate.
      apiPositionerControllerMovePositionerXYZ({
        x: calcPx2Phy(localPos.x),
        y: calcPx2Phy(localPos.y),
        isAbsolute: true,
        speed: xySpeed,
      })
        .then((positionerResponse) => {
          console.log("apiMovePositionerXYZ", positionerResponse);
        })
        .catch((error) => {
          console.error("apiMovePositionerXYZ", "Error moving position:", error);
        });

      //save target
      dispatch(
        wellSelectorSlice.setCameraTargetPosition(
          calcPxPoint2PhyPoint(localPos)
        )
      );
    }

    //hide context menu
    if (showMenu) {
      setShowMenu(false);
      return;
    }
  };

  //##################################################################################
  const handleContextMenu = (event) => {
    //prevent default right click
    event.preventDefault();
    //prevent menu on ctrl
    if (event.ctrlKey) return;
    // Some touchscreens also fire contextmenu on a long press; treat it like
    // our own long-press timer so the press leaves nothing behind.
    if (touchRef.current.mode === "single") {
      cancelSingleTouch();
      touchRef.current.mode = "menu";
    }
    openContextMenuAt(event.clientX, event.clientY);
  };

  //##################################################################################
  const handleKeyDown = (event) => {
    console.log("handleKeyDown", event.ctrlKey);
    setIsCtrlKeyPressed(event.ctrlKey);
    setIsShiftKeyPressed(event.shiftKey);

    //TODO for test RM ME------------
    if (event.key === "+") {
      console.log("Plus key pressed", objectiveState);
      dispatch(objectiveSlice.setFovX(objectiveState.fovX * 1.1));
      dispatch(objectiveSlice.setFovY(objectiveState.fovY * 1.1));
    }

    if (event.key === "-") {
      console.log("Minus key pressed", objectiveState);
      dispatch(objectiveSlice.setFovX(objectiveState.fovX * 0.9));
      dispatch(objectiveSlice.setFovY(objectiveState.fovY * 0.9));
    }

    if (event.key === "*") {
      console.log("Mul key pressed", objectiveState);
      dispatch(objectiveSlice.setFovX(2500));
      dispatch(objectiveSlice.setFovY(1000));
    }

    if (event.key === "/") {
      console.log(objectiveState.fovX);
      console.log(objectiveState.fovY);
    }

    //TODO for test RM ME------------
  };

  //##################################################################################
  const handleKeyUp = (event) => {
    console.log("handleKeyDown", event.ctrlKey);
    setIsCtrlKeyPressed(event.ctrlKey);
    setIsShiftKeyPressed(event.shiftKey);
  };

  //##################################################################################
  const getLocalMousePosition = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect(); // Get canvas position in the viewport

    // Mouse position relative to the canvas
    const canvasX = e.clientX - rect.left;
    const canvasY = e.clientY - rect.top;

    // Convert global canvas position to local canvas coordinates considering scale and offset
    const localX = (canvasX - offset.x) / scale;
    const localY = (canvasY - offset.y) / scale;

    // ...and back from the turned drawing to stage µm order
    return turnCanvasPoint({ x: localX, y: localY }, canvas.width, canvas.height, mapTurnDeg);
  };

  //##################################################################################
  const getCursorStyle = () => {
    //handle canvas drag
    if (isCtrlKeyPressed) {
      return isCanvasDragging ? "grabbing" : "grab";
    }

    //handle single select
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      if (dragPointIndex != -1) {
        return "grabbing";
      }
    }

    // The brush ring is drawn on the map; the cross marks its centre.
    if (wellSelectorState.mode === Mode.BRUSH) return "crosshair";

    //default
    return "default";
  };

  //##################################################################################
  const createContextMenuActionList = () => {
    //create list
    let actionList = [];
    //handle mode
    if (wellSelectorState.mode == Mode.SINGLE_SELECT) {
      //search points below mouse
      let pointIndex = -1;
      experimentState.pointList.forEach((itPoint, index) => {
        if (
          wsUtils.isPointInsideRect(
            mouseMovePosition,
            calcPhyPoint2PxPoint(itPoint),
            getRasterWidthAsPx(),
            getRasterHeightAsPx()
          )
        ) {
          pointIndex = index;
        }
      });

      // build action list
      if (pointIndex != -1) {
        actionList.push({
          label: t("Remove Point"),
          action: () => (
            dispatch(experimentSlice.removePoint(pointIndex)),
            setShowMenu(false)
          ),
        });
      } else {
        actionList.push({
          label: t("Create Point"),
          action: () => (
            //createNewPoint(calcPxPoint2PhyPoint(menuPositionLocal)),
            dispatch(
              experimentSlice.createPoint({
                ...calcPxPoint2PhyPoint(menuPositionLocal),
                z: readPosition().z ?? 0,
              })
            ),
            setShowMenu(false)
          ),
        });
      }
    }

    // "We are here". On a plate it places the plate: the clicked well is
    // centred under the objective now (the sample's frame; the stage keeps its
    // coordinates). On a holder it shifts the stage coordinates (the stage
    // offset), after a confirmation, since every stored position moves with it.
    const clickedPhysicalPosition = calcPxPoint2PhyPoint(menuPositionLocal);
    const plateName = experimentState.wellLayout?.labwareLoadName;
    if (plateName) {
      const well = wsUtils.findWellsAtPosition(clickedPhysicalPosition, experimentState.wellLayout)[0];
      const wellId = well?.id || well?.name;
      if (wellId) {
        actionList.push({
          label: t("{wellId} is centred now: place the plate", { wellId }),
          action: async () => {
            setShowMenu(false);
            try {
              const pos = Object.values((await apiPositionerControllerGetPositions()) || {})[0] || {};
              await apiExperimentControllerSetPlatePlacement({
                load_name: plateName,
                wells: { [wellId]: [Number(pos.X), Number(pos.Y)] },
              });
              const data = await apiExperimentControllerGetPlateLayout(plateName);
              dispatch(experimentSlice.setWellLayout(plateLayoutToWellLayout(data)));
            } catch (e) {
              console.error("Place plate", e);
            }
          },
        });
      }
    } else {
      actionList.push({
        label: t("We are here (shift stage coordinates)"),
        action: () => {
          setCalibError("");
          setCalibConfirm({
            x: clickedPhysicalPosition.x,
            y: clickedPhysicalPosition.y,
          });
          setShowMenu(false);
        },
      });
    }

    //return list
    return actionList;
  };

  //##################################################################################
  return (
    <div
      ref={parentRef}
      style={{
        position: "relative",
        overflow: "hidden",
        //background: "black",
        //width: "100%",
        //height: "100%"
      }}
    >
      {/* canvas */}
      <canvas
        ref={canvasRef}
        tabIndex="0" // Make it focusable for key down event and canvas focus
        onWheel={handleWheel} // Zoom only with Ctrl
        onMouseDown={handleMouseDown} // Start dragging
        onMouseMove={handleMouseMove} // Handle dragging movement
        onMouseUp={handleMouseUp} // Stop dragging
        onMouseLeave={handleMouseUp} // Stop dragging if mouse leaves canvas
        onTouchStart={handleTouchStart} // tap / drag / long press / pinch
        onTouchMove={handleTouchMove}
        onTouchEnd={handleTouchEnd}
        onTouchCancel={handleTouchCancel}
        onClick={handleClick} // Log local position on click
        onKeyDown={handleKeyDown}
        onKeyUp={handleKeyUp}
        onContextMenu={handleContextMenu}
        style={{
          //border: "1px solid white", //Note: dont set border size because it leads to canvas grow (canvas.parentElement.clientWidth)
          width: "100%", // Canvas width will adjust to the parent's width
          height: "100%", // Canvas height will adjust to the parent's height
          cursor: getCursorStyle(),
          display: "block",
          touchAction: "none", // Prevent default touch behaviors like scrolling
        }}
      />
      {/* canvas end */}

      {/* zoom controls — the only way to zoom without Ctrl+wheel or a pinch */}
      <Paper
        elevation={3}
        sx={{
          position: "absolute",
          top: 8,
          right: 8,
          zIndex: 4,
          display: "flex",
          flexDirection: "column",
          borderRadius: 2,
          opacity: 0.92,
        }}
      >
        <IconButton aria-label={t("Zoom in")} onClick={() => zoomBy(1.4)} disabled={scale >= ZOOM_MAX}>
          <ZoomInIcon />
        </IconButton>
        <IconButton aria-label={t("Zoom out")} onClick={() => zoomBy(1 / 1.4)} disabled={scale <= ZOOM_MIN}>
          <ZoomOutIcon />
        </IconButton>
        <IconButton
          aria-label={t("Reset view")}
          onClick={() => {
            setScale(1);
            setOffset({ x: 0, y: 0 });
          }}
        >
          <FitScreenIcon />
        </IconButton>
      </Paper>

      {/* context menu (right-click or long press) */}
      {showMenu && (
        <Paper
          elevation={8}
          sx={{
            position: "absolute",
            top: Math.max(
              0,
              Math.min(menuPosition.y, (parentRef.current?.clientHeight || 0) - 170),
            ),
            left: Math.max(
              0,
              Math.min(menuPosition.x, (parentRef.current?.clientWidth || 0) - 250),
            ),
            zIndex: 5,
            display: "flex",
            flexDirection: "column",
            minWidth: 240,
            py: 0.5,
          }}
        >
          {createContextMenuActionList().map((action, index) => (
            <Button
              key={index}
              onClick={action.action}
              sx={{ justifyContent: "flex-start", px: 2, minHeight: 44, textTransform: "none" }}
            >
              {action.label}
            </Button>
          ))}
          <Button
            onClick={() => setShowMenu(false)}
            sx={{
              justifyContent: "flex-start",
              px: 2,
              minHeight: 44,
              textTransform: "none",
              color: "text.secondary",
            }}
          >
            {t("Cancel")}
          </Button>
        </Paper>
      )}
      {/* context menu end */}

      {/* "We are here" confirmation dialog */}
      <Dialog
        open={!!calibConfirm}
        onClose={() => !calibBusy && setCalibConfirm(null)}
      >
        <DialogTitle>{t("Overwrite stored stage offset?")}</DialogTitle>
        <DialogContent>
          <DialogContentText>
            {t("About to record the current physical stage position as the layout coordinate ({x}, {y}) um. After this the stage will report exactly that coordinate at this physical place. The previously persisted offset will be overwritten, and every position stored in stage coordinates (saved points, plate placements, focus maps) then names another place. The travel limits, the loading and the transport position are kept in motor positions and stay. On a FRAME the calibration wizard measures this offset.", { x: calibConfirm ? calibConfirm.x.toFixed(1) : "?", y: calibConfirm ? calibConfirm.y.toFixed(1) : "?" })}
          </DialogContentText>
          {calibError && (
            <DialogContentText sx={{ color: "error.main", mt: 1 }}>
              {calibError}
            </DialogContentText>
          )}
        </DialogContent>
        <DialogActions>
          <Button
            onClick={() => setCalibConfirm(null)}
            disabled={calibBusy}
          >
            {t("Cancel")}
          </Button>
          <Button
            onClick={async () => {
              if (!calibConfirm) return;
              setCalibBusy(true);
              setCalibError("");
              try {
                // Snapshot raw device positions atomically before writing.
                const dxRaw = await apiPositionerControllerGetDevicePositionAxis({ axis: "X" });
                const dyRaw = await apiPositionerControllerGetDevicePositionAxis({ axis: "Y" });
                const currentDeviceX = Number(dxRaw);
                const currentDeviceY = Number(dyRaw);
                await apiPositionerControllerSetStageOffsetAxis({
                  axis: "X",
                  knownPosition: calibConfirm.x,
                  currentDevicePosition: null,
                });
                await apiPositionerControllerSetStageOffsetAxis({
                  axis: "Y",
                  knownPosition: calibConfirm.y,
                  currentDevicePosition: null,
                });
                setCalibConfirm(null);
              } catch (e) {
                setCalibError(t("Failed: {message}", { message: e.message || e }));
              } finally {
                setCalibBusy(false);
              }
            }}
            variant="contained"
            color="success"
            disabled={calibBusy}
          >
            {calibBusy ? t("Storing…") : t("Confirm & store")}
          </Button>
        </DialogActions>
      </Dialog>
    </div>
  );
});

//##################################################################################

export default WellSelectorCanvas;
