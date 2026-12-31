import React, { useState, useRef, useEffect, useMemo, useCallback } from "react";
import { useDispatch, useSelector } from "react-redux";

import WellSelectorCanvas, { Mode, MAP_COLORS } from "./WellSelectorCanvas.js";

import * as wsUtils from "./WellSelectorUtils.js";

import InfoPopup from "./InfoPopup.js";

import * as wellSelectorSlice from "../state/slices/WellSelectorSlice.js";
import * as experimentSlice from "../state/slices/ExperimentSlice.js";
import useReadPosition from "../hooks/useReadPosition";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";
import * as objectiveSlice from "../state/slices/ObjectiveSlice.js";
import * as stageMapSlice from "../state/slices/StageMapSlice.js";
import * as focusMapSlice from "../state/slices/FocusMapSlice.js";
import * as experimentStateSlice from "../state/slices/ExperimentStateSlice.js";
import { getParameterRangeState } from "../state/slices/ParameterRangeSlice";
import apiGetOverviewOverlayData from "../backendapi/apiGetOverviewOverlayData.js";
import { apiStageMapGetTiles } from "../backendapi/apiStageMapController.js";

import fetchObjectiveControllerGetStatus from "../middleware/fetchObjectiveControllerGetStatus.js";
import apiExperimentControllerGetLabwareList from "../backendapi/apiExperimentControllerGetLabwareList.js";
import apiExperimentControllerGetPlateLayout from "../backendapi/apiExperimentControllerGetPlateLayout.js";
import apiExperimentControllerGetPlateMapRotation from "../backendapi/apiExperimentControllerGetPlateMapRotation.js";
import apiExperimentControllerSetPlateMapRotation from "../backendapi/apiExperimentControllerSetPlateMapRotation.js";
import apiExperimentControllerGetPlateWells from "../backendapi/apiExperimentControllerGetPlateWells.js";
import PlatePlacementBar from "./PlatePlacementBar.js";
import {
  LABWARE_PREFIX,
  isLabwareLayout,
  layoutPickerValue,
  plateLayoutToWellLayout,
  wellPoint,
  coverageScale,
} from "./plateLayout.js";
import StrobeSettingsButton from "../components/StrobeSettingsButton.jsx";
import PrescanProblem from "../components/PrescanProblem.jsx";
import FindSampleButton from "../components/FindSampleButton.jsx";
import TrayOverviewButton from "./TrayOverviewButton.js";
import useDeviceProfile from "../hooks/useDeviceProfile";

import {
  Button,
  Typography,
  Box,
  TextField,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  ListSubheader,
  Checkbox,
  Menu,
  Divider,
  ToggleButton,
  ToggleButtonGroup,
  Tooltip as MuiTooltip,
  InputAdornment,
  IconButton,
} from "@mui/material";
import PlaceIcon from "@mui/icons-material/Place";
import HighlightAltIcon from "@mui/icons-material/HighlightAlt";
import RadioButtonCheckedIcon from "@mui/icons-material/RadioButtonChecked";
import GestureIcon from "@mui/icons-material/Gesture";
import PanToolIcon from "@mui/icons-material/PanTool";
import BrushIcon from "@mui/icons-material/Brush";
import ScatterPlotIcon from "@mui/icons-material/ScatterPlot";
import AddLocationIcon from "@mui/icons-material/AddLocation";
import BlurLinearIcon from "@mui/icons-material/BlurLinear";
import BiotechIcon from "@mui/icons-material/Biotech";
import LayersIcon from "@mui/icons-material/Layers";
import MoreVertIcon from "@mui/icons-material/MoreVert";
import {
  apiStageMapClear,
  apiStageMapDetectTissue,
  apiStageMapGetParams,
  apiStageMapSetParams,
  apiStageMapStartPrescan,
  apiStageMapStopPrescan,
} from "../backendapi/apiStageMapController";
import { slideSlots, tissueAreaPoints, replacedByTissue } from "./tissueAreas.js";
import * as areaBrush from "./areaBrush.js";
import { scannedPoints } from "./CoordinateCalculator.js";
import {
  objectiveChoices,
  lowestMagnificationSlot,
  slotFieldOfView,
  prescanLight,
} from "./prescanSettings.js";
import { useT } from "../i18n";

// The tool buttons wrap into several rows and some tips are long, so a tip
// must not pop up while the pointer merely crosses a button, must close as soon
// as it leaves (not hover-trap over the next row), and must stay narrow.
const Tooltip = (props) => (
  <MuiTooltip
    enterDelay={700}
    enterNextDelay={700}
    disableInteractive
    slotProps={{ tooltip: { sx: { maxWidth: 260 } } }}
    {...props}
  />
);

//##################################################################################
// What each mark on the plate map means (colours from MAP_COLORS).
const LEGEND = [
  { label: "Microscope", sx: { width: 9, height: 9, borderRadius: "50%", bgcolor: MAP_COLORS.microscope } },
  { label: "Scan area", sx: { width: 14, height: 9, border: `1.5px dashed ${MAP_COLORS.scanArea}` } },
  { label: "Tile", sx: { width: 12, height: 9, border: `1px solid ${MAP_COLORS.tile}` } },
  { label: "Scanned", sx: { width: 12, height: 9, bgcolor: MAP_COLORS.scanned } },
  { label: "Tissue", sx: { width: 14, height: 9, bgcolor: MAP_COLORS.tissueFill, border: `1.5px solid ${MAP_COLORS.tissue}` } },
  { label: "Focus point", text: "×" },
  { label: "Glass", sx: { width: 9, height: 9, borderRadius: "50%", border: `1.5px solid ${MAP_COLORS.glass}` } },
];

const PlateMapLegend = () => {
  const t = useT();
  return (
    <Box
      sx={{ display: "flex", flexWrap: "wrap", gap: 1.5, mt: 0.5, alignItems: "center" }}
      aria-label={t("Plate map legend")}
    >
      {LEGEND.map((item) => (
        <Box key={item.label} sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
          {item.text ? (
            <Typography variant="caption" sx={{ fontWeight: 700, lineHeight: 1 }}>
              {item.text}
            </Typography>
          ) : (
            <Box component="span" sx={{ flexShrink: 0, ...item.sx }} />
          )}
          <Typography variant="caption" color="text.secondary">
            {t(item.label)}
          </Typography>
        </Box>
      ))}
    </Box>
  );
};

const WellSelectorComponent = () => {
  const t = useT();
  // Plates and slides the backend knows (labware), listed in the layout picker
  const [labwareList, setLabwareList] = useState([]);
  // Typed wells for the Well tool ("A1:P24, C, 12")
  const [wellPattern, setWellPattern] = useState("");

  // Anchor of the "Layers" menu (what the map draws)
  const [layersAnchor, setLayersAnchor] = useState(null);

  //child ref
  const childRef = useRef(); //canvas
  const infoPopupRef = useRef();

  //redux dispatcher
  const dispatch = useDispatch();
  const { touchUI } = useDeviceProfile();

  // Access global Redux state
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const readPosition = useReadPosition();
  const overviewRegState = useSelector(
    overviewRegSlice.getOverviewRegistrationState,
  );
  const stageMapState = useSelector(stageMapSlice.getStageMapState);
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const parameterRange = useSelector(getParameterRangeState);
  const hasScannedTiles = useSelector(
    (state) => (experimentStateSlice.getExperimentState(state)?.scannedTiles || []).length > 0,
  );

  // The backend says whether a prescan is running (status over the socket);
  // the local flag only bridges the click until that first status arrives.
  // Keeping this purely local is why the button used to stay on "Stop" for
  // ever after a prescan finished on its own.
  const [prescanPending, setPrescanPending] = useState(false);
  const prescanRunning =
    Boolean(stageMapState?.status?.prescanRunning) || prescanPending;
  useEffect(() => {
    if (stageMapState?.status?.prescanRunning !== undefined) setPrescanPending(false);
  }, [stageMapState?.status?.prescanRunning]);

  // A finished prescan lines the overview up with itself (backend); show the
  // overview where it lies now.
  const prescanWasRunning = useRef(false);
  useEffect(() => {
    const running = Boolean(stageMapState?.status?.prescanRunning);
    if (prescanWasRunning.current && !running && overviewRegState.overlayEnabled) {
      apiGetOverviewOverlayData(overviewRegState.cameraName || "", overviewRegState.layoutName || "Heidstar 4x Histosample")
        .then((data) => dispatch(overviewRegSlice.setOverlayData(data)))
        .catch(() => {});
    }
    prescanWasRunning.current = running;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stageMapState?.status?.prescanRunning]);

  // Strobed prescan: one firmware-timed LED flash per frame. Same setting as
  // "Strobed sweep" in the stage map settings; read once so both agree.
  const [prescanStrobe, setPrescanStrobe] = useState(false);
  const [prescanOptionsAnchor, setPrescanOptionsAnchor] = useState(null);
  // Objective the prescan sweeps with; null = the lowest magnification.
  const [prescanSlotChoice, setPrescanSlotChoice] = useState(null);
  useEffect(() => {
    apiStageMapGetParams()
      .then((p) => setPrescanStrobe(Boolean(p?.prescanStrobe)))
      .catch(() => {});
  }, []);

  // Toggle the Overview camera overlay (stitched overview image) on the plate
  // map; lazily fetch the overlay data the first time it is switched on.
  const handleToggleOverviewOverlay = async () => {
    const next = !overviewRegState.overlayEnabled;
    dispatch(overviewRegSlice.setOverlayEnabled(next));
    const slides = overviewRegState.overlayData?.slides;
    if (next && (!slides || Object.keys(slides).length === 0)) {
      try {
        const cam = overviewRegState.cameraName || "";
        const layout = overviewRegState.layoutName || "Heidstar 4x Histosample";
        const data = await apiGetOverviewOverlayData(cam, layout);
        dispatch(overviewRegSlice.setOverlayData(data));
      } catch (e) {
        // best-effort; the Overview tab can load/refresh the overlay explicitly
      }
    }
  };

  // Toggle drawing of collected stage-map scan tiles (e.g. a 4x overview
  // tilescan) on the plate map; lazily fetch the tiles from the backend the
  // first time it is switched on (e.g. after a page reload).
  const handleToggleStageMapOverlay = async () => {
    const next = !stageMapState.showOnWellplate;
    dispatch(stageMapSlice.setShowOnWellplate(next));
    if (next && (stageMapState.tiles || []).length === 0) {
      try {
        const data = await apiStageMapGetTiles(0, true);
        if (Array.isArray(data?.tiles) && data.tiles.length > 0) {
          dispatch(stageMapSlice.setTiles(data.tiles));
        } else if (infoPopupRef.current) {
          infoPopupRef.current.showMessage(
            t("No stage map tiles collected yet — record a scan in the Stage Map app first."),
          );
        }
      } catch (e) {
        // best-effort; the Stage Map app can collect/reload tiles explicitly
      }
    }
  };

  // Opening the wellplate view should refresh the objective state so the
  // current pixel size / FOV (which drives tiling, overlap and freehand step
  // sizes) is applied. The tab bar mounts this component fresh on open, so a
  // mount effect is enough.
  useEffect(() => {
    fetchObjectiveControllerGetStatus(dispatch);
  }, [dispatch]);

  // A freehand region keeps its polygon, so when the objective changes (new
  // FOV) or the area overlap is edited, re-tile it on the new pitch. Without
  // this the positions computed for a 4x field stay frozen when scanning at
  // 20x — a sparse grid with gaps between the fields.
  const fovXForTiling = objectiveState?.fovX || 0;
  const fovYForTiling = objectiveState?.fovY || 0;
  const overlapForTiling = wellSelectorState.areaSelectOverlap || 0;
  useEffect(() => {
    if (fovXForTiling <= 0 || fovYForTiling <= 0) return;
    const field = { fovX: fovXForTiling, fovY: fovYForTiling, overlap: overlapForTiling };
    experimentState.pointList.forEach((point, index) => {
      // Tissue areas regrow their scan outline for this field (the margin
      // depends on the tile step); the result remembers the field it is for.
      if (areaBrush.isTissueArea(point)) {
        const grown = areaBrush.tissueScanArea(point, field);
        if (grown !== point) dispatch(experimentSlice.replacePoint({ index, newPoint: grown }));
        return;
      }
      if (!Array.isArray(point.polygon) || point.polygon.length < 3) return;
      const positions = wsUtils.regionScanPositions(
        point,
        fovXForTiling,
        fovYForTiling,
        overlapForTiling,
      );
      if (positions.length === 0) return;
      const current = point.neighborPointList || [];
      const unchanged =
        current.length === positions.length &&
        current.every(
          (n, i) =>
            Math.abs(n.x - positions[i].x) < 1e-6 &&
            Math.abs(n.y - positions[i].y) < 1e-6,
        );
      if (unchanged) return;
      dispatch(
        experimentSlice.replacePoint({
          index,
          newPoint: {
            ...point,
            neighborPointList: positions.map((p) => ({
              x: p.x,
              y: p.y,
              z: point.z ?? 0,
              iX: p.iX,
              iY: p.iY,
            })),
          },
        }),
      );
    });
  }, [dispatch, experimentState.pointList, fovXForTiling, fovYForTiling, overlapForTiling]);

  // Areas that still overlap (a drawn area over tissue, say) are scanned as
  // one area, each field once (CoordinateCalculator); say so under the map.
  // Rows unchecked in the position list are not scanned, so they join nothing.
  const joinedAreas = useMemo(
    () =>
      areaBrush.joinOverlappingAreas(scannedPoints(experimentState.pointList), {
        fovX: fovXForTiling,
        fovY: fovYForTiling,
        overlap: overlapForTiling,
      }).joined,
    [experimentState.pointList, fovXForTiling, fovYForTiling, overlapForTiling],
  );

  // Convert the current freehand polygon (drawn on the canvas) into
  // experiment scan points using the current FOV and area-scan overlap.
  const handleConvertFreehandToPoints = () => {
    if (!childRef.current || !childRef.current.generateFreehandScanPositions) {
      if (infoPopupRef.current) {
        infoPopupRef.current.showMessage(t("Freehand drawing not available."));
      }
      return;
    }
    const overlap = wellSelectorState.areaSelectOverlap || 0;
    const positions = childRef.current.generateFreehandScanPositions(overlap);
    if (!positions || positions.length === 0) {
      if (infoPopupRef.current) {
        infoPopupRef.current.showMessage(
          t("Draw a closed freehand region first (FREEHAND mode, click+drag)."),
        );
      }
      return;
    }
    // A freehand polygon is ONE logical scan area (like an area-select
    // rectangle), so it becomes a SINGLE point-list entry whose interior scan
    // positions ride along in ``neighborPointList``.  This is what makes the
    // scan treat it as one group (one zarr/tif folder) instead of dozens of
    // separate single-tile points.
    const areaId = `freehand_${Date.now()}`;
    const cx = positions.reduce((s, p) => s + p.x, 0) / positions.length;
    const cy = positions.reduce((s, p) => s + p.y, 0) / positions.length;
    // Keep the outline itself, not just this tiling of it: switching the
    // objective changes the FOV, and the region must then be re-tiled on the
    // new pitch (see the re-tiling effect above and CoordinateCalculator).
    const polygon = childRef.current.getFreehandPolygon
      ? childRef.current.getFreehandPolygon()
      : [];
    // The current focus, like every other tool: without it the region was
    // scanned at Z = 0, far out of focus.
    const z = readPosition().z ?? 0;
    dispatch(
      experimentSlice.createPoint({
        x: cx,
        y: cy,
        z,
        name: "Freehand",
        shape: "",
        areaType: "free_scan",
        areaId,
        groupId: areaId,
        polygon,
        neighborPointList: positions.map((p) => ({
          x: p.x,
          y: p.y,
          z: p.z ?? z,
          iX: p.iX ?? 0,
          iY: p.iY ?? 0,
        })),
      }),
    );
    childRef.current.clearFreehand && childRef.current.clearFreehand();
    if (infoPopupRef.current) {
      infoPopupRef.current.showMessage(
        t("Created 1 freehand region with {positions} scan position(s).", { positions: positions.length }),
      );
    }
  };

  //##################################################################################
  const handleModeChange = (mode) => {
    // Update Redux state
    dispatch(wellSelectorSlice.setMode(mode)); // Update Redux state
  };

  //##################################################################################
  const handleResetHistory = () => {
    //call child method to reset position history
    childRef.current.resetHistory();
  };

  //##################################################################################
  // Changing the plate redraws it and KEEPS the points: they are absolute
  // stage micrometers, so a new plate definition does not invalidate their
  // coordinates.
  //
  // A plate (labware) comes from the backend with its wells in stage µm,
  // where its measured placement puts them (Place plate): loaded again when
  // the page opens or the map is turned, since SiLA may have placed it since.
  const loadPlate = useCallback(
    async (loadName) => {
      const data = await apiExperimentControllerGetPlateLayout(loadName);
      dispatch(experimentSlice.setWellLayout(plateLayoutToWellLayout(data)));
    },
    [dispatch],
  );

  useEffect(() => {
    apiExperimentControllerGetLabwareList()
      .then((list) => setLabwareList(list))
      .catch(() => setLabwareList([]));
    apiExperimentControllerGetPlateMapRotation()
      .then((r) => dispatch(wellSelectorSlice.setMapRotationDeg(r?.degrees)))
      .catch(() => {});
  }, [dispatch]);

  useEffect(() => {
    const layout = experimentState.wellLayout;
    if (layout?.labwareLoadName) {
      loadPlate(layout.labwareLoadName).catch(() => {});
    } else if (layout?.name === "Wellplate 384") {
      // the built-in 384 layout before plates came from the labware
      loadPlate("corning_384_wellplate_112ul_flat").catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wellSelectorState.mapRotationDeg, loadPlate]);

  const handleLayoutChange = (event) => {
    const value = event?.target?.value;
    if (!value) return;
    if (value.startsWith(LABWARE_PREFIX)) {
      loadPlate(value.slice(LABWARE_PREFIX.length)).catch((e) =>
        infoPopupRef.current?.showMessage(t("Could not load the plate: {message}", { message: e?.message || e })),
      );
      return;
    }
    const builtIn = {
      Blank: wsUtils.wellLayoutDefault,
      Default: wsUtils.wellLayoutDefault,
      "Heidstar 4x Histosample": wsUtils.wellLayoutDevelopment,
      Ropod: wsUtils.ropodLayout,
      "DEP Chip": wsUtils.generateWellLayoutDEPChip(),
    }[value];
    if (builtIn) dispatch(experimentSlice.setWellLayout(builtIn));
  };

  // Turning the map round: saved for the instrument (setup), not the browser.
  const handleToggleMapRotation = async () => {
    const next = wellSelectorState.mapRotationDeg === 180 ? 0 : 180;
    try {
      const r = await apiExperimentControllerSetPlateMapRotation(next);
      dispatch(wellSelectorSlice.setMapRotationDeg(r?.degrees ?? next));
    } catch (e) {
      infoPopupRef.current?.showMessage(t("Could not turn the map: {message}", { message: e?.message || e }));
    }
  };

  // Wells typed in the Well tool ("A1:P24, C, 12") become points like
  // clicked wells: their centre, a grid around it or the whole well.
  const handleAddTypedWells = async () => {
    const layout = experimentState.wellLayout;
    if (!isLabwareLayout(layout) || !wellPattern.trim()) return;
    try {
      const found = await apiExperimentControllerGetPlateWells(layout.labwareLoadName, wellPattern);
      const byId = new Map((layout.wells || []).map((w) => [w.id, w]));
      const points = (found?.wells || [])
        .map((w) => byId.get(w.id) || { ...w, name: w.id, shape: "circle", radius: 0 })
        .map((well) =>
          wellPoint(well, {
            mode: wellSelectorState.wellScanMode || "whole",
            grid: wellSelectorState.wellGridFields || 2,
            z: readPosition().z ?? 0,
            condition: wellSelectorState.wellCondition || "",
            loadName: layout.labwareLoadName,
            cupShape: wellSelectorState.cupSelectShape,
            coverage: wellSelectorState.wellCoverage ?? 100,
          }),
        );
      dispatch(experimentSlice.appendPoints(points));
      infoPopupRef.current?.showMessage(`${points.length} well(s) added`);
    } catch (e) {
      infoPopupRef.current?.showMessage(e?.response?.data?.detail || t("No wells: {message}", { message: e?.message || e }));
    }
  };

  //##################################################################################
  const handleAddCurrentPosition = () => {
    // Get current position from Redux state
    const { x: currentX, y: currentY, z: currentZ } = readPosition();
    // Create a new point with current position
    dispatch(
      experimentSlice.createPoint({
        x: currentX,
        y: currentY,
        z: currentZ,
        name: `Position ${experimentState.pointList.length + 1}`,
        shape: "",
      }),
    );

    // Show confirmation message
    if (infoPopupRef.current) {
      infoPopupRef.current.showMessage(
        t("Added position: X={currentX}, Y={currentY}", { currentX, currentY }),
      );
    }
  };

  // ── Fast prescan overlay ─────────────────────────────────────────────
  // Sweeps the bounding box of whatever is currently selected and drops the
  // result onto the map through the existing stage-map tile overlay, so there
  // is something real to trace over. Illumination and exposure are used as the
  // operator left them.
  const selectionBounds = () => {
    const xs = [];
    const ys = [];
    (experimentState.pointList || []).forEach((p) => {
      // rectangles by their extents, circles (round wells) by their radii
      xs.push(p.x - (p.rectMinusX || p.circleRadiusX || 0), p.x + (p.rectPlusX || p.circleRadiusX || 0));
      ys.push(p.y - (p.rectMinusY || p.circleRadiusY || 0), p.y + (p.rectPlusY || p.circleRadiusY || 0));
      (p.neighborPointList || []).forEach((n) => {
        xs.push(n.x);
        ys.push(n.y);
      });
    });
    if (xs.length === 0) return null;
    return {
      minX: Math.min(...xs),
      maxX: Math.max(...xs),
      minY: Math.min(...ys),
      maxY: Math.max(...ys),
    };
  };

  // The prescan objective: chosen next to the button, else the lowest
  // magnification (the widest field), else the one in the beam.
  const prescanObjectives = objectiveChoices(objectiveState);
  const prescanSlot =
    prescanSlotChoice ?? lowestMagnificationSlot(objectiveState) ?? objectiveState?.currentObjective;
  // Line spacing is the prescan objective's field minus the configured
  // overlap, and the sweep speed is the stage speed already set.
  const prescanFov = slotFieldOfView(objectiveState, prescanSlot);
  const prescanDy = Math.max(
    1,
    Math.round(prescanFov.fovY * (1 - (wellSelectorState.areaSelectOverlap || 0))) || 500,
  );
  // Exposure pitch along the sweep: one exposure per field step, so the strip
  // has no gaps and no overlap.
  const prescanDx = Math.max(
    1,
    Math.round(prescanFov.fovX * (1 - (wellSelectorState.areaSelectOverlap || 0))) || 0,
  );
  const prescanSpeed = Math.max(
    1,
    parseFloat(wellSelectorState.moveCameraSpeedXY) || 20000,
  );

  const handleStartPrescan = () => {
    const bounds = selectionBounds();
    if (!bounds) {
      infoPopupRef.current?.showMessage(
        t("Select an area or place positions first — the prescan sweeps their bounding box."),
      );
      return;
    }

    // The objective chosen next to the button (its saved focus and camera
    // settings come with it) and the run's first lit channel. The backend
    // puts objective, light, X, Y and Z back afterwards.
    const current = objectiveState?.currentObjective;
    const objectiveSlot =
      prescanSlot != null && current != null && prescanSlot !== current ? prescanSlot : undefined;
    const light = prescanLight(experimentState.parameterValue, parameterRange?.illuSources);

    // The strips arrive over the socket line by line; make sure they are visible.
    dispatch(stageMapSlice.setShowOnWellplate(true));
    setPrescanPending(true);
    apiStageMapStartPrescan({
      ...bounds,
      dx: prescanDx,
      dy: prescanDy,
      speedX: prescanSpeed,
      strobe: prescanStrobe,
      ...light,
      ...(objectiveSlot === undefined ? {} : { objectiveSlot }),
    })
      .then((res) => {
        if (res?.success) {
          let mode = "";
          if (prescanStrobe) {
            mode = res.strobe
              ? `, ${t("strobed")}`
              : `, ${t("not strobed: {reason}", { reason: res.strobeReason || t("strobe unavailable") })}`;
          }
          const lit = `, ${light.illumination ? t("{light} on", { light: light.illumination }) : t("lights as they are")}`;
          const map = res.stoppedLiveMap ? ` (${t("live stage map stopped")})` : "";
          infoPopupRef.current?.showMessage(
            `${t("Prescan running — {n} line(s)", { n: res.lines })}${lit}${mode}${map}`,
          );
        } else {
          setPrescanPending(false);
          infoPopupRef.current?.showMessage(res?.error || t("Prescan failed to start"));
        }
      })
      .catch(() => {
        setPrescanPending(false);
        infoPopupRef.current?.showMessage(t("Prescan failed to start"));
      });
  };

  const handleStopPrescan = () => {
    apiStageMapStopPrescan().finally(() => setPrescanPending(false));
  };

  // Throw the overlay away — backend tiles and the local copy — so the next
  // prescan starts on a clean map instead of layering over the old one.
  const handleClearPrescan = () => {
    dispatch(stageMapSlice.clearTiles());
    apiStageMapClear()
      .then(() => infoPopupRef.current?.showMessage(t("Prescan overlay cleared")))
      .catch(() => infoPopupRef.current?.showMessage(t("Could not clear the overlay")));
  };

  // ── Tissue on the prescan ─────────────────────────────────────────────
  // The slide slots of the layout that the prescan covers are searched for
  // tissue (StageMapController.detectTissue; in colour, pen ink is left out).
  // Every region becomes a freehand area — tiled like a drawn one and re-tiled
  // when the objective changes — with its autofocus points on the tissue, and
  // the clear-glass spot becomes the shading (flat-field) reference.
  const [detectingTissue, setDetectingTissue] = useState(false);
  const prescanTiles = stageMapState?.tiles || [];
  const handleDetectTissue = () => {
    const slots = slideSlots(experimentState.wellLayout, prescanTiles);
    // The overlap the run re-tiles the areas with (CoordinateCalculator), so
    // the tiles shown now are the tiles scanned.
    const overlap = wellSelectorState.areaSelectOverlap || 0;
    setDetectingTissue(true);
    apiStageMapDetectTissue({ slides: slots, overlap, includeOverview: false })
      .then((res) => {
        if (!res?.success) throw new Error(res?.error || t("no answer"));
        const { points, ink, blank, warnings } = tissueAreaPoints(res, {
          fovX: objectiveState?.fovX,
          fovY: objectiveState?.fovY,
          overlap,
          z: readPosition().z ?? 0,
          stamp: Date.now(),
        });
        // Earlier tissue areas, and the slide-wide selection the prescan was
        // swept from, give way to the regions just found.
        const drop = replacedByTissue(experimentState.pointList, slots);
        drop.sort((a, b) => b - a).forEach((index) => dispatch(experimentSlice.removePoint(index)));
        points.forEach((p) => dispatch(experimentSlice.createPoint(p)));
        // The clear-glass spot is remembered for a shading reference; taking one
        // (9 fields there before the scan) is the operator's choice, in the
        // positions list or Output → Even brightness.
        if (blank) dispatch(experimentSlice.setFlatFieldSpot(blank));
        // The regions' focus points only count with the focus map on.
        const focusPoints = points.reduce((n, p) => n + (p.focusPoints?.length || 0), 0);
        if (focusPoints) dispatch(focusMapSlice.setFocusMapEnabled(true));
        const lit = (experimentState.parameterValue?.illuIntensities || []).some((v) => v > 0);
        const parts = [t("{points} tissue region(s) added", { points: points.length })];
        if (focusPoints) parts.push(t("focus map on, {focusPoints} focus point(s) on the tissue", { focusPoints }));
        if (!lit) parts.push(t("no light is set under Channels: the scan keeps the light as it is now"));
        if (ink) parts.push(t("{ink} pen mark(s) left out", { ink }));
        if (!res.colour) parts.push(t("greyscale prescan: pen marks look like tissue, delete those areas"));
        if (blank) parts.push(t("clear glass found, for “Even brightness” in the Output step"));
        if (warnings.length) parts.push(warnings.join("; "));
        infoPopupRef.current?.showMessage(parts.join(". ") + ".");
      })
      .catch((e) => infoPopupRef.current?.showMessage(t("Tissue detection failed: {message}", { message: e.message || e })))
      .finally(() => setDetectingTissue(false));
  };

  // ── Boundary from dropped points (freehand mode) ─────────────────────
  const handleAddCurrentAsVertex = () => {
    const { x, y } = readPosition();
    childRef.current?.addFreehandVertex?.({ x, y });
    infoPopupRef.current?.showMessage(t("Vertex at X={x}, Y={y}", { x, y }));
  };

  const handleCloseFreehand = () => {
    const closed = childRef.current?.closeFreehand?.();
    infoPopupRef.current?.showMessage(
      closed ? t("Region closed — press Convert to tile it.")
             : t("Need at least 3 vertices to close a region."),
    );
  };

  const handleWrapPoints = () => {
    const n = childRef.current?.wrapPointsIntoFreehand?.() || 0;
    infoPopupRef.current?.showMessage(
      n ? t("Wrapped {n} boundary vertices around the existing positions.", { n })
        : t("Need at least 3 positions to wrap."),
    );
  };

  //##################################################################################
  const handleMoveCameraSpeedXYChange = (event) => {
    dispatch(wellSelectorSlice.setMoveCameraSpeedXY(event.target.value));
    // Keep the experiment scan speed in sync so "Move Camera Speed" drives the
    // XY scan too (single source of truth shared with the Tiling tab control).
    const v = parseFloat(event.target.value);
    if (!isNaN(v) && v > 0) {
      dispatch(experimentSlice.setSpeed(v));
    }
  };

  //##################################################################################
  const handleMoveCameraSpeedZChange = (event) => {
    dispatch(wellSelectorSlice.setMoveCameraSpeedZ(event.target.value));
  };

  // What a click on the map does. The line under the map repeats the active
  // tool's tip, so nothing has to be hovered to find out.
  const MAP_TOOLS = [
    {
      mode: Mode.SINGLE_SELECT,
      label: t("Single"),
      icon: <PlaceIcon fontSize="small" />,
      tip: t("Click the map to add an imaging position."),
    },
    {
      mode: Mode.AREA_SELECT,
      label: t("Area"),
      icon: <HighlightAltIcon fontSize="small" />,
      tip: t("Drag a rectangle to tile-scan a region."),
    },
    {
      mode: Mode.CUP_SELECT,
      label: t("Well"),
      icon: <RadioButtonCheckedIcon fontSize="small" />,
      tip: t("Click or drag over wells: each becomes its centre, a grid of fields around it or the whole well (options under the map)."),
    },
    {
      mode: Mode.FREEHAND_DRAW,
      label: t("Freehand"),
      icon: <GestureIcon fontSize="small" />,
      tip: t("Draw a closed region (or tap out vertices at the stage position), then Convert it to scan points."),
    },
    {
      mode: Mode.BRUSH,
      label: t("Brush"),
      icon: <BrushIcon fontSize="small" />,
      tip: t("Paint over an area: Add grows it, Erase cuts it away (Alt swaps while painting). On detected tissue you paint the tissue and the scan outline keeps its margin; painting clear of every area adds a new one."),
    },
    {
      mode: Mode.MOVE_CAMERA,
      label: t("Move"),
      icon: <PanToolIcon fontSize="small" />,
      tip: t("Click the map to drive the stage there."),
    },
  ];
  const activeTool = MAP_TOOLS.find((t) => t.mode === wellSelectorState.mode);
  const navHint = touchUI
    ? t("Pinch to zoom, two fingers to pan, long-press to remove a point or set “We are here”.")
    : t("Ctrl+wheel to zoom, Ctrl+drag to pan, right-click to remove a point or set “We are here”.");

  // What the map draws, in one menu instead of a row of checkboxes and toggles.
  const LAYERS = [
    {
      label: t("Detected tissue"),
      swatch: { bgcolor: MAP_COLORS.tissueFill, border: `1.5px solid ${MAP_COLORS.tissue}` },
      on: wellSelectorState.showTissue !== false,
      toggle: () =>
        dispatch(wellSelectorSlice.setShowTissue(wellSelectorState.showTissue === false)),
    },
    {
      label: t("Scanned tiles"),
      swatch: { bgcolor: MAP_COLORS.scanned },
      on: wellSelectorState.showScanned !== false,
      toggle: () =>
        dispatch(wellSelectorSlice.setShowScanned(wellSelectorState.showScanned === false)),
    },
    {
      label: t("Stage trail"),
      swatch: { borderBottom: `2px solid ${MAP_COLORS.trail}`, height: 6 },
      on: wellSelectorState.showTrail === true,
      toggle: () =>
        dispatch(wellSelectorSlice.setShowTrail(wellSelectorState.showTrail !== true)),
    },
    {
      label: t("Tile overlap"),
      on: wellSelectorState.showOverlap,
      toggle: () =>
        dispatch(wellSelectorSlice.setShowOverlap(!wellSelectorState.showOverlap)),
    },
    {
      label: t("Area outlines (rectangles, circles)"),
      swatch: { border: `1.5px dashed ${MAP_COLORS.scanArea}` },
      on: wellSelectorState.showShape,
      toggle: () =>
        dispatch(wellSelectorSlice.setShowShape(!wellSelectorState.showShape)),
    },
    {
      label: t("Turned round: stage origin at the bottom right"),
      on: wellSelectorState.mapRotationDeg === 180,
      toggle: handleToggleMapRotation,
    },
    {
      label: t("Overview camera image"),
      on: overviewRegState.overlayEnabled,
      toggle: handleToggleOverviewOverlay,
    },
    {
      label: t("Stage map / prescan tiles"),
      on: stageMapState.showOnWellplate,
      toggle: handleToggleStageMapOverlay,
    },
  ];
  // Warn only above what this instrument was tested at (setup experiment.scanSpeedXY).
  const instrumentSpeed = parameterRange?.scanSpeedXY || 20000;
  const xySpeedTooHigh =
    (parseFloat(wellSelectorState.moveCameraSpeedXY) || 0) > Math.max(20000, instrumentSpeed);

  // What an n x n well grid covers with the objective in place now
  const wellGridSize = (() => {
    const n = wellSelectorState.wellGridFields || 2;
    const fx = objectiveState?.fovX;
    const fy = objectiveState?.fovY;
    if (!(fx > 0 && fy > 0)) return " ";
    const ox = experimentState.parameterValue?.overlapWidth || 0;
    const oy = experimentState.parameterValue?.overlapHeight || 0;
    const w = (fx + (n - 1) * fx * (1 - ox)) / 1000;
    const h = (fy + (n - 1) * fy * (1 - oy)) / 1000;
    return `${w.toFixed(1)} x ${h.toFixed(1)} mm`;
  })();

  // What a whole-well scan covers at the coverage set: its size and how many
  // fields the objective in place now takes for it (the first well of the layout).
  const firstWell = (experimentState.wellLayout?.wells || [])[0];
  const wellCoverageSize = useMemo(() => {
    const well = firstWell;
    if (!well) return " ";
    const point = wellPoint(well, {
      mode: "whole",
      cupShape: wellSelectorState.cupSelectShape,
      coverage: wellSelectorState.wellCoverage ?? 100,
    });
    const round = point.shape === "circle";
    const size = round
      ? `Ø ${((2 * point.circleRadiusX) / 1000).toFixed(1)} mm`
      : `${((2 * point.rectPlusX) / 1000).toFixed(1)} x ${((2 * point.rectPlusY) / 1000).toFixed(1)} mm`;
    const fx = objectiveState?.fovX;
    const fy = objectiveState?.fovY;
    if (!(fx > 0 && fy > 0)) return size;
    const sx = fx * (1 - (experimentState.parameterValue?.overlapWidth || 0));
    const sy = fy * (1 - (experimentState.parameterValue?.overlapHeight || 0));
    if (!(sx > 0 && sy > 0)) return size;
    const fields = round
      ? wsUtils.calculateRasterOval(point, sx, sy, point.circleRadiusX, point.circleRadiusY).length
      : wsUtils.calculateRasterRect(point, sx, sy, point.rectPlusX, point.rectMinusX, point.rectPlusY, point.rectMinusY).length;
    return `${size}, ${fields} field${fields === 1 ? "" : "s"}`;
  }, [
    firstWell,
    wellSelectorState.cupSelectShape,
    wellSelectorState.wellCoverage,
    objectiveState?.fovX,
    objectiveState?.fovY,
    experimentState.parameterValue?.overlapWidth,
    experimentState.parameterValue?.overlapHeight,
  ]);

  //##################################################################################
  return (
    <Box sx={{ p: 1 }}>
      {/* Toolbar: the map tool, the plate layout and what the map shows */}
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 1,
          mb: 1,
        }}
      >
        <ToggleButtonGroup
          exclusive
          size="small"
          value={wellSelectorState.mode}
          onChange={(_, mode) => mode !== null && handleModeChange(mode)}
          aria-label={t("Map tool")}
        >
          {MAP_TOOLS.map((t) => (
            <ToggleButton key={t.mode} value={t.mode} sx={{ gap: 0.5, px: 1.25 }}>
              {t.icon}
              {t.label}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>

        <FormControl size="small" sx={{ ml: "auto", minWidth: 180 }}>
          <InputLabel id="wp-layout-label">{t("Layout")}</InputLabel>
          <Select
            labelId="wp-layout-label"
            label={t("Layout")}
            value={layoutPickerValue(experimentState.wellLayout)}
            renderValue={() => experimentState.wellLayout?.name || ""}
            onChange={handleLayoutChange}
          >
            <ListSubheader>{t("Holders")}</ListSubheader>
            <MenuItem value="Blank">{t("Blank")}</MenuItem>
            <MenuItem value="Heidstar 4x Histosample">{t("4 Slide Heidstar")}</MenuItem>
            <MenuItem value="Ropod">{t("Ropod")}</MenuItem>
            <MenuItem value="DEP Chip">{t("DEP Chip (8x6)")}</MenuItem>
            <ListSubheader>{t("Plates, slides and dishes")}</ListSubheader>
            {labwareList.map((lw) => (
              <MenuItem key={lw.load_name} value={`${LABWARE_PREFIX}${lw.load_name}`}>
                {lw.display_name}
              </MenuItem>
            ))}
            {isLabwareLayout(experimentState.wellLayout) &&
              !labwareList.some((lw) => lw.load_name === experimentState.wellLayout.labwareLoadName) && (
                <MenuItem value={layoutPickerValue(experimentState.wellLayout)} sx={{ display: "none" }}>
                  {experimentState.wellLayout.name}
                </MenuItem>
              )}
          </Select>
        </FormControl>

        <Button
          size="small"
          variant="outlined"
          startIcon={<LayersIcon />}
          onClick={(e) => setLayersAnchor(e.currentTarget)}
          sx={{ height: 40 }}
        >
          {t("Layers")}
        </Button>
        <Menu
          anchorEl={layersAnchor}
          open={Boolean(layersAnchor)}
          onClose={() => setLayersAnchor(null)}
        >
          {LAYERS.map((layer) => (
            <MenuItem key={layer.label} dense onClick={layer.toggle}>
              <Checkbox
                size="small"
                checked={Boolean(layer.on)}
                sx={{ p: 0, mr: 1 }}
              />
              <Box
                component="span"
                sx={{ width: 14, height: 10, mr: 1, flexShrink: 0, ...(layer.swatch || {}) }}
              />
              {layer.label}
            </MenuItem>
          ))}
          <Divider />
          {hasScannedTiles && (
            <MenuItem
              dense
              onClick={() => {
                dispatch(experimentStateSlice.clearScannedTiles());
                setLayersAnchor(null);
              }}
            >
              {t("Clear scanned tiles")}
            </MenuItem>
          )}
          <MenuItem
            dense
            onClick={() => {
              handleResetHistory();
              setLayersAnchor(null);
            }}
          >
            {t("Clear stage trail")}
          </MenuItem>
          {(stageMapState?.tiles?.length || 0) > 0 && (
            <MenuItem
              dense
              disabled={prescanRunning}
              onClick={() => {
                handleClearPrescan();
                setLayersAnchor(null);
              }}
            >
              {t("Clear prescan tiles")}
            </MenuItem>
          )}
        </Menu>
      </Box>

      {isLabwareLayout(experimentState.wellLayout) && (
        <PlatePlacementBar
          key={experimentState.wellLayout.labwareLoadName}
          layout={experimentState.wellLayout}
          onPlaced={() => loadPlate(experimentState.wellLayout.labwareLoadName).catch(() => {})}
        />
      )}

      <WellSelectorCanvas ref={childRef} style={{}} />
      <PlateMapLegend />
      {joinedAreas.length > 0 && (
        <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5 }}>
          {t("Overlapping areas are scanned as one, each field once:")}{" "}
          {joinedAreas.map((g) => `${g.names.join(" + ")} (${t("{n} tiles", { n: g.tiles })})`).join("; ")}
        </Typography>
      )}

      {/* Under the map: the active tool's options, and the steps of a slide
          scan in the order they are done (numbered by a CSS counter, so a
          step that is not there, such as an overview without an overview
          camera, leaves no gap). */}
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 1,
          mt: 1,
        }}
      >
        {wellSelectorState.mode === Mode.MOVE_CAMERA && (
          <>
            <TextField
              label={t("XY speed (steps/s)")}
              type="number"
              size="small"
              value={wellSelectorState.moveCameraSpeedXY ?? 20000}
              onChange={handleMoveCameraSpeedXYChange}
              inputProps={{
                min: 1,
                step: 1000,
                "data-keypad-presets": "1000,5000,10000,15000,20000",
              }}
              error={xySpeedTooHigh}
              helperText={
                xySpeedTooHigh ? t("Faster than this instrument was tested at ({instrumentSpeed})", { instrumentSpeed }) : undefined
              }
              sx={{ width: 170 }}
            />
            <TextField
              label={t("Z speed (µm/s)")}
              type="number"
              size="small"
              value={wellSelectorState.moveCameraSpeedZ ?? 1000}
              onChange={handleMoveCameraSpeedZChange}
              inputProps={{
                min: 1,
                step: 100,
                "data-keypad-presets": "100,500,1000,2000",
              }}
              sx={{ width: 140 }}
            />
          </>
        )}

        {wellSelectorState.mode === Mode.CUP_SELECT && (
          <>
            <ToggleButtonGroup
              size="small"
              exclusive
              value={wellSelectorState.wellScanMode || "whole"}
              onChange={(e, value) => value && dispatch(wellSelectorSlice.setWellScanMode(value))}
              aria-label={t("Per well")}
            >
              <ToggleButton value="centre" sx={{ px: 1.5 }}>{t("Centre")}</ToggleButton>
              <ToggleButton value="grid" sx={{ px: 1.5 }}>{t("Grid")}</ToggleButton>
              <ToggleButton value="whole" sx={{ px: 1.5 }}>{t("Whole well")}</ToggleButton>
            </ToggleButtonGroup>
            {wellSelectorState.wellScanMode === "grid" && (
              <TextField
                label={t("Fields per side")}
                type="number"
                size="small"
                value={wellSelectorState.wellGridFields ?? 2}
                onChange={(e) => dispatch(wellSelectorSlice.setWellGridFields(e.target.value))}
                inputProps={{ min: 1, max: 50, step: 1, "data-keypad-presets": "1,2,3,4,5" }}
                helperText={wellGridSize}
                sx={{ width: 150 }}
              />
            )}
            {(wellSelectorState.wellScanMode || "whole") === "whole" && (
              <TextField
                label={t("Coverage")}
                type="number"
                size="small"
                value={wellSelectorState.wellCoverage ?? 100}
                onChange={(e) => dispatch(wellSelectorSlice.setWellCoverage(e.target.value))}
                inputProps={{ min: 1, max: 100, step: 5, "data-keypad-presets": "10,25,50,75,100" }}
                InputProps={{ endAdornment: <InputAdornment position="end">%</InputAdornment> }}
                helperText={wellCoverageSize}
                title={t("Share of each well's area to scan, centred in the well (100 % = the whole well)")}
                sx={{ width: 170 }}
              />
            )}
            <TextField
              label={t("Condition (optional)")}
              size="small"
              value={wellSelectorState.wellCondition || ""}
              onChange={(e) => dispatch(wellSelectorSlice.setWellCondition(e.target.value))}
              sx={{ width: 170 }}
            />
            {isLabwareLayout(experimentState.wellLayout) && (
              <>
                <TextField
                  label={t("Wells")}
                  size="small"
                  placeholder="A1:P24, C, 12"
                  value={wellPattern}
                  onChange={(e) => setWellPattern(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleAddTypedWells()}
                  sx={{ width: 170 }}
                />
                <Button size="small" variant="outlined" onClick={handleAddTypedWells}>
                  {t("Add wells")}
                </Button>
              </>
            )}
          </>
        )}

        {wellSelectorState.mode === Mode.BRUSH && (
          <>
            <ToggleButtonGroup
              size="small"
              exclusive
              value={wellSelectorState.brushErase ? "erase" : "add"}
              onChange={(e, value) =>
                value && dispatch(wellSelectorSlice.setBrushErase(value === "erase"))
              }
            >
              <ToggleButton value="add" sx={{ px: 1.5 }}>
                {t("Add")}
              </ToggleButton>
              <ToggleButton value="erase" sx={{ px: 1.5 }}>
                {t("Erase")}
              </ToggleButton>
            </ToggleButtonGroup>
            <TextField
              label={t("Brush radius (µm)")}
              type="number"
              size="small"
              value={wellSelectorState.brushRadiusUm ?? 300}
              onChange={(e) => dispatch(wellSelectorSlice.setBrushRadiusUm(e.target.value))}
              inputProps={{ min: 20, step: 50, "data-keypad-presets": "100,300,600,1000,2000" }}
              sx={{ width: 150 }}
            />
          </>
        )}

        {wellSelectorState.mode === Mode.FREEHAND_DRAW && (
          <>
            <Tooltip
              title={t("Add the current stage XY as a boundary vertex — drive to a tissue edge, tap, repeat.")}
              arrow
            >
              <Button
                size="small"
                variant="outlined"
                startIcon={<AddLocationIcon />}
                onClick={handleAddCurrentAsVertex}
              >
                {t("Add vertex")}
              </Button>
            </Tooltip>
            <Tooltip title={t("Close the boundary you have been tapping out.")} arrow>
              <Button size="small" variant="outlined" onClick={handleCloseFreehand}>
                {t("Close region")}
              </Button>
            </Tooltip>
            <Tooltip
              title={t("Wrap the existing positions in a boundary (convex hull).")}
              arrow
            >
              <Button size="small" variant="outlined" onClick={handleWrapPoints}>
                {t("Wrap points")}
              </Button>
            </Tooltip>
            <Tooltip
              title={t("Convert the drawn freehand region into tiled scan points.")}
              arrow
            >
              <Button
                size="small"
                variant="contained"
                startIcon={<ScatterPlotIcon />}
                onClick={handleConvertFreehandToPoints}
              >
                {t("Convert")}
              </Button>
            </Tooltip>
          </>
        )}

        <Tooltip title={t("Add the position the microscope is at now (X, Y and Z) to the list.")} arrow>
          <Button
            size="small"
            variant="outlined"
            startIcon={<AddLocationIcon />}
            onClick={() => handleAddCurrentPosition()}
            sx={{ ml: "auto" }}
          >
            {t("Add current position")}
          </Button>
        </Tooltip>
      </Box>

      <Box
        aria-label={t("Slide scan steps")}
        sx={{
          display: "flex",
          alignItems: "center",
          flexWrap: "wrap",
          columnGap: 2,
          rowGap: 1,
          mt: 1,
          pt: 1,
          borderTop: 1,
          borderColor: "divider",
          counterReset: "step",
          "& > .wp-step": { display: "flex", alignItems: "center", gap: 0.75 },
          "& > .wp-step:empty": { display: "none" },
          "& > .wp-step:not(:empty)::before": {
            counterIncrement: "step",
            content: "counter(step)",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            width: 20,
            height: 20,
            flexShrink: 0,
            borderRadius: "50%",
            bgcolor: "action.selected",
            color: "text.primary",
            fontSize: 12,
            fontWeight: 600,
          },
        }}
      >
        <Box className="wp-step">
          <TrayOverviewButton disabled={prescanRunning} />
        </Box>
        {/* A slide whose focus is unknown: find it before the prescan, with
            the run's first lit channel as light. */}
        <Box className="wp-step">
          <FindSampleButton
            light={prescanLight(experimentState.parameterValue, parameterRange?.illuSources)}
            disabled={prescanRunning}
          />
        </Box>
        <Box className="wp-step">
          {prescanObjectives.length > 1 && (
            <Tooltip
              title={t("Objective for the prescan. The turret switches to it with its saved focus and camera exposure, and switches back afterwards.")}
              arrow
            >
              <TextField
                select
                size="small"
                label={t("Prescan with")}
                value={prescanSlot ?? ""}
                disabled={prescanRunning}
                onChange={(e) => setPrescanSlotChoice(Number(e.target.value))}
                sx={{ minWidth: 110 }}
              >
                {prescanObjectives.map((c) => (
                  <MenuItem key={c.slot} value={c.slot}>
                    {c.label}
                  </MenuItem>
                ))}
              </TextField>
            </Tooltip>
          )}
          <Tooltip
            title={t("Sweep the selected slides fast and lay the result under the map, so you can see the tissue. Lines every {prescanDy} µm at {prescanSpeed} steps/s; the first lit channel of the run is switched on for it. Objective, light and position are restored afterwards.", { prescanDy, prescanSpeed })}
            arrow
          >
            <Button
              size="small"
              variant={prescanRunning ? "contained" : "outlined"}
              color="info"
              startIcon={<BlurLinearIcon />}
              onClick={prescanRunning ? handleStopPrescan : handleStartPrescan}
            >
              {prescanRunning ? t("Stop prescan") : t("Prescan")}
            </Button>
          </Tooltip>
          <Tooltip title={t("Prescan options")} arrow>
            <span>
              <IconButton
                size="small"
                aria-label={t("Prescan options")}
                disabled={prescanRunning}
                onClick={(e) => setPrescanOptionsAnchor(e.currentTarget)}
              >
                <MoreVertIcon fontSize="small" />
              </IconButton>
            </span>
          </Tooltip>
          <Menu
            anchorEl={prescanOptionsAnchor}
            open={Boolean(prescanOptionsAnchor)}
            onClose={() => setPrescanOptionsAnchor(null)}
          >
            <MenuItem
              dense
              onClick={() => {
                const on = !prescanStrobe;
                setPrescanStrobe(on);
                // Saved right away so it survives a restart, not only on the next start.
                apiStageMapGetParams()
                  .then((p) => apiStageMapSetParams({ ...p, prescanStrobe: on }))
                  .catch(() => {});
              }}
              sx={{ alignItems: "flex-start", maxWidth: 340, whiteSpace: "normal" }}
            >
              <Checkbox size="small" checked={prescanStrobe} sx={{ p: 0, mr: 1, mt: 0.25 }} />
              <Box>
                <Typography variant="body2">{t("Strobed prescan")}</Typography>
                <Typography variant="caption" color="text.secondary">
                  {t("The firmware triggers the camera and flashes the LED once per frame, so frames are sharp and placed where they were taken. Needs strobe-capable firmware; otherwise the prescan runs as usual and says why.")}
                </Typography>
              </Box>
            </MenuItem>
          </Menu>
          {prescanStrobe && <StrobeSettingsButton disabled={prescanRunning} />}
        </Box>
        <Box className="wp-step">
          <Tooltip
            title={t("Find the tissue on the prescanned slides and add each section as a scan area, with autofocus points on the tissue. Pen marks are left out (colour prescan), and a clear place on the glass is found for an even brightness.")}
            arrow
          >
            <span>
              <Button
                size="small"
                variant="outlined"
                color="success"
                startIcon={<BiotechIcon />}
                disabled={!prescanTiles.length || prescanRunning || detectingTissue}
                onClick={handleDetectTissue}
              >
                {detectingTissue ? t("Detecting…") : t("Detect tissue")}
              </Button>
            </span>
          </Tooltip>
        </Box>
        <Typography variant="caption" color="text.secondary">
          {t("then Start the experiment")}
        </Typography>
      </Box>
      <PrescanProblem />

      <Typography
        variant="caption"
        sx={{ display: "block", mt: 0.5, color: "text.secondary" }}
      >
        {activeTool ? `${activeTool.tip} ` : ""}
        {navHint}
      </Typography>

      <InfoPopup ref={infoPopupRef} />
    </Box>
  );
};

//##################################################################################
export default WellSelectorComponent;
