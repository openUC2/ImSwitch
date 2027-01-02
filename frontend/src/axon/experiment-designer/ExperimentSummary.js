import React, { useEffect, useMemo, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Typography, Divider, Chip, MenuItem, TextField } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import LocationOnIcon from "@mui/icons-material/LocationOn";
import TuneIcon from "@mui/icons-material/Tune";
import LayersIcon from "@mui/icons-material/Layers";
import AccessTimeIcon from "@mui/icons-material/AccessTime";
import TimerIcon from "@mui/icons-material/Timer";
import StorageIcon from "@mui/icons-material/Storage";
import WarningAmberIcon from "@mui/icons-material/WarningAmber";
import FilterCenterFocusIcon from "@mui/icons-material/FilterCenterFocus";
import Tooltip from "@mui/material/Tooltip";

import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import * as parameterRangeSlice from "../../state/slices/ParameterRangeSlice";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import { getFocusMapState } from "../../state/slices/FocusMapSlice";
import { getDetectorParameters } from "../../state/slices/DetectorParametersSlice";
import { getStorageState } from "../../state/slices/StorageSlice";
import apiExperimentControllerGetFocusMapSummary from "../../backendapi/apiExperimentControllerGetFocusMapSummary";
import { DIMENSIONS, Z_FOCUS_MODES } from "../../state/slices/ExperimentUISlice";
import * as coordinateCalculator from "../CoordinateCalculator";
import { burstOf } from "./burst";
import { channelsOf, isFastScan, isStepOn, zPlanesOf } from "./experimentSteps";
import { durationLabel } from "./LastScanBar";
import { filterRemovedPlannedPoints, plannedPointsForAreas } from "./plannedFocusGrid";
import { FOCUS_S, roundSeconds, STROBED_IMAGE_S } from "./scanDuration";
import useMotorSteps from "../../hooks/useMotorSteps";
import { useT } from "../../i18n";
import { speedText } from "../../utils/motorSpeed.js";

const formatSize = (megabytes) =>
  megabytes < 1024
    ? `${Math.round(megabytes)} MB`
    : `${(megabytes / 1024).toFixed(1)} GB`;

/**
 * Summary stat item with icon
 */
const SummaryStat = ({ icon: Icon, label, value, color = "primary" }) => {
  const theme = useTheme();
  
  return (
    <Box
      sx={{
        display: "flex",
        alignItems: "center",
        gap: 0.75,
        padding: "4px 8px",
        borderRadius: "4px",
        backgroundColor: alpha(theme.palette[color]?.main || theme.palette.primary.main, 0.08),
      }}
    >
      <Icon 
        sx={{ 
          fontSize: 16, 
          color: theme.palette[color]?.main || theme.palette.primary.main,
        }} 
      />
      <Box sx={{ display: "flex", flexDirection: "column" }}>
        <Typography
          variant="caption"
          sx={{
            fontSize: "0.65rem",
            color: theme.palette.text.secondary,
            lineHeight: 1.2,
          }}
        >
          {label}
        </Typography>
        <Typography
          variant="body2"
          sx={{
            fontWeight: 600,
            fontSize: "0.8rem",
            color: theme.palette.text.primary,
            lineHeight: 1.2,
          }}
        >
          {value}
        </Typography>
      </Box>
    </Box>
  );
};

/** Shown instead of a number for a burst that runs until Stop. */
const UNTIL_STOPPED = "until stopped";

/**
 * Does this run fit on the drive it will be written to? Returns null when we
 * have no free-space reading. The estimate was always shown but never compared
 * to the drive, so a run could only fail once the disk filled up.
 */
export const checkFitsOnDrive = (dataSizeMB, device) => {
  const freeBytes = device?.usage?.free;
  if (typeof freeBytes !== "number") return null;
  const freeMB = freeBytes / (1024 * 1024);
  return {
    name: device.label || device.path || "the active drive",
    freeText: formatSize(freeMB),
    freeMB,
    fits: dataSizeMB <= freeMB,
  };
};

/** How many points the focus map measures before the scan. */
const focusPointsOf = (focusMap, scanAreas, pointList) => {
  if (!focusMap?.config?.enabled) return 0;
  if (focusMap.config.use_manual_map) return (focusMap.manualPoints || []).filter((p) => p.z == null).length;
  const planned = plannedPointsForAreas(scanAreas, coordinateCalculator.scannedPoints(pointList), focusMap.config);
  return filterRemovedPlannedPoints(planned, focusMap.plannedRemovedKeys || []).length;
};

/**
 * Fields x channels x Z planes x timepoints, and what that costs in time and
 * bytes. Exported so the Start guard can check the same number the summary bar
 * shows instead of estimating it a second way.
 */
export const computeSummary = ({
  experimentState, experimentUI, parameterRange, objectiveState, wellSelectorState,
  cameraExposureMs = null, focusMap = null, pace = null,
}) => {
    const dimensions = experimentUI.dimensions;
    const params = experimentState.parameterValue;
    
    // Fields – use coordinate calculator to count all tiles, not just
    // the raw pointList length (which is the number of scan areas).
    let totalPositions = 0;
    let scanAreas = [];
    try {
      const scanConfig = coordinateCalculator.calculateScanCoordinates(
        experimentState,
        objectiveState,
        wellSelectorState
      );
      totalPositions = scanConfig.metadata.totalPositions || 0;
      scanAreas = scanConfig.scanAreas;
    } catch {
      // Fallback: the number of checked rows
      totalPositions = coordinateCalculator.scannedPoints(experimentState.pointList).length;
    }
    // An empty list is a run at the current place
    if (!experimentState.pointList?.length) totalPositions = 1;
    
    // Channels – only those turned on; while none is, time and size are those of one
    const channelEnabled = params.channelEnabledForExperiment || [];
    const channels = channelsOf(parameterRange);
    const exposuresMs = channelEnabled.flatMap((on, i) =>
      on ? Array(channels[i]?.images || 1).fill(params.exposureTimes?.[i] ?? cameraExposureMs) : []);
    if (!exposuresMs.length) exposuresMs.push(cameraExposureMs);
    const enabledChannels = channelEnabled.filter(Boolean).length;
    
    // Z planes
    const zOn = isStepOn(DIMENSIONS.Z_FOCUS, experimentUI);
    const zFocusMode = dimensions[DIMENSIONS.Z_FOCUS]?.mode;
    const stack = [Z_FOCUS_MODES.Z_STACK, Z_FOCUS_MODES.Z_STACK_AUTOFOCUS].includes(zFocusMode);
    const zPlanes = zOn && stack ? zPlanesOf(params) : 1;
    
    // Timepoints
    const timeEnabled = dimensions[DIMENSIONS.TIME]?.enabled;
    const exposureOfBurst = (params.exposureTimes || [])[channelEnabled.indexOf(true)]
      || cameraExposureMs || 100;
    const burst = totalPositions <= 1 && zPlanes === 1 && enabledChannels === 1
      ? burstOf(params, timeEnabled, exposureOfBurst) : null;
    const timepoints = burst ? burst.frames : timeEnabled ? (params.numberOfImages || 1) : 1;
    
    // Duration: the focus map once, then every round, at the measured pace. Performance mode
    // focuses nowhere, and the hardware keeps the time. Strobed it follows the focus map.
    const fast = isFastScan(params, parameterRange);
    const strobed = fast && params.performanceStrobe;
    const focusPoints = fast && !strobed ? 0 : focusPointsOf(focusMap, scanAreas, experimentState.pointList);
    const roundS = roundSeconds({
      fields: totalPositions,
      planes: zPlanes,
      exposuresMs,
      focusEvery: !fast && zOn && params.autoFocus ? params.autoFocusEveryNFovs || 1 : 0,
      fixedImageS: strobed ? STROBED_IMAGE_S : fast
        ? ((params.performanceTPreMs || 90) + Math.max(params.performanceTPostMs || 50, ...exposuresMs.filter(Boolean))) / 1000 : null,
    }, strobed ? { ...pace, moveS: 0 } : pace);
    const seconds = burst
      ? burst.seconds
      : focusPoints * FOCUS_S + roundS
        + (timepoints - 1) * Math.max(roundS, params.timeLapsePeriod || 0);
    
    // Estimate data size using FOV and pixel size to derive sensor dimensions.
    // objectiveState.fovX / fovY are in µm; pixelsize is µm/px.
    const effectivePixelSize = objectiveState?.pixelsize || 1;
    const pixelWidth = effectivePixelSize > 0 && objectiveState?.fovX
      ? Math.round(objectiveState.fovX / effectivePixelSize)
      : 2048;
    const pixelHeight = effectivePixelSize > 0 && objectiveState?.fovY
      ? Math.round(objectiveState.fovY / effectivePixelSize)
      : 2048;
    const bytesPerPixel = 2; // 16-bit
    const imageSizeMB = (pixelWidth * pixelHeight * bytesPerPixel) / (1024 * 1024);
    const totalImages = totalPositions * exposuresMs.length * zPlanes * timepoints;
    const totalDataMB = totalImages * imageSizeMB;
    
    const dataSizeStr = formatSize(totalDataMB);
    
    return {
      positions: totalPositions,
      channels: enabledChannels,
      zPlanes,
      timepoints: timepoints ?? UNTIL_STOPPED,
      focusPoints,
      seconds,
      duration: burst?.stop === "manual" ? UNTIL_STOPPED : durationLabel(seconds && Math.max(1, seconds)),
      dataSize: burst?.stop === "manual" ? `${formatSize((60000 / exposureOfBurst) * imageSizeMB)}/min` : dataSizeStr,
      dataSizeMB: totalDataMB,
      totalImages,
  };
};

/**
 * ExperimentSummary - Always-visible compact summary panel
 * 
 * Shows:
 * - Number of fields (positions of the stage)
 * - Channels count
 * - Z planes
 * - Timepoints
 * - Estimated duration
 * - Estimated data size
 */
// The XY scan speed, where it is seen before every start (it sets most of a
// scan's duration). Same value as the Tiling tab's XY speed and the plate
// map's move speed. In motor steps/s (80000 = 25 mm/s at 0.3125 µm/step), shown in mm/s.
const SCAN_SPEEDS = [10000, 20000, 40000, 60000, 80000, 100000];
const ScanSpeedSelect = () => {
  const t = useT();
  const dispatch = useDispatch();
  const speed = useSelector((s) => Number(s.experimentState?.parameterValue?.speed) || 0);
  const { motorSteps } = useMotorSteps();
  const options = SCAN_SPEEDS.includes(speed) || speed === 0 ? SCAN_SPEEDS : [...SCAN_SPEEDS, speed].sort((a, b) => a - b);
  return (
    <Tooltip title={t("XY speed between tiles. Faster scans, more vibration at each stop.")}>
      <TextField
        select
        size="small"
        label={t("XY speed")}
        value={speed}
        onChange={(e) => {
          const v = Number(e.target.value);
          dispatch(experimentSlice.setSpeed(v));
          if (v > 0) dispatch(wellSelectorSlice.setMoveCameraSpeedXY(v));
        }}
        sx={{ minWidth: 120 }}
        InputProps={{ sx: { fontSize: "0.8rem" } }}
      >
        <MenuItem value={0}>{t("instrument")}</MenuItem>
        {options.map((v) => (
          <MenuItem key={v} value={v}>{speedText(t, v, motorSteps.X)}</MenuItem>
        ))}
      </TextField>
    </Tooltip>
  );
};

/** `pace`: what the last scan took per field (scanDuration.js), null before one was measured. */
const ExperimentSummary = ({ pace = null }) => {
  const t = useT();
  const theme = useTheme();
  
  // Get experiment state
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const experimentUI = useSelector(experimentUISlice.getExperimentUIState);
  const parameterRange = useSelector(parameterRangeSlice.getParameterRangeState);
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const storageState = useSelector(getStorageState);
  const focusMap = useSelector(getFocusMapState);
  const cameraExposureMs = Number(useSelector(getDetectorParameters).exposure) || null;

  // Which focus map each region would actually run on. Refreshed on the same
  // cadence as the rest of the bar so it reflects the latest fit.
  const [focusMaps, setFocusMaps] = useState(null);
  useEffect(() => {
    let cancelled = false;
    const load = () =>
      apiExperimentControllerGetFocusMapSummary()
        .then((data) => !cancelled && setFocusMaps(data))
        .catch(() => !cancelled && setFocusMaps(null));
    load();
    const timer = setInterval(load, 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const summaryData = useMemo(
    () => computeSummary({
      experimentState, experimentUI, parameterRange, objectiveState, wellSelectorState,
      cameraExposureMs, focusMap, pace,
    }),
    [experimentState, experimentUI, parameterRange, objectiveState, wellSelectorState, cameraExposureMs,
      focusMap, pace],
  );

  const storage = useMemo(
    () => checkFitsOnDrive(summaryData.dataSizeMB, storageState?.status?.active_device),
    [storageState, summaryData.dataSizeMB],
  );

  return (
    <Box
      sx={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: 1,
        padding: "8px 12px",
        backgroundColor: alpha(theme.palette.background.default, 0.5),
        borderTop: `1px solid ${theme.palette.divider}`,
        minHeight: "48px",
      }}
    >
      {/* Title */}
      <Typography
        variant="caption"
        sx={{
          fontWeight: 600,
          color: theme.palette.text.secondary,
          textTransform: "uppercase",
          fontSize: "0.65rem",
          mr: 1,
        }}
      >
        {t("Summary")}
      </Typography>
      
      <Divider orientation="vertical" flexItem sx={{ mx: 0.5 }} />
      
      {/* Stats */}
      <SummaryStat
        icon={LocationOnIcon}
        label={t("Fields")}
        value={summaryData.positions}
        color="primary"
      />
      
      <SummaryStat
        icon={TuneIcon}
        label={t("Channels")}
        value={summaryData.channels}
        color="secondary"
      />
      
      <SummaryStat
        icon={LayersIcon}
        label={t("Z Planes")}
        value={summaryData.zPlanes}
        color="info"
      />
      
      <SummaryStat
        icon={AccessTimeIcon}
        label={t("Timepoints")}
        value={summaryData.timepoints === UNTIL_STOPPED ? t(UNTIL_STOPPED) : summaryData.timepoints}
        color="warning"
      />
      
      <Divider orientation="vertical" flexItem sx={{ mx: 0.5 }} />
      
      <ScanSpeedSelect />

      <Tooltip
        title={[
          pace
            ? t("At the pace of the last scan ({move} s to the next field, {image} s per image).", {
                move: pace.moveS.toFixed(2), image: pace.imageS.toFixed(2) })
            : t("A rough guess: no scan was timed on this microscope yet."),
          summaryData.focusPoints > 0 && t("With {n} focus points of about {s} s.", { n: summaryData.focusPoints, s: FOCUS_S }),
          t("Large images are written for a while afterwards, in the background."),
        ].filter(Boolean).join(" ")}
      >
        <Box>
          <SummaryStat
            icon={TimerIcon}
            label={t("Est. Duration")}
            value={summaryData.duration === UNTIL_STOPPED ? t(UNTIL_STOPPED) : summaryData.duration}
            color="success"
          />
        </Box>
      </Tooltip>
      
      <SummaryStat
        icon={StorageIcon}
        label={t("Est. Size")}
        value={
          storage
            ? t("{dataSize} / {freeText} free", { dataSize: summaryData.dataSize, freeText: storage.freeText })
            : summaryData.dataSize
        }
        color={storage && !storage.fits ? "error" : "success"}
      />

      {storage && !storage.fits && (
        <Tooltip
          title={t("This run needs about {dataSize}, but only {freeText} is free on {name}.", { dataSize: summaryData.dataSize, freeText: storage.freeText, name: t(storage.name) })}
        >
          <Chip
            size="small"
            icon={<WarningAmberIcon />}
            color="error"
            label={t("Will not fit")}
            sx={{ fontSize: "0.7rem", height: "22px" }}
          />
        </Tooltip>
      )}
      
      {focusMaps?.focus_map_active && focusMaps.regions?.length > 0 && (
        <Tooltip
          title={
            <Box sx={{ whiteSpace: "pre-line" }}>
              {focusMaps.regions
                .map(
                  (r) =>
                    `${r.region_name} [${r.region_id}]: ${
                      r.has_map ? `${r.method}, n=${r.n_points}` : t("no map")
                    } — ${r.quality}`,
                )
                .join("\n")}
            </Box>
          }
        >
          <Chip
            size="small"
            icon={<FilterCenterFocusIcon />}
            color={
              focusMaps.regions.every((r) => r.has_map && !r.reason)
                ? "success"
                : "warning"
            }
            variant="outlined"
            label={t("Focus map: {regions}/{regionsB} regions", { regions: focusMaps.regions.filter((r) => r.has_map).length, regionsB: focusMaps.regions.length })}
            sx={{ fontSize: "0.7rem", height: "22px" }}
          />
        </Tooltip>
      )}

      {/* Total images chip */}
      <Chip
        size="small"
        label={summaryData.timepoints === UNTIL_STOPPED ? t("all frames") : summaryData.totalImages === 1 ? t("1 image") : t("{n} images", { n: summaryData.totalImages })}
        sx={{
          ml: "auto",
          fontSize: "0.7rem",
          height: "22px",
        }}
      />
    </Box>
  );
};

export default ExperimentSummary;
