import React, { useRef, useState, useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import createAxiosInstance from "../../backendapi/createAxiosInstance";
import {
  Box,
  Typography,
  Button,
  ButtonGroup,
  LinearProgress,
  IconButton,
  Tooltip,
  Divider,
} from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";
import StopIcon from "@mui/icons-material/Stop";
import RestartAltIcon from "@mui/icons-material/RestartAlt";
import AutoFixHighIcon from "@mui/icons-material/AutoFixHigh";

// Dimension components
import DimensionBar from "./DimensionBar";
import ExperimentSummary, {
  checkFitsOnDrive,
  computeSummary,
} from "./ExperimentSummary";
import PositionsDimension from "./PositionsDimension";
import ChannelsDimension from "./ChannelsDimension";
import ZFocusDimension from "./ZFocusDimension";
import TimeDimension from "./TimeDimension";
import TilingDimension from "./TilingDimension";
import OutputDimension from "./OutputDimension";
import FocusMapDimension from "./FocusMapDimension";
import ObjectiveDimension from "./ObjectiveDimension";
import LastScanBar from "./LastScanBar";

// Utilities
import * as coordinateCalculator from "../CoordinateCalculator";
import {
  filterRemovedPlannedPoints,
  ownFocusPoints,
  plannedPointsForAreas,
} from "./plannedFocusGrid";
import InfoPopup from "../InfoPopup";

// State slices
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import * as experimentStatusSlice from "../../state/slices/ExperimentStatusSlice";
import * as experimentStateSlice from "../../state/slices/ExperimentStateSlice";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice";
import * as connectionSettingsSlice from "../../state/slices/ConnectionSettingsSlice";
import * as focusMapSlice from "../../state/slices/FocusMapSlice";
import * as parameterRangeSlice from "../../state/slices/ParameterRangeSlice";
import * as positionSlice from "../../state/slices/PositionSlice";
import { getDetectorParameters } from "../../state/slices/DetectorParametersSlice";
import { getStorageState } from "../../state/slices/StorageSlice";
import { setNotification } from "../../state/slices/NotificationSlice";
import { DIMENSIONS } from "../../state/slices/ExperimentUISlice";

// API
import apiExperimentControllerStartWellplateExperiment from "../../backendapi/apiExperimentControllerStartWellplateExperiment";
import apiExperimentControllerStopExperiment from "../../backendapi/apiExperimentControllerStopExperiment";
import apiExperimentControllerPauseWorkflow from "../../backendapi/apiExperimentControllerPauseWorkflow";
import apiExperimentControllerResumeExperiment from "../../backendapi/apiExperimentControllerResumeExperiment";
import apiExperimentControllerInterruptFocusMap from "../../backendapi/apiExperimentControllerInterruptFocusMap";
import apiExperimentControllerRunAshlarStitching from "../../backendapi/apiExperimentControllerRunAshlarStitching";
import apiExperimentControllerGetOverviewAsyncStatus from "../../backendapi/apiExperimentControllerGetOverviewAsyncStatus";
import fetchGetExperimentStatus from "../../middleware/fetchExperimentControllerGetExperimentStatus";
import WriterStatusLine from "./WriterStatusLine";
import RecordingStatusLine from "../../components/RecordingStatusLine";
import { timeParameters } from "./burst";

// Status enum
const Status = Object.freeze({
  IDLE: "idle",
  RUNNING: "running",
  PAUSED: "paused",
  STOPPING: "stopping",
});

/**
 * ExperimentDesigner - Main container for the dimension-based experiment UI
 *
 * Structure:
 * - Header with experiment controls (Start/Pause/Stop)
 * - Dimension bar for navigation
 * - Active dimension panel
 * - Persistent experiment summary
 */
const ExperimentDesigner = () => {
  const theme = useTheme();
  const dispatch = useDispatch();
  const infoPopupRef = useRef(null);

  // Redux state
  const connectionSettings = useSelector(
    connectionSettingsSlice.getConnectionSettingsState,
  );
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const experimentUI = useSelector(experimentUISlice.getExperimentUIState);
  const cameraExposureMs = Number(useSelector(getDetectorParameters).exposure) || null;
  const experimentStatus = useSelector(
    experimentStatusSlice.getExperimentStatusState,
  );
  const experimentWorkflow = useSelector(
    experimentStateSlice.getExperimentState,
  );
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const focusMapConfig = useSelector(focusMapSlice.getFocusMapConfig);
  const focusMapManualPoints = useSelector(focusMapSlice.getManualPoints);
  const plannedRemovedKeys = useSelector(focusMapSlice.getPlannedRemovedKeys);
  const parameterRange = useSelector(
    parameterRangeSlice.getParameterRangeState,
  );
  const positionState = useSelector(positionSlice.getPositionState);
  const storageState = useSelector(getStorageState);

  // Progress tracking
  const [cachedStepId, setCachedStepId] = useState(0);
  const [cachedTotalSteps, setCachedTotalSteps] = useState(undefined);
  const [cachedStepName, setCachedStepName] = useState("");
  const [ashlarRunning, setAshlarRunning] = useState(false);
  const [ashlarInterrupted, setAshlarInterrupted] = useState(false);
  // Start-click debounce: the ref blocks a second click in the same tick, the
  // state greys the button out until the request settles (see handleStart).
  const startRequestedRef = useRef(false);
  const [startPending, setStartPending] = useState(false);

  // Tell the user when imaging starts and when it is done (user feedback
  // 2026-12-22: "I want to know it started, and to see my image when it ends").
  const lastStatusRef = useRef(null);
  useEffect(() => {
    const now = experimentStatus.status;
    const before = lastStatusRef.current;
    lastStatusRef.current = now;
    if (before == null || before === now) return;
    if (now === Status.RUNNING && (before === Status.IDLE || before === Status.STOPPING)) {
      dispatch(setNotification({ message: "Imaging started: the progress shows above the steps.", type: "info" }));
    } else if (now === Status.IDLE && (before === Status.RUNNING || before === Status.PAUSED)) {
      const writing = (experimentStatus.writer?.stitchedPending || 0) > 0;
      dispatch(
        setNotification({
          message: writing
            ? "Imaging finished. The stitched image is still being written (see its progress line); then open it with \"Open image\"."
            : "Imaging finished: open it with \"Open image\" under the controls.",
          type: "success",
          autoHideDuration: 10000,
        }),
      );
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [experimentStatus.status]);

  // Periodic status fetch
  useEffect(() => {
    fetchGetExperimentStatus(dispatch);
    const intervalId = setInterval(() => {
      fetchGetExperimentStatus(dispatch);
    }, 3000);
    return () => clearInterval(intervalId);
  }, [dispatch]);

  // Ashlar no longer runs by itself when the experiment finishes — it is a
  // second stitching path and its failures used to land inside every run.
  // Start it from the Output panel when you want it (handleRunAshlar).
  // Poll stitching progress until the background job finishes
  useEffect(() => {
    if (!ashlarRunning) return;
    const intervalId = setInterval(() => {
      apiExperimentControllerGetOverviewAsyncStatus()
        .then((status) => {
          if (status?.message)
            infoPopupRef.current?.showMessage(`Stitching: ${status.message}`);
          if (!status?.running) {
            setAshlarRunning(false);
            if (status?.error)
              infoPopupRef.current?.showMessage(
                `Stitching failed: ${status.error.slice(0, 120)}`,
              );
            else infoPopupRef.current?.showMessage("Ashlar stitching complete");
          }
        })
        .catch(() => {});
    }, 3000);
    return () => clearInterval(intervalId);
  }, [ashlarRunning]);

  // Warn the user before leaving/refreshing the page while an experiment is running
  useEffect(() => {
    const handleBeforeUnload = (e) => {
      if (
        experimentStatus.status === Status.RUNNING ||
        experimentStatus.status === Status.PAUSED
      ) {
        e.preventDefault();
        // Legacy browsers need returnValue to be set
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [experimentStatus.status]);

  // Update cached progress values
  useEffect(() => {
    if (experimentWorkflow.totalSteps !== undefined) {
      setCachedTotalSteps(experimentWorkflow.totalSteps);
    }
    if (experimentWorkflow.stepId !== undefined) {
      setCachedStepId(experimentWorkflow.stepId);
    }
    if (experimentWorkflow.stepName) {
      setCachedStepName(experimentWorkflow.stepName);
    }
  }, [
    experimentWorkflow.totalSteps,
    experimentWorkflow.stepId,
    experimentWorkflow.stepName,
  ]);

  // Calculate progress
  // step_id of a "completed" event is the 0-based index of the step just
  // done, so the last step reports total-1: count it as done (was stuck at 99%).
  const hasProgress = cachedTotalSteps > 0;
  const stepsDone = hasProgress
    ? Math.min(cachedTotalSteps, (Number(cachedStepId) || 0) + 1)
    : 0;
  const progress = hasProgress
    ? Math.floor((stepsDone / cachedTotalSteps) * 100)
    : 0;

  // Dimension to component mapping
  const dimensionComponents = {
    [DIMENSIONS.POSITIONS]: PositionsDimension,
    [DIMENSIONS.CHANNELS]: ChannelsDimension,
    [DIMENSIONS.Z_FOCUS]: ZFocusDimension,
    [DIMENSIONS.FOCUS_MAP]: FocusMapDimension,
    [DIMENSIONS.TIME]: TimeDimension,
    [DIMENSIONS.TILING]: TilingDimension,
    [DIMENSIONS.OUTPUT]: OutputDimension,
    [DIMENSIONS.OBJECTIVE]: ObjectiveDimension,
  };

  // Get active dimension component
  const ActiveDimensionComponent =
    dimensionComponents[experimentUI.expandedDimension];
  const isActiveDimensionEnabled =
    experimentUI.dimensions[experimentUI.expandedDimension]?.enabled ?? true;

  // Control handlers
  const handleStart = () => {
    // Disable Start on the click, not on the response. The request does not
    // resolve until the backend has finished the focus-map phase — minutes of
    // autofocus — and until then the status is still IDLE, so every extra
    // click in that window started another run with its own output folder and
    // its own focus-map pass.
    if (startRequestedRef.current) return;

    // Refuse to start a run that cannot fit, naming both numbers. The estimate
    // was always shown but never compared to the drive it would be written to.
    const needMB = computeSummary({
      experimentState, experimentUI, parameterRange, objectiveState, wellSelectorState,
      cameraExposureMs,
    }).dataSizeMB;
    const drive = checkFitsOnDrive(needMB, storageState?.status?.active_device);
    if (drive && !drive.fits) {
      const needText = `${(needMB / 1024).toFixed(1)} GB`;
      // eslint-disable-next-line no-alert
      if (!window.confirm(
        `This run needs about ${needText} but only ${drive.freeText} is free ` +
        `on ${drive.name}.\n\nStart anyway?`,
      )) {
        return;
      }
    }

    startRequestedRef.current = true;
    setStartPending(true);
    // Every refusal below must hand the button back, or START stays greyed
    // out until the designer remounts.
    const releaseStart = () => {
      startRequestedRef.current = false;
      setStartPending(false);
    };
    console.log("Experiment started");
    dispatch(
      experimentSlice.setIsSnakescan(wellSelectorState.areaSelectSnakescan),
    );

    if (wellSelectorState.mode === "area") {
      dispatch(
        experimentSlice.setOverlapWidth(wellSelectorState.areaSelectOverlap),
      );
      dispatch(
        experimentSlice.setOverlapHeight(wellSelectorState.areaSelectOverlap),
      );
    }

    const scanConfig = coordinateCalculator.calculateScanCoordinates(
      experimentState,
      objectiveState,
      wellSelectorState,
    );

    // "Override per-group Z with current Z" (Tiling tab): rewrite every stored
    // Z with the microscope's current stage Z. Done here on the frontend (the
    // backend just consumes the coordinates). Skipped when a focus map is
    // active, since the focus map drives Z per-XY.
    if (
      experimentState.parameterValue.overrideZWithCurrentZ &&
      !focusMapConfig.enabled
    ) {
      const currentZ = positionState?.z ?? 0;
      (scanConfig.scanAreas || []).forEach((area) => {
        if (area.centerPosition) area.centerPosition.z = currentZ;
        (area.positions || []).forEach((pos) => {
          pos.z = currentZ;
        });
      });
    }

    console.log("Scan configuration:", scanConfig);
    console.log(`Total positions: ${scanConfig.metadata.totalPositions}`);

    // Zero out intensities for channels that are not enabled for experiment acquisition
    const pv = experimentState.parameterValue;
    const channelEnabled = pv.channelEnabledForExperiment || [];
    const selectedChannelCount = Array.isArray(channelEnabled)
      ? channelEnabled.filter(Boolean).length
      : 0;
    const totalPositions = Number(scanConfig?.metadata?.totalPositions ?? 0);

    if (totalPositions <= 0 && selectedChannelCount <= 0) {
      dispatch(
        setNotification({
          message:
            "Nothing to do: no positions and no channels selected. Please enable at least one channel to run at the current position.",
          type: "warning",
        }),
      );
      releaseStart();
      return;
    }
    // No position/area selected: fall back to a single acquisition at the
    // current stage location (with the selected channels and time-lapse
    // settings). scanAreas/pointList stay empty; the backend resolves that
    // to the live stage XY (ExperimentController.generate_snake_tiles).
    if (totalPositions <= 0) {
      dispatch(
        setNotification({
          message:
            "No position selected — running at the current stage location instead.",
          type: "info",
        }),
      );
    }
    if (selectedChannelCount <= 0) {
      dispatch(
        setNotification({
          message:
            "Nothing to do: no channels selected. Please enable at least one channel in EXP before starting.",
          type: "warning",
        }),
      );
      releaseStart();
      return;
    }

    const rawIntensities = pv.illuIntensities || [];
    const exposureTimes = pv.exposureTimes || [];
    const gains = pv.gains || [];
    const illuminationParamsState = pv.illuminationParams || {};
    const filteredIntensities = rawIntensities.map((val, idx) =>
      channelEnabled[idx] === true ? val : 0,
    );

    // Split the flat channel list into conventional sources + a dedicated
    // synthetic (ring/DPC) list. The Channels dimension renders one merged
    // list [default..., synthetic...]; here we cut it back at the default-source
    // boundary so the REST payload keeps `illumination` conventional-only and
    // carries ring/DPC in `syntheticChannels` (single source of truth, no
    // RGB→intensity promotion on the backend).
    const defaultSourceNames = Array.isArray(parameterRange.illuSources)
      ? parameterRange.illuSources
      : [];
    const syntheticDefs = Array.isArray(parameterRange.syntheticChannels)
      ? parameterRange.syntheticChannels
      : [];
    const nDefault = defaultSourceNames.length;
    const syntheticChannelsPayload = syntheticDefs.map((s, j) => {
      const idx = nDefault + j;
      const params = illuminationParamsState[s.name] || {};
      return {
        name: s.name,
        kind: s.kind,
        enabled: channelEnabled[idx] === true,
        intensityR: params.intensityR ?? s.intensityR ?? 0,
        intensityG: params.intensityG ?? s.intensityG ?? 0,
        intensityB: params.intensityB ?? s.intensityB ?? 0,
        radius: params.radius ?? s.radius ?? null,
        exposure: exposureTimes[idx] ?? null,
        gain: gains[idx] ?? null,
      };
    });

    // Curated automatic focus grid: apply the planned-point deletions made in
    // the Focus Map panel to this run's focus-map phase as well, and use the
    // points an area brings along (tissue found on the prescan) instead of a
    // grid over its bounds. Once any points are sent the backend measures only
    // those, so every area is listed: its own points, else its grid.
    // Unchecked areas bring no focus points.
    let focusMapGridPoints = null;
    const checkedPoints = coordinateCalculator.scannedPoints(experimentState.pointList);
    const hasOwnPoints = Object.keys(ownFocusPoints(checkedPoints)).length > 0;
    if (
      focusMapConfig.enabled &&
      !focusMapConfig.use_manual_map &&
      (plannedRemovedKeys.length > 0 || hasOwnPoints)
    ) {
      const planned = plannedPointsForAreas(
        scanConfig.scanAreas,
        checkedPoints,
        focusMapConfig,
      );
      const kept = filterRemovedPlannedPoints(planned, plannedRemovedKeys);
      if (kept.length > 0) {
        focusMapGridPoints = kept.map((p) => ({
          x: p.x,
          y: p.y,
          group_id: p.groupId,
        }));
      }
    }

    const experimentRequest = {
      name: experimentState.name,
      parameterValue: {
        ...pv,
        // Conventional channels only; synthetic channels travel separately.
        illumination: defaultSourceNames,
        illuIntensities: filteredIntensities.slice(0, nDefault),
        // An unset channel keeps the camera's values: the backend leaves the
        // exposure alone at <= 0 and the gain at < 0.
        exposureTimes: exposureTimes.slice(0, nDefault).map((v) => (v == null ? 0 : v)),
        gains: gains.slice(0, nDefault).map((v) => (v == null ? -1 : v)),
        syntheticChannels: syntheticChannelsPayload,
        ...timeParameters(pv, experimentUI.dimensions[DIMENSIONS.TIME]?.enabled),
        resortPointListToSnakeCoordinates: false,
        is_snakescan: wellSelectorState.areaSelectSnakescan,
        overlapWidth:
          wellSelectorState.mode === "area"
            ? wellSelectorState.areaSelectOverlap
            : pv.overlapWidth,
        overlapHeight:
          wellSelectorState.mode === "area"
            ? wellSelectorState.areaSelectOverlap
            : pv.overlapHeight,
      },
      scanAreas: scanConfig.scanAreas,
      scanMetadata: scanConfig.metadata,
      pointList: coordinateCalculator.convertToBackendFormat(
        scanConfig,
        experimentState,
      ).pointList,
      focusMap: focusMapConfig.enabled
        ? {
            ...focusMapConfig,
            // In manual-map mode, carry the manually placed points so the backend
            // can autofocus-measure their Z (for any left as "auto") and fit BEFORE
            // the tiled scan, instead of falling back to a tiled autofocus grid.
            ...(focusMapConfig.use_manual_map && focusMapManualPoints?.length
              ? {
                  points: focusMapManualPoints.map((p) => ({
                    x: p.x,
                    y: p.y,
                    ...(p.z == null ? {} : { z: p.z }),
                  })),
                }
              : {}),
            // Pruned automatic grid (only sent when the user deleted planned
            // points, so unpruned runs behave exactly as before).
            ...(focusMapGridPoints ? { grid_points: focusMapGridPoints } : {}),
          }
        : undefined,
    };

    apiExperimentControllerStartWellplateExperiment(experimentRequest)
      .then(() => {
        dispatch(experimentStatusSlice.setStatus(Status.RUNNING));
        infoPopupRef.current?.showMessage("Experiment started");
      })
      .catch((e) => {
        const reason = e?.response?.data?.detail;
        infoPopupRef.current?.showMessage(
          typeof reason === "string" ? reason : "Start Experiment failed");
      })
      .finally(() => {
        startRequestedRef.current = false;
        setStartPending(false);
      });
  };

  const handlePause = () => {
    apiExperimentControllerPauseWorkflow()
      .then(() => {
        dispatch(experimentStatusSlice.setStatus(Status.PAUSED));
        infoPopupRef.current?.showMessage("Experiment paused");
      })
      .catch(() => {
        infoPopupRef.current?.showMessage("Pause Experiment failed");
      });
  };

  const handleResume = () => {
    apiExperimentControllerResumeExperiment()
      .then(() => {
        dispatch(experimentStatusSlice.setStatus(Status.RUNNING));
        infoPopupRef.current?.showMessage("Experiment resumed");
      })
      .catch(() => {
        infoPopupRef.current?.showMessage("Resume Experiment failed");
      });
  };

  const handleStopStitch = () => {
    const axiosInstance = createAxiosInstance();
    axiosInstance
      .get("/ExperimentController/stopAshlarStitching")
      .then((res) => {
        if (res.data?.stopped) {
          setAshlarRunning(false);
          setAshlarInterrupted(true);
          infoPopupRef.current?.showMessage("Ashlar stitching stopped");
        } else {
          infoPopupRef.current?.showMessage(
            res.data?.message ?? "No stitching process running",
          );
        }
      })
      .catch(() => {
        infoPopupRef.current?.showMessage("Failed to stop Ashlar stitching");
      });
  };

  const handleRunAshlar = () => {
    setAshlarInterrupted(false);
    apiExperimentControllerRunAshlarStitching({
      pixelSize: experimentState.parameterValue.ashlar_pixel_size,
      maximumShift: experimentState.parameterValue.ashlar_maximum_shift,
      alignChannel: experimentState.parameterValue.ashlar_align_channel,
    })
      .then((data) => {
        if (data?.started) {
          setAshlarRunning(true);
          infoPopupRef.current?.showMessage("Ashlar stitching started");
        } else {
          setAshlarInterrupted(true);
          infoPopupRef.current?.showMessage(
            `Could not restart stitching: ${data?.error ?? "unknown error"}`,
          );
        }
      })
      .catch(() => {
        setAshlarInterrupted(true);
        infoPopupRef.current?.showMessage("Failed to restart Ashlar stitching");
      });
  };

  const handleStop = () => {
    dispatch(experimentStatusSlice.setStatus(Status.IDLE));
    // Interrupt focus map immediately (in case we are in focus map phase)
    apiExperimentControllerInterruptFocusMap().catch(() => {});
    apiExperimentControllerStopExperiment()
      .then(() => {
        infoPopupRef.current?.showMessage("Experiment stopped");
      })
      .catch(() => {
        infoPopupRef.current?.showMessage("Stop Experiment failed");
      });
  };

  // Button visibility helpers
  // startPending covers the gap between the click and the backend reporting
  // RUNNING (the whole focus-map phase); see handleStart.
  const showStart =
    experimentStatus.status === Status.IDLE ||
    experimentStatus.status === Status.STOPPING;
  const burstRunning = Boolean(experimentStatus.burst?.running);
  const showPause = experimentStatus.status === Status.RUNNING && !burstRunning;
  const showResume = experimentStatus.status === Status.PAUSED;
  const showStop = experimentStatus.status !== Status.IDLE;
  // Rows in the position list but none checked: an empty scan would fall back
  // to the current stage position (see handleStart), which nobody asked for.
  const noneChecked =
    (experimentState.pointList || []).length > 0 &&
    coordinateCalculator.scannedPoints(experimentState.pointList).length === 0;
  const noneCheckedReason = "No position or area is checked in the position list";
  // What still has to be set before a run can start (the button stays grey and
  // says so): user feedback 2026-12-22, a start that does nothing confused.
  const pvStart = experimentState.parameterValue || {};
  const channelsOn = (pvStart.channelEnabledForExperiment || []).filter(Boolean).length;
  const formatsOn = ["ome_write_zarr", "ome_write_tiff", "ome_write_stitched_tiff", "ome_write_individual_tiffs"]
    .filter((k) => pvStart[k]).length;
  const startBlockers = [
    noneChecked && `1. Positions: ${noneCheckedReason.toLowerCase()}`,
    channelsOn === 0 && "2. Channels: turn on at least one channel",
    formatsOn === 0 && "8. Output: choose how to save the images",
  ].filter(Boolean);

  return (
    <Box
      sx={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        backgroundColor: theme.palette.background.default,
      }}
    >
      {/* Header with controls */}
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          gap: 2,
          p: 1.5,
          borderBottom: `1px solid ${theme.palette.divider}`,
          backgroundColor: alpha(theme.palette.background.paper, 0.8),
        }}
      >
        {/* Control Buttons */}
        <ButtonGroup size="small" variant="contained">
          <Tooltip title={startBlockers.length ? `Before you start: ${startBlockers.join("; ")}` : "Start experiment"}>
            <span>
              <Button
                onClick={handleStart}
                disabled={!showStart || startPending || startBlockers.length > 0}
                color="success"
                startIcon={<PlayArrowIcon />}
              >
                Start
              </Button>
            </span>
          </Tooltip>
          <Tooltip title={burstRunning ? "A burst cannot be paused, only stopped" : "Pause experiment"}>
            <span>
              <Button onClick={handlePause} disabled={!showPause}>
                <PauseIcon />
              </Button>
            </span>
          </Tooltip>
          <Tooltip title="Resume experiment">
            <span>
              <Button onClick={handleResume} disabled={!showResume}>
                <RestartAltIcon />
              </Button>
            </span>
          </Tooltip>
          <Tooltip title="Stop experiment">
            <span>
              <Button onClick={handleStop} disabled={!showStop} color="error">
                <StopIcon />
              </Button>
            </span>
          </Tooltip>
        </ButtonGroup>
        {showStart && startBlockers.length > 0 && (
          <Typography variant="caption" color="warning.main" sx={{ lineHeight: 1.2 }}>
            Before you start: {startBlockers[0]}
            {startBlockers.length > 1 ? ` (+${startBlockers.length - 1} more)` : ""}
          </Typography>
        )}

        {/* Stitching control button — Stop while running, Restart after interrupted */}
        {ashlarRunning && (
          <Tooltip title="Kill the running Ashlar stitching process">
            <Button
              size="small"
              variant="outlined"
              color="warning"
              startIcon={<AutoFixHighIcon />}
              onClick={handleStopStitch}
            >
              Stop Stitching
            </Button>
          </Tooltip>
        )}
        {!ashlarRunning &&
          experimentState.parameterValue.ome_write_ashlar_stitch &&
          experimentState.parameterValue.ome_write_individual_tiffs && (
            <Tooltip title="Run Ashlar over the last experiment's tiles. It does not start on its own.">
              <Button
                size="small"
                variant="outlined"
                color="secondary"
                startIcon={<AutoFixHighIcon />}
                onClick={handleRunAshlar}
              >
                {ashlarInterrupted ? "Restart Stitching" : "Stitch Now"}
              </Button>
            </Tooltip>
          )}

        {/* Status */}
        <Typography
          variant="body2"
          sx={{
            px: 1.5,
            py: 0.5,
            borderRadius: 1,
            backgroundColor: alpha(
              experimentStatus.status === Status.RUNNING
                ? theme.palette.success.main
                : experimentStatus.status === Status.PAUSED
                  ? theme.palette.warning.main
                  : theme.palette.grey[500],
              0.15,
            ),
            fontWeight: 500,
          }}
        >
          {experimentStatus.status}
        </Typography>

        {/* Said here too: a tooltip on a greyed-out button is not seen on touch */}
        {showStart && noneChecked && (
          <Typography variant="caption" color="warning.main">
            {noneCheckedReason}
          </Typography>
        )}
      </Box>

      {/* Progress: its own full-width row so the step name and bar are readable */}
      {hasProgress && (
        <Box
          sx={{
            px: 1.5,
            py: 1,
            borderBottom: `1px solid ${theme.palette.divider}`,
            backgroundColor: alpha(theme.palette.background.paper, 0.8),
          }}
        >
          <Box sx={{ display: "flex", alignItems: "baseline", gap: 1, mb: 0.5 }}>
            <Typography
              variant="body2"
              sx={{
                flex: 1,
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
              title={cachedStepName}
            >
              {cachedStepName}
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ whiteSpace: "nowrap" }}>
              {stepsDone} / {cachedTotalSteps} steps
            </Typography>
            <Typography variant="body2" sx={{ fontWeight: 600, minWidth: 40, textAlign: "right" }}>
              {progress}%
            </Typography>
          </Box>
          <LinearProgress
            variant="determinate"
            value={progress}
            color={experimentStatus.status === Status.PAUSED ? "warning" : "primary"}
            sx={{ height: 8, borderRadius: 4 }}
          />
        </Box>
      )}

      {/* Stitched images written in the background, and waits for the writer */}
      <WriterStatusLine writer={experimentStatus.writer} />
      <RecordingStatusLine status={experimentStatus.burst} sx={{ px: 1.5 }} />

      {/* The newest run, to open its image or folder once nothing runs */}
      <LastScanBar status={experimentStatus.status} />

      {/* Dimension Bar */}
      <DimensionBar />

      {/* Active Dimension Panel */}
      <Box
        sx={{
          flex: 1,
          overflow: "auto",
          p: 2,
        }}
      >
        {ActiveDimensionComponent && isActiveDimensionEnabled ? (
          <ActiveDimensionComponent />
        ) : (
          <Box
            sx={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              height: "100%",
              color: theme.palette.text.secondary,
            }}
          >
            <Typography variant="body1" sx={{ mb: 1 }}>
              This dimension is disabled
            </Typography>
            <Typography variant="caption">
              Click on the dimension tab to enable it
            </Typography>
          </Box>
        )}
      </Box>

      {/* Experiment Summary */}
      <ExperimentSummary />

      <InfoPopup ref={infoPopupRef} />
    </Box>
  );
};

export default ExperimentDesigner;
