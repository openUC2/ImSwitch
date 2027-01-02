import React, { useRef, useState, useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import createAxiosInstance from "../../backendapi/createAxiosInstance";
import {
  Box,
  Typography,
  Button,
  ButtonGroup,
  IconButton,
  Tooltip,
  Divider,
  Link,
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
import RunProgress from "./RunProgress";

// Utilities
import * as coordinateCalculator from "../CoordinateCalculator";
import {
  filterRemovedPlannedPoints,
  ownFocusPoints,
  plannedPointsForAreas,
} from "./plannedFocusGrid";
import InfoPopup from "../InfoPopup";
import useReadPosition from "../../hooks/useReadPosition";

// State slices
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import * as experimentStatusSlice from "../../state/slices/ExperimentStatusSlice";
import { Status } from "../../state/slices/ExperimentStatusSlice";
import * as experimentStateSlice from "../../state/slices/ExperimentStateSlice";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice";
import * as connectionSettingsSlice from "../../state/slices/ConnectionSettingsSlice";
import * as focusMapSlice from "../../state/slices/FocusMapSlice";
import * as parameterRangeSlice from "../../state/slices/ParameterRangeSlice";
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
import { refusalText } from "../../backendapi/apiObjectiveGuard";
import fetchGetExperimentStatus from "../../middleware/fetchExperimentControllerGetExperimentStatus";
import WriterStatusLine from "./WriterStatusLine";
import RecordingStatusLine from "../../components/RecordingStatusLine";
import { timeParameters } from "./burst";
import { isStepOn, zParameters } from "./experimentSteps";
import { useT } from "../../i18n";

/** Stitched images written in the background, waits for the writer, frames of a burst. */
const RunLines = () => {
  const { writer, burst } = useSelector(experimentStatusSlice.getExperimentStatusState);
  return (
    <>
      <WriterStatusLine writer={writer} />
      <RecordingStatusLine status={burst} sx={{ px: 1.5 }} />
    </>
  );
};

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
  const t = useT();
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
  // the writer's numbers change with every poll of a run: RunLines reads them
  const runStatus = useSelector((state) => experimentStatusSlice.getExperimentStatusState(state).status);
  const burstRunning = useSelector((state) =>
    Boolean(experimentStatusSlice.getExperimentStatusState(state).burst?.running),
  );
  const wellSelectorState = useSelector(wellSelectorSlice.getWellSelectorState);
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const focusMapConfig = useSelector(focusMapSlice.getFocusMapConfig);
  const focusMapManualPoints = useSelector(focusMapSlice.getManualPoints);
  const plannedRemovedKeys = useSelector(focusMapSlice.getPlannedRemovedKeys);
  const parameterRange = useSelector(
    parameterRangeSlice.getParameterRangeState,
  );
  const readPosition = useReadPosition();
  const storageState = useSelector(getStorageState);

  const [pace, setPace] = useState(null); // of the last scan, for the estimate
  const [ashlarRunning, setAshlarRunning] = useState(false);
  const [ashlarInterrupted, setAshlarInterrupted] = useState(false);
  // Start-click debounce: the ref blocks a second click in the same tick, the
  // state greys the button out until the request settles (see handleStart).
  const startRequestedRef = useRef(false);
  const [startPending, setStartPending] = useState(false);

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
            infoPopupRef.current?.showMessage(t("Stitching: {message}", { message: status.message }));
          if (!status?.running) {
            setAshlarRunning(false);
            if (status?.error)
              infoPopupRef.current?.showMessage(
                t("Stitching failed: {error}", { error: status.error.slice(0, 120) }),
              );
            else infoPopupRef.current?.showMessage(t("Ashlar stitching complete"));
          }
        })
        .catch(() => {});
    }, 3000);
    return () => clearInterval(intervalId);
  }, [ashlarRunning, t]);

  // Warn the user before leaving/refreshing the page while an experiment is running
  useEffect(() => {
    const handleBeforeUnload = (e) => {
      if (
        runStatus === Status.RUNNING ||
        runStatus === Status.PAUSED
      ) {
        e.preventDefault();
        // Legacy browsers need returnValue to be set
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [runStatus]);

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
        t("This run needs about {needText} but only {freeText} is free on {name}.\n\nStart anyway?", { needText, freeText: drive.freeText, name: t(drive.name) }),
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
      const currentZ = readPosition().z ?? 0;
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
            t("Nothing to do: no positions and no channels selected. Please enable at least one channel to run at the current position."),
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
            t("No position selected — running at the current stage location instead."),
          type: "info",
        }),
      );
    }
    if (selectedChannelCount <= 0) {
      dispatch(
        setNotification({
          message:
            t("Nothing to do: turn on at least one channel first."),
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
        ...zParameters(pv, isStepOn(DIMENSIONS.Z_FOCUS, experimentUI)),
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

    // The last run's step would show until the first one of this run is reported.
    dispatch(experimentStateSlice.setWorkflow({ stepId: 0, stepName: "", totalSteps: 0 }));
    apiExperimentControllerStartWellplateExperiment(experimentRequest)
      .then((started) => {
        // RunNotifier says "Imaging started." on this change
        dispatch(experimentStatusSlice.setStatus(Status.RUNNING));
        // performance mode was chosen, and the stage controller cannot do this scan alone
        if (started?.note) dispatch(setNotification({ message: started.note, type: "warning", persist: true }));
      })
      .catch((e) => {
        const reason = e?.response?.data?.detail;
        infoPopupRef.current?.showMessage(
          typeof reason === "string" ? reason : t("Start Experiment failed"));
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
        infoPopupRef.current?.showMessage(t("Experiment paused"));
      })
      .catch((e) => {
        infoPopupRef.current?.showMessage(`${t("Pause Experiment failed")}: ${refusalText(e)}`);
      });
  };

  const handleResume = () => {
    apiExperimentControllerResumeExperiment()
      .then(() => {
        dispatch(experimentStatusSlice.setStatus(Status.RUNNING));
        infoPopupRef.current?.showMessage(t("Experiment resumed"));
      })
      .catch((e) => {
        infoPopupRef.current?.showMessage(`${t("Resume Experiment failed")}: ${refusalText(e)}`);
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
          infoPopupRef.current?.showMessage(t("Ashlar stitching stopped"));
        } else {
          infoPopupRef.current?.showMessage(
            res.data?.message ?? t("No stitching process running"),
          );
        }
      })
      .catch(() => {
        infoPopupRef.current?.showMessage(t("Failed to stop Ashlar stitching"));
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
          infoPopupRef.current?.showMessage(t("Ashlar stitching started"));
        } else {
          setAshlarInterrupted(true);
          infoPopupRef.current?.showMessage(
            t("Could not restart stitching: {error}", { error: data?.error ?? t("unknown error") }),
          );
        }
      })
      .catch(() => {
        setAshlarInterrupted(true);
        infoPopupRef.current?.showMessage(t("Failed to restart Ashlar stitching"));
      });
  };

  const handleStop = () => {
    // not "idle" yet: that is what the microscope says once it has stopped
    dispatch(experimentStatusSlice.setStatus(Status.STOPPING));
    // Interrupt focus map immediately (in case we are in focus map phase)
    apiExperimentControllerInterruptFocusMap().catch(() => {});
    apiExperimentControllerStopExperiment()
      .then(() => {
        infoPopupRef.current?.showMessage(t("Experiment stopped"));
      })
      .catch(() => {
        infoPopupRef.current?.showMessage(t("Stop Experiment failed"));
      });
  };

  // Button visibility helpers
  // startPending covers the gap between the click and the backend reporting
  // RUNNING (the whole focus-map phase); see handleStart.
  const showStart =
    runStatus === Status.IDLE ||
    runStatus === Status.STOPPING;
  const showPause = runStatus === Status.RUNNING && !burstRunning;
  const showResume = runStatus === Status.PAUSED;
  const showStop = runStatus !== Status.IDLE;
  // Rows in the position list but none checked: an empty scan would fall back
  // to the current stage position (see handleStart), which nobody asked for.
  const noneChecked =
    (experimentState.pointList || []).length > 0 &&
    coordinateCalculator.scannedPoints(experimentState.pointList).length === 0;
  const noneCheckedReason = t("No position or area is checked in the position list");
  // What still has to be set before a run can start (the button stays grey and
  // says so): user feedback 2026-12-22, a start that does nothing confused.
  const pvStart = experimentState.parameterValue || {};
  const channelsOn = (pvStart.channelEnabledForExperiment || []).filter(Boolean).length;
  const formatsOn = ["ome_write_zarr", "ome_write_tiff", "ome_write_stitched_tiff", "ome_write_individual_tiffs"]
    .filter((k) => pvStart[k]).length;
  const startBlockers = [
    noneChecked && {
      step: DIMENSIONS.POSITIONS,
      text: `1. ${t("Positions")}: ${noneCheckedReason.charAt(0).toLowerCase()}${noneCheckedReason.slice(1)}`,
    },
    channelsOn === 0 && { step: DIMENSIONS.CHANNELS, text: t("2. Channels: turn on at least one channel") },
    formatsOn === 0 && { step: DIMENSIONS.OUTPUT, text: t("8. Output: choose how to save the images") },
  ].filter(Boolean);

  // Opens a step, and turns it on where it can be off
  const openStep = (dimension) =>
    dispatch(experimentUISlice.setDimensionEnabled({ dimension, enabled: true }));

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
          flexWrap: "wrap",
          columnGap: 2,
          rowGap: 1,
          p: 1.5,
          borderBottom: `1px solid ${theme.palette.divider}`,
          backgroundColor: alpha(theme.palette.background.paper, 0.8),
        }}
      >
        {/* Control Buttons */}
        <ButtonGroup size="small" variant="contained">
          <Tooltip title={startBlockers.length ? t("Before you start: {startBlockers}", { startBlockers: startBlockers.map((b) => b.text).join("; ") }) : t("Start experiment")}>
            <span>
              <Button
                onClick={handleStart}
                disabled={!showStart || startPending || startBlockers.length > 0}
                color="success"
                startIcon={<PlayArrowIcon />}
              >
                {t("Start")}
              </Button>
            </span>
          </Tooltip>
          <Tooltip title={burstRunning ? t("A burst cannot be paused, only stopped") : t("Pause experiment")}>
            <span>
              <Button onClick={handlePause} disabled={!showPause}>
                <PauseIcon />
              </Button>
            </span>
          </Tooltip>
          <Tooltip title={t("Resume experiment")}>
            <span>
              <Button onClick={handleResume} disabled={!showResume}>
                <RestartAltIcon />
              </Button>
            </span>
          </Tooltip>
          <Tooltip title={t("Stop experiment")}>
            <span>
              <Button onClick={handleStop} disabled={!showStop} color="error">
                <StopIcon />
              </Button>
            </span>
          </Tooltip>
        </ButtonGroup>
        {/* Stitching control button — Stop while running, Restart after interrupted */}
        {ashlarRunning && (
          <Tooltip title={t("Kill the running Ashlar stitching process")}>
            <Button
              size="small"
              variant="outlined"
              color="warning"
              startIcon={<AutoFixHighIcon />}
              onClick={handleStopStitch}
            >
              {t("Stop Stitching")}
            </Button>
          </Tooltip>
        )}
        {!ashlarRunning &&
          experimentState.parameterValue.ome_write_ashlar_stitch &&
          experimentState.parameterValue.ome_write_individual_tiffs && (
            <Tooltip title={t("Run Ashlar over the last experiment's tiles. It does not start on its own.")}>
              <Button
                size="small"
                variant="outlined"
                color="secondary"
                startIcon={<AutoFixHighIcon />}
                onClick={handleRunAshlar}
              >
                {ashlarInterrupted ? t("Restart Stitching") : t("Stitch Now")}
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
              runStatus === Status.RUNNING
                ? theme.palette.success.main
                : runStatus === Status.PAUSED
                  ? theme.palette.warning.main
                  : theme.palette.grey[500],
              0.15,
            ),
            fontWeight: 500,
          }}
        >
          {t(runStatus)}
        </Typography>

        {/* Said here too: a tooltip on a greyed-out button is not seen on touch */}
        {showStart && startBlockers.length > 0 && (
          <Link
            component="button"
            variant="caption"
            color="warning.main"
            onClick={() => openStep(startBlockers[0].step)}
            sx={{ flexBasis: "100%", lineHeight: 1.3, textAlign: "left" }}
          >
            {t("Before you start:")} {startBlockers[0].text}
            {startBlockers.length > 1 ? ` (${t("+{n} more", { n: startBlockers.length - 1 })})` : ""}
          </Link>
        )}
      </Box>

      <RunProgress status={runStatus} />

      <RunLines />

      {/* The newest run, to open its image or folder once nothing runs */}
      <LastScanBar status={runStatus} onPace={setPace} />

      {/* Dimension Bar */}
      <DimensionBar missing={showStart ? startBlockers.map((b) => b.step) : []} />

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
              {t("This dimension is disabled")}
            </Typography>
            <Typography variant="caption">
              {t("Click on the dimension tab to enable it")}
            </Typography>
          </Box>
        )}
      </Box>

      {/* Experiment Summary */}
      <ExperimentSummary pace={pace} />

      <InfoPopup ref={infoPopupRef} />
    </Box>
  );
};

export default ExperimentDesigner;
