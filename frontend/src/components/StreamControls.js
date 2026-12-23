import React, { useState, useEffect, useCallback } from "react";

import {
  Box,
  TextField,
  Typography,
  Button,
  FormControl,
  FormHelperText,
  InputLabel,
  Select,
  MenuItem,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogContentText,
  DialogActions,
  Tooltip,
  Switch,
  FormControlLabel,
  CircularProgress,
} from "@mui/material";
import {
  PlayArrow,
  Stop,
  CameraAlt,
  FiberManualRecord,
  Stop as StopIcon,
  Videocam,
  PhotoCamera,
  Settings,
} from "@mui/icons-material";
import StreamControlOverlay from "../components/StreamControlOverlay";
import StreamPresets from "./StreamPresets";
import DetectorParameters from "./DetectorParameters";
import CameraSettingsDialog from "./CameraSettingsDialog.jsx";
import RecordingStatusLine from "./RecordingStatusLine";
import apiRecordingControllerGetRecordingStatus from "../backendapi/apiRecordingControllerGetRecordingStatus";
import apiViewControllerGetLiveViewActive from "../backendapi/apiViewControllerGetLiveViewActive";
import apiPositionerControllerMovePositioner from "../backendapi/apiPositionerControllerMovePositioner";
import { useSelector, useDispatch } from "react-redux";
import * as liveStreamSlice from "../state/slices/LiveStreamSlice.js";
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import { useT } from "../i18n";

// the viewer does not report these here
const NO_HUD = {
  featureSupport: { webgl2: false, lz4: false },
  isWebGL: false,
  imageSize: { width: 0, height: 0 },
  viewTransform: { scale: 1, translateX: 0, translateY: 0 },
};

export default function StreamControls({
  hostIP,
  hostPort,
  isStreamRunning, // This prop is kept for backwards compatibility but we prefer Redux state
  isLongExposure = false,
  exposureMs = 0,
  longExposureThresholdMs = 2000,
  // false: the caller shows the exposure row elsewhere (desktop: above the image)
  showDetectorParameters = true,
  onToggleStream,
  onSnap,
  onSnapAndDownload,
  isRecording,
  onStartRecord,
  onStopRecord,
  onStopRecordAndDownload,
  onRecordAndDownload,
  onCancelSnap,
  onGoToFolder,
  lastCapturePath,
}) {
  const t = useT();
  const dispatch = useDispatch();

  // Redux state
  const showHistogram = useSelector(
    (state) => state.liveStreamState.showHistogram,
  );

  // Internal state for file name
  // Default is empty - detector name is now automatically included in timestamp-based filename
  const [snapFileName, setSnapFileName] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  // Bumped when the settings dialog closes so the parameter row re-reads
  // whatever the full parameter tree may have changed.
  const [paramsRefresh, setParamsRefresh] = useState(0);
  const [fijiInfoOpen, setFijiInfoOpen] = useState(false);
  // Track an in-flight snap so we can disable the buttons and show progress.
  // Snapping is allowed even when the live stream is off (e.g. long-exposure
  // experiments), in which case the request can take a while to return.
  const [isSnapping, setIsSnapping] = useState(false);
  // Timed record: clip length in seconds, and the countdown shown on the button
  // while the clip is being acquired. 0 = record until the user stops.
  const [clipSeconds, setClipSeconds] = useState(0);
  const [clipRemaining, setClipRemaining] = useState(0);
  // "Download when finished" replaces the separate *& Download* buttons: the
  // download is a property of the capture, not a different kind of capture, so
  // it belongs on a toggle rather than doubling the button count.
  const [downloadSnap, setDownloadSnap] = useState(false);
  const [downloadRecording, setDownloadRecording] = useState(false);

  // Wrap snap to track the in-flight state so the button shows progress and is
  // guarded against double-clicks. Works whether or not the live stream is
  // running (the backend arms the camera on demand for long-exposure snaps).
  const handleSnap = useCallback(
    async (fileName, format) => {
      if (isSnapping) return;
      setIsSnapping(true);
      try {
        await onSnap(fileName, format);
      } finally {
        setIsSnapping(false);
      }
    },
    [isSnapping, onSnap],
  );

  // Wrap snap & download to show a one-time Fiji hint for TIFF files, and to
  // track the in-flight state (see handleSnap).
  const handleSnapAndDownload = useCallback(
    async (fileName, format) => {
      if (isSnapping) return;
      // Show the hint only on the very first TIFF snap & download
      if (format === 1 && !localStorage.getItem("fijiHintShown")) {
        setFijiInfoOpen(true);
        localStorage.setItem("fijiHintShown", "1");
      }
      setIsSnapping(true);
      try {
        await onSnapAndDownload(fileName, format);
      } finally {
        setIsSnapping(false);
      }
    },
    [isSnapping, onSnapAndDownload],
  );

  // Separate format options for snap and record
  const snapFormatOptions = [
    { value: 1, label: t("TIFF (Default)") },
    { value: 5, label: "PNG" },
    { value: 6, label: t("JPG") },
  ];

  const recordFormatOptions = [
    { value: 4, label: t("MP4 (Default)") },
    { value: 1, label: t("TIFF (every frame)") },
    { value: 3, label: t("ZARR (every frame)") },
  ];

  // Get stream stats from Redux (includes fps which indicates active frames)
  const liveStreamState = useSelector(liveStreamSlice.getLiveStreamState);
  const liveViewState = useSelector(liveViewSlice.getLiveViewState);

  const snapFormat = liveViewState.snapFormat || 1;
  const recordFormat = liveViewState.recordFormat || 4;

  // Use Redux state as source of truth for stream status
  const isLiveViewActive = liveViewState.isStreamRunning;
  // Set as soon as a cancel request goes out, so both Cancel buttons (here and
  // on the image overlay) disable together.
  const snapCancelling = liveViewState.snapCancelling;

  // One Snap button: the format select and the download toggle decide what
  // actually happens, so the user is not choosing between near-identical
  // buttons on every capture.
  const handleSnapClick = useCallback(() => {
    if (downloadSnap) {
      handleSnapAndDownload(snapFileName, snapFormat);
    } else {
      handleSnap(snapFileName, snapFormat);
    }
  }, [
    downloadSnap,
    handleSnap,
    handleSnapAndDownload,
    snapFileName,
    snapFormat,
  ]);

  // Record a fixed-length clip and download it in one click (the video
  // counterpart of Snap & Download). The countdown doubles as the busy state.
  const handleRecordAndDownload = useCallback(async () => {
    if (clipRemaining > 0 || !onRecordAndDownload) return;
    const seconds = Math.max(1, Number(clipSeconds) || 5);
    setClipRemaining(seconds);
    const ticker = setInterval(
      () => setClipRemaining((s) => (s > 1 ? s - 1 : 0)),
      1000,
    );
    try {
      await onRecordAndDownload(snapFileName, recordFormat, seconds);
    } finally {
      clearInterval(ticker);
      setClipRemaining(0);
    }
  }, [
    clipRemaining,
    clipSeconds,
    onRecordAndDownload,
    snapFileName,
    recordFormat,
  ]);

  // One Record button covering all four combinations that used to need three
  // buttons plus a clip-length field: manual vs. auto-stop, download vs. not.
  const handleRecordClick = useCallback(() => {
    if (isRecording) {
      if (downloadRecording) {
        onStopRecordAndDownload();
      } else {
        onStopRecord();
      }
      return;
    }
    const seconds = Number(clipSeconds) || 0;
    if (seconds > 0 && downloadRecording) {
      // Timed clip that downloads itself; the backend-side stop is handled by
      // the timed helper, which is the only path that also downloads.
      handleRecordAndDownload();
      return;
    }
    if (seconds > 0) {
      // Timed clip without download: start now, stop ourselves after `seconds`.
      onStartRecord(snapFileName, recordFormat);
      setClipRemaining(seconds);
      const ticker = setInterval(
        () => setClipRemaining((s) => (s > 1 ? s - 1 : 0)),
        1000,
      );
      setTimeout(() => {
        clearInterval(ticker);
        setClipRemaining(0);
        onStopRecord();
      }, seconds * 1000);
      return;
    }
    onStartRecord(snapFileName, recordFormat);
  }, [
    isRecording,
    downloadRecording,
    clipSeconds,
    handleRecordAndDownload,
    onStartRecord,
    onStopRecord,
    onStopRecordAndDownload,
    snapFileName,
    recordFormat,
  ]);

  // TIFF and ZARR take every frame of the camera: show the rate and lost frames, and after the
  // recording what it ended with.
  const [cameras, setCameras] = useState({});
  useEffect(() => {
    let cancelled = false;
    const load = () =>
      apiRecordingControllerGetRecordingStatus()
        .then((status) => !cancelled && setCameras(status.cameras || {}))
        .catch(() => {});
    load();
    const timer = isRecording ? setInterval(load, 1000) : null;
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [isRecording]);

  // Ensure defaults are set on component mount
  useEffect(() => {
    if (!liveViewState.snapFormat) {
      dispatch(liveViewSlice.setSnapFormat(1));
    }
    if (!liveViewState.recordFormat) {
      dispatch(liveViewSlice.setRecordFormat(4));
    }
  }, [dispatch, liveViewState.snapFormat, liveViewState.recordFormat]);

  // Periodic status check to keep Redux in sync with backend
  // This catches cases where backend state changes without frontend knowledge
  const checkLiveViewStatus = useCallback(async () => {
    try {
      const active = await apiViewControllerGetLiveViewActive();

      // Only update Redux if state differs from backend
      if (active !== liveViewState.isStreamRunning) {
        console.log(
          `[StreamControls] Backend status mismatch detected. Backend: ${active}, Frontend: ${liveViewState.isStreamRunning}`,
        );
        dispatch(liveViewSlice.setIsStreamRunning(active));
      }
    } catch (error) {
      console.warn("[StreamControls] Failed to check live view status:", error);
    }
  }, [liveViewState.isStreamRunning, dispatch]);

  // Periodic sync every 5 seconds to catch any state drift
  useEffect(() => {
    const interval = setInterval(checkLiveViewStatus, 5000);
    return () => clearInterval(interval);
  }, [checkLiveViewStatus]);

  // Move Z-axis handler
  const moveZAxis = useCallback((distance) => {
    apiPositionerControllerMovePositioner({
      axis: "Z",
      dist: distance,
      isAbsolute: false,
    })
      .then((response) => {
        console.log(`Moved Z-axis by ${distance}:`, response);
      })
      .catch((error) => {
        console.error(`Error moving Z-axis by ${distance}:`, error);
      });
  }, []);

  // Keyboard event handler for Z-axis control
  useEffect(() => {
    const handleKeyDown = (event) => {
      // Only handle if not typing in an input field
      if (
        event.target.tagName === "INPUT" ||
        event.target.tagName === "TEXTAREA"
      ) {
        return;
      }

      // Don't intercept browser zoom shortcuts (Cmd/Ctrl + Plus/Minus)
      if (
        (event.metaKey || event.ctrlKey) &&
        (event.key === "+" || event.key === "-" || event.key === "=")
      ) {
        return; // Let browser handle zoom
      }

      switch (event.key) {
        case "+":
        case "=": // Also handle = key (same physical key as + without shift)
          event.preventDefault();
          moveZAxis(10); // Move up 10 steps
          break;
        case "-":
        case "_": // Also handle _ key (same physical key as - with shift)
          event.preventDefault();
          moveZAxis(-10); // Move down 10 steps
          break;
        case ".":
        case ">": // Also handle > key (same physical key as . with shift)
          event.preventDefault();
          moveZAxis(100); // Move up 100 steps
          break;
        case ",":
        case "<": // Also handle < key (same physical key as , with shift)
          event.preventDefault();
          moveZAxis(-100); // Move down 100 steps
          break;
        default:
          break;
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [moveZAxis]);

  // Handle start stream
  const handleStartStream = useCallback(async () => {
    if (!isLiveViewActive) {
      await onToggleStream();
      // Status will be updated by the toggleStream function in LiveView.js
    }
  }, [isLiveViewActive, onToggleStream]);

  // Handle stop stream
  const handleStopStream = useCallback(async () => {
    if (isLiveViewActive) {
      await onToggleStream();
      // Status will be updated by the toggleStream function in LiveView.js
    }
  }, [isLiveViewActive, onToggleStream]);

  // Render stream controls with editable image name and icon buttons
  return (
    <Box
      sx={{
        display: "flex",
        flexDirection: "column",
        gap: 2,
        width: "100%",
      }}
    >
      {/* Camera: everything that sets up the image in one card — stream
          on/off, the everyday detector parameters, presets, and one Settings
          dialog for the full camera parameter tree plus stream encoding. */}
      <Box
        component="fieldset"
        data-tour="stream-controls"
        sx={{
          border: 1,
          borderColor: "divider",
          borderRadius: 1,
          p: 2,
          display: "flex",
          flexDirection: "column",
          gap: 1.5,
        }}
      >
        <Box
          component="legend"
          sx={{
            display: "flex",
            alignItems: "center",
            gap: 0.5,
            px: 1,
          }}
        >
          <PhotoCamera fontSize="small" sx={{ color: "text.secondary" }} />
          <Typography variant="subtitle1" sx={{ fontWeight: "medium" }}>
            {t("Camera")}
          </Typography>
        </Box>

        <Box
          sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}
        >
          <Tooltip
            arrow
            title={
              isLongExposure && !isLiveViewActive
                ? t("Exposure is {exposureMs} ms (> {longExposureThresholdMs} ms), too long for a live stream: use Snap instead. Starting anyway works, but very slowly.", {
                    exposureMs: Math.round(exposureMs),
                    longExposureThresholdMs,
                  })
                : isLiveViewActive
                  ? t("Stop the live stream")
                  : t("Start the live stream")
            }
          >
            <span>
              <Button
                variant="contained"
                color={
                  isLiveViewActive
                    ? "error"
                    : isLongExposure
                      ? "warning"
                      : "success"
                }
                size="small"
                onClick={isLiveViewActive ? handleStopStream : handleStartStream}
                startIcon={isLiveViewActive ? <Stop /> : <PlayArrow />}
                sx={{ width: 150, whiteSpace: "nowrap" }}
              >
                {isLiveViewActive
                  ? t("Stop stream")
                  : isLongExposure
                    ? t("Start anyway")
                    : t("Start stream")}
              </Button>
            </span>
          </Tooltip>

          <FormControlLabel
            control={
              <Switch
                checked={showHistogram}
                onChange={(e) =>
                  dispatch(liveStreamSlice.setShowHistogram(e.target.checked))
                }
                size="small"
                color="success"
              />
            }
            label={t("Histogram")}
            sx={{ ml: 1 }}
          />

          <Tooltip arrow title={t("Heat map of the sharpness across the field, with a guide through the FRAME's alignment screws (JPEG stream)")}>
            <FormControlLabel
              control={
                <Switch
                  checked={!!liveStreamState.showSharpnessMap}
                  onChange={(e) =>
                    dispatch(liveStreamSlice.setShowSharpnessMap(e.target.checked))
                  }
                  size="small"
                  color="success"
                />
              }
              label={t("Alignment")}
            />
          </Tooltip>

          <Tooltip
            arrow
            title={t("All camera parameters (black level, trigger, cooling, …) and the live-stream format, compression and display range")}
          >
            <Button
              variant="outlined"
              size="small"
              onClick={() => setSettingsOpen(true)}
              sx={{ ml: "auto" }}
              startIcon={<Settings />}
              data-tour="stream-settings-button"
            >
              {t("Settings")}
            </Button>
          </Tooltip>
        </Box>

        {showDetectorParameters && (
          <Box data-tour="camera-controls">
            <DetectorParameters
              hostIP={hostIP}
              hostPort={hostPort}
              refreshKey={paramsRefresh}
            />
          </Box>
        )}

        {/* Named bundles of objective + exposure + gain + stream settings. */}
        <StreamPresets />
      </Box>

      {/* Recording Controls Section */}
      <Box
        component="fieldset"
        data-tour="capture-controls"
        sx={{
          border: 1,
          borderColor: "divider",
          borderRadius: 1,
          p: 2,
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 2,
        }}
      >
        <Box
          component="legend"
          sx={{
            display: "flex",
            alignItems: "center",
            gap: 0.5,
            px: 1,
            gridColumn: "1 / -1",
          }}
        >
          <Videocam fontSize="small" sx={{ color: "text.secondary" }} />
          <Typography variant="subtitle1" sx={{ fontWeight: "medium" }}>
            {t("Capture")}
          </Typography>
        </Box>
        {/* Common Description field - in the capture box, above Snap and Record */}
        <FormControl fullWidth size="small" sx={{ gridColumn: "1 / -1" }}>
          <TextField
            label={t("Description (Snap & Recording)")}
            size="small"
            placeholder={t("e.g., sample-001, z-stack-start")}
            value={snapFileName}
            onChange={(e) => {
              // Only allow alphanumeric, underscore, hyphen, and dot
              const sanitized = e.target.value.replace(/[^a-zA-Z0-9_.-]/g, "");
              setSnapFileName(sanitized);
            }}
            disabled={isSnapping}
            inputProps={{
              pattern: "[a-zA-Z0-9_.-]*",
              maxLength: 100,
            }}
            fullWidth
          />
          <FormHelperText>
            {t("Optional. Applies to both snapshots and recordings. Format: ISO8601_DetectorName_Description")}
          </FormHelperText>
        </FormControl>

        {/* Snap row — one button. The format select and the "download when
            finished" toggle carry the variation that used to be spread across
            separate Snap / Snap & Download buttons. */}
        <Box
          sx={{
            gridColumn: "1 / -1",
            display: "flex",
            gap: 1,
            alignItems: "center",
            flexWrap: "wrap",
          }}
        >
          <Typography
            variant="body2"
            sx={{ fontWeight: "medium", minWidth: 60 }}
          >
            {t("Snap:")}
          </Typography>
          <FormControl size="small" sx={{ width: 160 }}>
            <InputLabel id="snap-format-label">{t("Format")}</InputLabel>
            <Select
              labelId="snap-format-label"
              id="snap-format-select"
              value={snapFormat}
              label={t("Format")}
              onChange={(e) =>
                dispatch(liveViewSlice.setSnapFormat(e.target.value))
              }
              disabled={isSnapping}
            >
              {snapFormatOptions.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>
                  {opt.label}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <Button
            variant="contained"
            color="primary"
            size="small"
            onClick={handleSnapClick}
            startIcon={
              isSnapping ? (
                <CircularProgress size={16} color="inherit" />
              ) : (
                <CameraAlt />
              )
            }
            disabled={isSnapping}
            sx={{ whiteSpace: "nowrap", height: 40, minHeight: 40, width: 150 }}
          >
            {isSnapping ? t("Capturing…") : t("Snap")}
          </Button>

          {/* Cancel appears only while a capture is running, so it never adds
              to the resting button count. Aborts the exposure on the camera
              rather than waiting it out. */}
          {isSnapping && onCancelSnap && (
            <Button
              variant="outlined"
              color="error"
              size="small"
              onClick={onCancelSnap}
              disabled={snapCancelling}
              sx={{ whiteSpace: "nowrap", height: 40, minHeight: 40 }}
            >
              {snapCancelling ? t("Cancelling…") : t("Cancel")}
            </Button>
          )}

          <FormControlLabel
            control={
              <Switch
                checked={downloadSnap}
                onChange={(e) => setDownloadSnap(e.target.checked)}
                size="small"
              />
            }
            label={t("Download when finished")}
            sx={{ ml: 0.5 }}
          />
        </Box>

        {/* Record row — Record/Stop is one toggle; "Auto-stop after" turns it
            into a fixed-length clip instead of needing its own button. */}
        <Box
          sx={{
            gridColumn: "1 / -1",
            display: "flex",
            gap: 1,
            alignItems: "center",
            flexWrap: "wrap",
          }}
        >
          <Typography
            variant="body2"
            sx={{ fontWeight: "medium", minWidth: 60 }}
          >
            {t("Record:")}
          </Typography>
          <FormControl size="small" sx={{ width: 160 }}>
            <InputLabel id="record-format-label">{t("Format")}</InputLabel>
            <Select
              labelId="record-format-label"
              id="record-format-select"
              value={recordFormat}
              label={t("Format")}
              onChange={(e) =>
                dispatch(liveViewSlice.setRecordFormat(e.target.value))
              }
              disabled={!isLiveViewActive || isRecording}
            >
              {recordFormatOptions.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>
                  {opt.label}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <Tooltip
            arrow
            title={
              !isLiveViewActive
                ? t("Recording needs a running live stream")
                : isRecording
                  ? t("Stop the recording")
                  : Number(clipSeconds) > 0
                    ? t("Record a {clipSeconds} s clip and stop automatically", { clipSeconds: Math.round(Number(clipSeconds)) })
                    : t("Record until you press Stop")
            }
          >
            <span>
              <Button
                variant="contained"
                color={isRecording ? "error" : "primary"}
                size="small"
                onClick={handleRecordClick}
                startIcon={
                  isRecording ? <StopIcon /> : <FiberManualRecord />
                }
                disabled={!isLiveViewActive || clipRemaining > 0}
                sx={{
                  whiteSpace: "nowrap",
                  height: 40,
                  minHeight: 40,
                  width: 150,
                  ...(isRecording && {
                    animation: "blinker 1.5s linear infinite",
                    "@keyframes blinker": { "50%": { opacity: 0.6 } },
                  }),
                }}
              >
                {clipRemaining > 0
                  ? t("Recording {clipRemaining}s", { clipRemaining })
                  : isRecording
                    ? t("Stop")
                    : t("Record")}
              </Button>
            </span>
          </Tooltip>

          <TextField
            label={t("Auto-stop (s)")}
            type="number"
            size="small"
            value={clipSeconds}
            onChange={(e) => setClipSeconds(e.target.value)}
            inputProps={{ min: 0, max: 600, step: 1 }}
            disabled={isRecording || clipRemaining > 0}
            helperText={t("0 = manual")}
            sx={{ width: 120 }}
          />

          <FormControlLabel
            control={
              <Switch
                checked={downloadRecording}
                onChange={(e) => setDownloadRecording(e.target.checked)}
                size="small"
              />
            }
            label={t("Download when finished")}
            sx={{ ml: 0.5 }}
          />
        </Box>

        {recordFormat !== 4 && (
          <Box sx={{ gridColumn: "1 / -1" }}>
            {Object.entries(cameras).map(([name, status]) => (
              <RecordingStatusLine key={name} status={status} />
            ))}
          </Box>
        )}

        {/* Status line: one place for the long-exposure / stream-off hint and
            the link to the saved files, instead of a standalone button. */}
        <Box
          sx={{
            gridColumn: "1 / -1",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 2,
            flexWrap: "wrap",
          }}
        >
          <Typography
            variant="caption"
            color={
              isLongExposure && !isSnapping ? "warning.main" : "text.secondary"
            }
            sx={{ flex: 1, minWidth: 220 }}
          >
            {isSnapping
              ? t("Capturing… the camera is armed on demand; progress and Cancel are shown on the image above.")
              : isLongExposure
                ? t("Long-exposure mode: exposure is {exposureMs} ms (> {longExposureThresholdMs} ms), so live streaming is off. Snap arms the camera, waits one full exposure and shows the frame above.", { exposureMs: Math.round(exposureMs), longExposureThresholdMs })
                : !isLiveViewActive
                  ? t("Stream is off — Snap still arms the camera on demand and captures a single frame.")
                  : ""}
          </Typography>
          <Button
            variant="text"
            size="small"
            disabled={!lastCapturePath}
            onClick={onGoToFolder}
          >
            {t("Open capture folder")}
          </Button>
        </Box>
      </Box>

      {/* Stream Control Overlay as Dialog */}
      {/* One-time Fiji info dialog shown on first TIFF snap & download */}
      <Dialog open={fijiInfoOpen} onClose={() => setFijiInfoOpen(false)}>
        <DialogTitle>{t("Open TIFF files with Fiji / ImageJ")}</DialogTitle>
        <DialogContent>
          <DialogContentText>
            {t("The downloaded TIFF image has 16 bits. Most picture viewers show it black or washed out because they cannot scale 16-bit data.")}
            <br />
            <br />
            {t("Open it with")}{" "}
            <strong>
              <a
                href="https://fiji.sc"
                target="_blank"
                rel="noopener noreferrer"
              >
                Fiji / ImageJ
              </a>
            </strong>
            {t(", which scales brightness and contrast for you.")}
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setFijiInfoOpen(false)} variant="contained">
            {t("Got it")}
          </Button>
        </DialogActions>
      </Dialog>

      <CameraSettingsDialog
        open={settingsOpen}
        onClose={() => {
          setSettingsOpen(false);
          setParamsRefresh((n) => n + 1);
        }}
        streamPanel={
          <StreamControlOverlay
            featureSupport={NO_HUD.featureSupport}
            isWebGL={NO_HUD.isWebGL}
            imageSize={NO_HUD.imageSize}
            viewTransform={NO_HUD.viewTransform}
            forceExpanded={true}
          />
        }
      />
    </Box>
  );
}
