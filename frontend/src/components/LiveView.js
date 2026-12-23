import React, { useState, useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";
import {
  Box,
  Tabs,
  Tab,
  Button,
  Typography,
  IconButton,
  Drawer,
  useMediaQuery,
} from "@mui/material";
import MenuIcon from "@mui/icons-material/Menu";
import ChevronRightIcon from "@mui/icons-material/ChevronRight";
import CenterFocusStrongIcon from "@mui/icons-material/CenterFocusStrong";
import LightModeIcon from "@mui/icons-material/LightMode";
import VisibilityIcon from "@mui/icons-material/Visibility";
import SensorsIcon from "@mui/icons-material/Sensors";
import GridOnIcon from "@mui/icons-material/GridOn";
import ControlCameraIcon from "@mui/icons-material/ControlCamera";
import PhotoCameraIcon from "@mui/icons-material/PhotoCamera";
import TuneIcon from "@mui/icons-material/Tune";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import StopIcon from "@mui/icons-material/Stop";
import CameraAltIcon from "@mui/icons-material/CameraAlt";
import PlaylistPlayIcon from "@mui/icons-material/PlaylistPlay";
import useDeviceProfile from "../hooks/useDeviceProfile";
import TouchControlDock from "./touch/TouchControlDock.jsx";
import TouchStagePanel from "./touch/TouchStagePanel.jsx";
import AxisControl from "./AxisControl.jsx";
import JoystickControl from "./JoystickControl.jsx";
import VirtualJoystickControl from "./VirtualJoystickControl.js";
import AutofocusController from "./AutofocusController";
import StreamControls from "./StreamControls";
import IlluminationController from "./IlluminationController";
import CanPowerControl from "./CanPowerControl.jsx";
import FunctionPanel from "./FunctionPanel.jsx";
import apiLiveViewControllerStartLiveView from "../backendapi/apiLiveViewControllerStartLiveView";
import apiViewControllerGetLiveViewActive from "../backendapi/apiViewControllerGetLiveViewActive";
import apiLiveViewControllerGetLongExposureInfo from "../backendapi/apiLiveViewControllerGetLongExposureInfo";
import {
  apiRecordingControllerStartSnap,
  apiRecordingControllerGetSnapStatus,
  apiRecordingControllerCancelSnap,
} from "../backendapi/apiRecordingControllerSnapJob";
import { showSnapPreview } from "../utils/snapPreview";
import ObjectiveSwitcher from "./ObjectiveSwitcher";
import DetectorTriggerController from "./DetectorTriggerController";
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import * as liveStreamSlice from "../state/slices/LiveStreamSlice.js";
import { selectHasController } from "../state/slices/BackendCapabilitiesSlice";
import { setNotification } from "../state/slices/NotificationSlice";
import LiveViewControlWrapper from "../axon/LiveViewControlWrapper.js";
import ExtendedLEDMatrixController from "./ExtendedLEDMatrixController.jsx";
import AufgabenMacros from "./aufgaben/AufgabenMacros.jsx";
import DetectorParameters from "./DetectorParameters";
import TravelLimitsNote from "./TravelLimitsNote";
import CameraHealthBanner from "./CameraHealthBanner";
import DetectorStreamToggle from "./DetectorStreamToggle.jsx";
import { stopLiveStreams } from "../utils/liveDetector";
import { useT } from "../i18n";

/*
<ImageViewport
            detectors={detectors}
            activeTab={activeTab}
            imageUrls={imageUrls}
            pollImageUrl={pollImageUrl}
            showHistogram={showHistogram}
            histogramActive={histogramActive}
            histogramX={histogramX}
            histogramY={histogramY}
            histogramData={histogramData}
            chartOptions={chartOptions}
            pixelSize={pixelSize}
            minVal={minVal}
            maxVal={maxVal}
            onRangeChange={handleRangeChange}
            onRangeCommit={handleRangeCommit}
            onMove={moveStage}
          />*/

export default function LiveView({ setFileManagerInitialPath }) {
  const t = useT();
  // Redux dispatcher
  const dispatch = useDispatch();

  // Get connection settings from Redux
  const { ip: hostIP, apiPort: hostPort } = useSelector(
    getConnectionSettingsState,
  );

  // Access global Redux state
  const liveViewState = useSelector(liveViewSlice.getLiveViewState);
  // only these two: this page holds every panel and is drawn again with what it reads
  const imageFormat = useSelector((state) => liveStreamSlice.getLiveStreamState(state).imageFormat);
  const perDetectorSettings = useSelector((state) => liveStreamSlice.getLiveStreamState(state).perDetectorSettings);
  const hasObjectiveController = useSelector(
    selectHasController("ObjectiveController"),
  );
  const hasLEDMatrixController = useSelector(
    selectHasController("LEDMatrixController"),
  );

  // Track if auto-start has been attempted to prevent re-triggering on format changes
  const autoStartAttemptedRef = React.useRef(false);

  // Debug log to verify persisted stream format (only on mount)
  useEffect(() => {
    console.log("[LiveView] Mounted with stream state:", {
      imageFormat,
      isStreamRunning: liveViewState.isStreamRunning,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []); // Empty dependency array = only run once on mount

  // Use Redux state instead of local state
  const detectors = liveViewState.detectors;
  const activeTab = liveViewState.activeTab;
  const lastCapturePath =
    liveViewState.lastCapturePath || liveViewState.lastSnapPath; // compatibility with persisted old key
  const isStreamRunning = liveViewState.isStreamRunning;
  // Long-exposure mode: streaming is disabled above the threshold, snap-only.
  const isLongExposure = liveViewState.isLongExposure;
  const longExposureThresholdMs = liveViewState.longExposureThresholdMs || 2000;
  const exposureMs = liveViewState.exposureMs || 0;

  // Keep some local state for now (these may need their own slices later)
  const [isRecording, setIsRecording] = useState(false);

  // Stage control tabs state
  const [stageControlTab, setStageControlTab] = useState(0); // 0 = Multiple Axis View, 1 = Joystick Control

  // Compact (phone / Pi touchscreen / narrow window): the stream stays on
  // screen and the controls dock beside or below it (see the early return
  // below). The side-panel layout further down is the desktop layout.
  const { compactLayout, isPortrait, widthClass } = useDeviceProfile();

  // Responsive design: collapsible right panel for mobile
  const isMobile = useMediaQuery("(max-width:600px)");
  const [rightPanelOpen, setRightPanelOpen] = useState(!isMobile);

  const showNotification = (message, type = "success") => {
    dispatch(setNotification({ message, type, autoHideDuration: 3000 }));
  };

  const formatLabels = {
    1: "TIFF",
    3: "ZARR",
    4: "MP4",
    5: "PNG",
    6: "JPG",
  };

  /* min/max - disabled auto-windowing to allow manual control via slider */
  // Commented out to prevent overriding manual slider settings
  /*
  useEffect(() => {
    (async () => {
      try {
        const r = await fetch(
          `${hostIP}:${hostPort}/imswitch/api/HistogrammController/minmaxvalues`
        );
        if (!r.ok) return;
        const d = await r.json();
        // Update Redux state instead of local state
        dispatch(liveStreamSlice.setMinVal(d.minVal || 0));
        dispatch(liveStreamSlice.setMaxVal(d.maxVal || 65535));
      } catch {}
    })();
  }, [hostIP, hostPort, dispatch]);
  */

  /* Check if stream is running and auto-start if not active (only on initial mount or connection change) */
  useEffect(() => {
    // Reset auto-start flag when connection changes
    autoStartAttemptedRef.current = false;
  }, [hostIP, hostPort]);

  useEffect(() => {
    // Once, and only when the camera list is known: the stream must start on
    // the selected camera, since the live view shows only that camera's frames.
    if (autoStartAttemptedRef.current || detectors.length === 0) return;
    autoStartAttemptedRef.current = true;

    (async () => {
      try {
        const isActive = await apiViewControllerGetLiveViewActive();
        dispatch(liveViewSlice.setIsStreamRunning(isActive));

        // Long exposures (>2 s by default) produce frames far slower than the
        // stream worker's grab timeout, so an auto-started stream would just
        // churn on stale frames. Ask the backend first and leave the stream off
        // in that case — Snap still works and arms the camera on demand.
        const exposureInfo = await apiLiveViewControllerGetLongExposureInfo();
        dispatch(liveViewSlice.setLongExposureInfo(exposureInfo));

        // Auto-start stream if not already running (improves first-time UX)
        if (!isActive && !exposureInfo.isLongExposure) {
          console.log("[LiveView] Stream not active, auto-starting...");
          try {
            const protocol = imageFormat || "jpeg";
            await apiLiveViewControllerStartLiveView(
              detectors[activeTab] || null,
              protocol,
            );
            dispatch(liveViewSlice.setIsStreamRunning(true));
            console.log(`[LiveView] Auto-started ${protocol} stream`);
          } catch (error) {
            console.error("[LiveView] Failed to auto-start stream:", error);
          }
        } else if (!isActive && exposureInfo.isLongExposure) {
          console.log(
            `[LiveView] Skipping auto-start: exposure ${exposureInfo.exposureMs} ms ` +
              `exceeds ${exposureInfo.thresholdMs} ms — use Snap instead.`,
          );
        }
      } catch (error) {
        console.error("[LiveView] Failed to check stream status:", error);
      }
    })();
  }, [
    hostIP,
    hostPort,
    detectors,
    activeTab,
    dispatch,
    imageFormat,
  ]);

  /* Track exposure changes so long-exposure mode follows the user's edits.
     The backend already stops a running stream when the exposure crosses the
     threshold (SettingsController.setDetectorExposureTime); this keeps the UI's
     Start button and hints in sync with that. */
  const detectorExposure = useSelector(
    (state) => state.detectorParametersState?.parameters?.exposure,
  );
  // Previous exposure, so we can tell a real user-driven crossing of the
  // threshold from the first value we ever see. Without this, mounting with an
  // already-long exposure would look like a crossing and stop a stream the user
  // had deliberately forced on.
  const prevExposureRef = React.useRef(null);
  useEffect(() => {
    const nextExposureMs = Number(detectorExposure);
    if (!Number.isFinite(nextExposureMs) || nextExposureMs <= 0) return;

    const previousExposureMs = prevExposureRef.current;
    prevExposureRef.current = nextExposureMs;
    if (previousExposureMs === nextExposureMs) return;

    const isLongNow = nextExposureMs > longExposureThresholdMs;
    dispatch(
      liveViewSlice.setLongExposureInfo({
        exposureMs: nextExposureMs,
        thresholdMs: longExposureThresholdMs,
        isLongExposure: isLongNow,
      }),
    );

    // Only on an actual crossing: the backend has just stopped the stream in
    // SettingsController.setDetectorExposureTime, so mirror that here.
    const crossedIntoLongExposure =
      isLongNow &&
      previousExposureMs !== null &&
      previousExposureMs <= longExposureThresholdMs;
    if (crossedIntoLongExposure && isStreamRunning) {
      dispatch(liveViewSlice.setIsStreamRunning(false));
      showNotification(
        t("Exposure {nextExposureMs} ms exceeds {longExposureThresholdMs} ms — live stream stopped. Use Snap to capture.", { nextExposureMs, longExposureThresholdMs }),
        "info",
      );
    }
    // isStreamRunning/showNotification are read from the current render on
    // purpose; adding them as deps would re-fire this on every stream toggle.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [detectorExposure, longExposureThresholdMs, dispatch]);

  /* handlers */
  // Note: Range handling now done directly in Redux dispatch - old handlers removed

  const toggleStream = async () => {
    const shouldStart = !isStreamRunning;

    try {
      if (shouldStart) {
        const protocol = imageFormat || "jpeg";

        console.log(
          `Starting ${protocol} stream (imageFormat: ${imageFormat})`,
        );

        const detectorName = detectors[activeTab] || null;
        const savedParams =
          detectorName && perDetectorSettings[detectorName];
        const overrideParams =
          savedParams && savedParams.protocol === protocol ? savedParams : null;

        // Clicking Start is an explicit request, so force past the
        // long-exposure block the backend applies to auto-start. The stream
        // will be slow, but the user asked for it.
        const result = await apiLiveViewControllerStartLiveView(
          detectorName,
          protocol,
          overrideParams,
          isLongExposure,
        );
        console.log(`Started ${protocol} stream for detector: ${detectorName}`);

        if (result?.status === "long_exposure") {
          // Only reachable if the backend refused despite force (older backend)
          showNotification(
            result.message || t("Live streaming is disabled at this exposure."),
            "warning",
          );
          dispatch(liveViewSlice.setIsStreamRunning(false));
          return;
        }

        if (result?.params && detectorName) {
          dispatch(
            liveStreamSlice.updateDetectorSettings({
              detectorName,
              settings: result.params,
            }),
          );
        }
      } else {
        // Every camera's stream, after a camera switch still running
        await stopLiveStreams(dispatch);
        console.log("Stopped stream");
      }

      // Update Redux state
      dispatch(liveViewSlice.setIsStreamRunning(shouldStart));
    } catch (error) {
      console.error("Error toggling stream:", error);
      // Fallback: try to update state anyway for UI consistency
      dispatch(liveViewSlice.setIsStreamRunning(shouldStart));
    }
  };
  function deriveCapturePaths(data) {
    const normalizedRelativeFilePath = data.relativeFilePath
      ? `/${String(data.relativeFilePath).replace(/^\/+/, "")}`
      : null;
    if (normalizedRelativeFilePath) {
      const fileName = normalizedRelativeFilePath.split("/").pop() || "";
      const folderPath = getFolderPath(normalizedRelativeFilePath);
      return { folderPath, filePath: normalizedRelativeFilePath, fileName };
    }

    const folderPath = `/${data.relativePath}`;
    const fullPath = String(data.fullPath || "").replace(/\\/g, "/");
    const fileName = fullPath ? fullPath.split("/").pop() : "";
    const filePath = fileName ? `${folderPath}/${fileName}` : folderPath;
    return { folderPath, filePath, fileName };
  }

  // Poll interval for a running snap job. The countdown/progress bar is driven
  // locally, so this only has to be often enough to pick up completion
  // promptly — not often enough to animate anything.
  const SNAP_POLL_INTERVAL_MS = 400;

  async function runSnap(fileName, format) {
    // With the stream stopped the viewport has no frames to draw, so ask the
    // backend to send the captured frame back as a PNG preview. It is built
    // from the same exposure that was saved — no second acquisition, which
    // matters when one frame takes tens of seconds.
    const wantPreview = !isStreamRunning;

    // Local estimate so the countdown starts the instant the user clicks,
    // before the backend has answered. Replaced by the backend's own estimate
    // once startSnap returns (it knows the detector's real exposure).
    dispatch(
      liveViewSlice.startSnap({ expectedMs: Math.max(exposureMs, 0) + 1500 }),
    );

    try {
      // Returns as soon as the job is queued — the exposure runs on a backend
      // worker thread, so a 60 s capture no longer holds the request open.
      const job = await apiRecordingControllerStartSnap({
        fileName: fileName ?? "",
        saveFormat: format,
        returnPreview: wantPreview,
      });
      dispatch(liveViewSlice.updateSnapJob(job));

      const data = await pollSnapJob(job.jobId);
      if (data === null) return null; // cancelled or failed; already reported

      const { filePath } = deriveCapturePaths(data);
      dispatch(liveViewSlice.setLastCapturePath(filePath)); // Store latest capture path
      if (wantPreview && data.previewImage) {
        showSnapPreview(data.previewImage);
      }
      const label = formatLabels[format] || t("Unknown");
      showNotification(t("Image saved ({label})", { label }), "success");
      return data;
    } catch (error) {
      console.error("Snap failed:", error);
      showNotification(t("Snap failed"), "error");
      return null;
    } finally {
      dispatch(liveViewSlice.finishSnap());
    }
  }

  /* Poll a background snap job until it finishes. Resolves with the snap
     result, or null if the job was cancelled or errored (both already
     reported to the user). */
  async function pollSnapJob(jobId) {
    for (;;) {
      await new Promise((resolve) =>
        setTimeout(resolve, SNAP_POLL_INTERVAL_MS),
      );

      let state;
      try {
        state = await apiRecordingControllerGetSnapStatus(jobId);
      } catch (error) {
        // A dropped poll is not a failed capture — the job keeps running on
        // the backend, so retry rather than giving up on the exposure.
        console.warn("Snap status poll failed, retrying:", error);
        continue;
      }
      dispatch(liveViewSlice.updateSnapJob(state));

      if (state.status === "done") return state.result || {};
      if (state.status === "cancelled") {
        showNotification(t("Capture cancelled"), "info");
        return null;
      }
      if (state.status === "error" || state.status === "unknown") {
        showNotification(state.error || t("Snap failed"), "error");
        return null;
      }
    }
  }

  /* Abort a running capture. The backend stops the detector, which ends the
     integration instead of waiting the exposure out. */
  async function cancelSnap() {
    dispatch(liveViewSlice.setSnapCancelling(true));
    try {
      await apiRecordingControllerCancelSnap(liveViewState.snapJobId);
    } catch (error) {
      console.error("Failed to cancel snap:", error);
      showNotification(t("Could not cancel the capture"), "error");
      dispatch(liveViewSlice.setSnapCancelling(false));
    }
  }

  async function snap(fileName, format) {
    await runSnap(fileName, format);
  }

  async function snapAndDownload(fileName, format) {
    const data = await runSnap(fileName, format);
    if (!data) return;

    const { filePath, fileName: downloadedFileName } = deriveCapturePaths(data);
    const downloadUrl = `${hostIP}:${hostPort}/imswitch/api/FileManager/download${encodeURI(filePath)}`;

    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = downloadedFileName || "capture";
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    const label = formatLabels[format] || t("Unknown");
    showNotification(t("Image downloaded ({label})", { label }), "success");
  }

  function triggerDownload(filePath, fallbackFileName = "capture") {
    if (!filePath) return false;
    const normalizedFilePath = `/${String(filePath).replace(/^\/+/, "")}`;
    const downloadUrl = `${hostIP}:${hostPort}/imswitch/api/FileManager/download${encodeURI(normalizedFilePath)}`;
    const downloadedFileName =
      normalizedFilePath.split("/").pop() || fallbackFileName;

    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = downloadedFileName;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    return true;
  }

  function getFolderPath(path) {
    if (!path) return "/";
    const normalized = String(path).replace(/\\/g, "/");
    const looksLikeFile = /\/[^/]+\.[^/]+$/.test(normalized);
    if (!looksLikeFile) return normalized;
    const lastSlash = normalized.lastIndexOf("/");
    return lastSlash > 0 ? normalized.slice(0, lastSlash) : "/";
  }

  function handleGoToFolder() {
    if (lastCapturePath) {
      setFileManagerInitialPath(getFolderPath(lastCapturePath));
    }
  }
  const startRec = async (description, format) => {
    try {
      let url = `${hostIP}:${hostPort}/imswitch/api/RecordingController/startRecording?mSaveFormat=${format}`;
      // Add optional description if provided
      if (description && description.trim()) {
        url += `&fileName=${encodeURIComponent(description)}`;
      }
      const response = await fetch(url);
      if (!response.ok) {
        const reason = await response.json().catch(() => null);
        throw new Error(reason?.detail || `HTTP ${response.status}`);
      }
      setIsRecording(true);
      const label = formatLabels[format] || t("Unknown");
      showNotification(t("Recording started ({label})", { label }), "info");
    } catch (error) {
      console.error("Start recording failed:", error);
      showNotification(t("Recording start failed: {message}", { message: error.message }), "error");
    }
  };
  const stopRec = async () => {
    try {
      const response = await fetch(
        `${hostIP}:${hostPort}/imswitch/api/RecordingController/stopRecording`,
      );
      if (!response.ok) {
        throw new Error(t("Stop recording failed: {status}", { status: response.status }));
      }

      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }

      setIsRecording(false);

      const recordedPath = data?.relativeFilePath || data?.fullPath || null;
      if (recordedPath) {
        const { filePath } = deriveCapturePaths(data);
        dispatch(liveViewSlice.setLastCapturePath(filePath));
      }

      showNotification(t("Recording saved"), "success");
      return data;
    } catch (error) {
      console.error("Stop recording failed:", error);
      showNotification(t("Recording stop failed"), "error");
      return null;
    }
  };

  const stopRecAndDownload = async () => {
    const data = await stopRec();
    if (!data) return;

    const filePath = data.relativeFilePath || null;
    if (!filePath) {
      showNotification(
        t("Recording stopped, but no downloadable file was returned"),
        "warning",
      );
      return;
    }

    const downloaded = triggerDownload(filePath, "recording.mp4");
    if (downloaded) {
      showNotification(t("Recording downloaded"), "success");
    }
  };

  // One-shot "acquire a clip and hand me the file", the video counterpart of
  // Snap & Download: record for `durationSec`, then stop and download. Resolves
  // only once the file has been fetched so the button can show progress.
  const recordAndDownload = async (description, format, durationSec) => {
    const seconds = Math.max(1, Number(durationSec) || 5);
    try {
      let url = `${hostIP}:${hostPort}/imswitch/api/RecordingController/startRecording?mSaveFormat=${format}`;
      if (description && description.trim()) {
        url += `&fileName=${encodeURIComponent(description)}`;
      }
      const response = await fetch(url);
      if (!response.ok) {
        const reason = await response.json().catch(() => null);
        throw new Error(reason?.detail || `HTTP ${response.status}`);
      }
      setIsRecording(true);
      showNotification(t("Recording {seconds}s…", { seconds }), "info");
    } catch (error) {
      console.error("Timed recording failed to start:", error);
      showNotification(t("Recording start failed: {message}", { message: error.message }), "error");
      return;
    }

    await new Promise((resolve) => setTimeout(resolve, seconds * 1000));
    await stopRecAndDownload();
  };

  const streamControls = (
    <StreamControls
      hostIP={hostIP}
      hostPort={hostPort}
      showDetectorParameters={compactLayout}
      isStreamRunning={isStreamRunning}
      isLongExposure={isLongExposure}
      exposureMs={exposureMs}
      longExposureThresholdMs={longExposureThresholdMs}
      onCancelSnap={cancelSnap}
      onToggleStream={toggleStream}
      onSnap={snap}
      onSnapAndDownload={snapAndDownload}
      isRecording={isRecording}
      onStartRecord={startRec}
      onStopRecord={stopRec}
      onStopRecordAndDownload={stopRecAndDownload}
      onRecordAndDownload={recordAndDownload}
      onGoToFolder={handleGoToFolder}
      lastCapturePath={lastCapturePath}
    />
  );

  if (compactLayout) {
    const dockBeside = !isPortrait;
    const sections = [
      {
        key: "stage",
        label: t("Stage"),
        icon: <ControlCameraIcon fontSize="small" />,
        render: () => (
          <>
            <TouchStagePanel buttonSize={dockBeside ? 56 : 64} />
            <TravelLimitsNote />
          </>
        ),
      },
      {
        key: "light",
        label: t("Light"),
        icon: <LightModeIcon fontSize="small" />,
        render: () => (
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <IlluminationController hostIP={hostIP} hostPort={hostPort} />
            {hasLEDMatrixController && (
              <ExtendedLEDMatrixController hostIP={hostIP} hostPort={hostPort} />
            )}
          </Box>
        ),
      },
      {
        key: "camera",
        label: t("Camera"),
        icon: <PhotoCameraIcon fontSize="small" />,
        render: () => (
          <>
            <CameraHealthBanner sx={{ mb: 1 }} />
            {streamControls}
          </>
        ),
      },
      {
        key: "focus",
        label: t("Focus"),
        icon: <CenterFocusStrongIcon fontSize="small" />,
        render: () => (
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <CanPowerControl />
            <AutofocusController hostIP={hostIP} hostPort={hostPort} />
          </Box>
        ),
      },
      hasObjectiveController && {
        key: "objective",
        label: t("Lens"),
        icon: <VisibilityIcon fontSize="small" />,
        render: () => <ObjectiveSwitcher hostIP={hostIP} hostPort={hostPort} />,
      },
      {
        key: "more",
        label: t("More"),
        icon: <TuneIcon fontSize="small" />,
        render: () => (
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <AufgabenMacros
              wrap={(macros) => (
                <Box>
                  <Typography variant="subtitle2" gutterBottom>
                    {t("Macros")}
                  </Typography>
                  {macros}
                </Box>
              )}
            />
            <Box>
              <Typography variant="subtitle2" gutterBottom>
                {t("All axes · homing · absolute moves")}
              </Typography>
              <AxisControl hostIP={hostIP} hostPort={hostPort} />
            </Box>
            <Box>
              <Typography variant="subtitle2" gutterBottom>
                {t("Detector trigger")}
              </Typography>
              <DetectorTriggerController hostIP={hostIP} hostPort={hostPort} />
            </Box>
          </Box>
        ),
      },
    ].filter(Boolean);

    const isSnapping = liveViewState.isSnapping;
    return (
      <Box
        sx={{
          display: "flex",
          flexDirection: dockBeside ? "row" : "column",
          flex: 1,
          minWidth: 0,
          minHeight: 0,
          gap: 1,
          overflow: "hidden",
        }}
      >
        {/* stream column: detector picker, live image, quick actions */}
        <Box
          sx={{
            display: "flex",
            flexDirection: "column",
            gap: 0.75,
            minWidth: 0,
            minHeight: 0,
            ...(dockBeside ? { flex: 1 } : { flex: "0 0 auto" }),
          }}
        >
          <DetectorStreamToggle sx={{ flexShrink: 0 }} />

          <Box
            data-tour="live-view"
            sx={{
              position: "relative",
              minHeight: 0,
              ...(dockBeside ? { flex: 1 } : { height: "min(45vh, 75vw)" }),
            }}
          >
            <LiveViewControlWrapper fill />
          </Box>

          <Box sx={{ display: "flex", gap: 1, flexShrink: 0 }}>
            <Button
              variant={isStreamRunning ? "outlined" : "contained"}
              color={isStreamRunning ? "error" : "primary"}
              startIcon={isStreamRunning ? <StopIcon /> : <PlayArrowIcon />}
              onClick={toggleStream}
              sx={{ flex: 1 }}
            >
              {isStreamRunning ? t("Stop") : t("Live")}
            </Button>
            <Button
              variant="contained"
              color="secondary"
              startIcon={<CameraAltIcon />}
              onClick={() => snap("", liveViewState.snapFormat || 1)}
              disabled={isSnapping}
              sx={{ flex: 1 }}
            >
              {isSnapping ? t("Saving…") : t("Snap")}
            </Button>
          </Box>
        </Box>

        <TouchControlDock
          sections={sections}
          placement={dockBeside ? "side" : "bottom"}
          width={widthClass === "xs" || widthClass === "sm" ? 300 : 340}
          storageKey="imswitch-liveview-dock-tab"
        />
      </Box>
    );
  }

  return (
    <Box
      sx={{
        display: "flex",
        flex: 1,
        overflow: "hidden",
        position: "relative",
      }}
    >
      {/* LEFT - Main Content Area */}
      <Box
        sx={{
          width: isMobile ? "100%" : rightPanelOpen ? "60%" : "100%",
          height: "100%",
          display: "flex",
          paddingTop: 1,
          flexDirection: "column",
          boxSizing: "border-box",
          overflowY: "auto",
          transition: "width 0.3s ease",
          "&::-webkit-scrollbar": {
            width: "8px",
          },
          "&::-webkit-scrollbar-track": {
            background: "transparent",
          },
          "&::-webkit-scrollbar-thumb": {
            background: "rgba(128, 128, 128, 0.3)",
            borderRadius: "4px",
          },
          "&::-webkit-scrollbar-thumb:hover": {
            background: "rgba(128, 128, 128, 0.5)",
          },
        }}
      >
        {/* Header with toggle button for controls panel */}
        <Box
          sx={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            px: 1,
          }}
        >
          {/* Detector picker: hides itself unless there is a choice. */}
          <DetectorStreamToggle
            label={t("Detectors:")}
            data-tour="detector-tabs"
            sx={{ mt: 1 }}
          />

          {/* Toggle button to open/close right panel */}
          <IconButton
            onClick={() => setRightPanelOpen(!rightPanelOpen)}
            sx={{
              mt: 1,
              ml: "auto",
              backgroundColor: "primary.main",
              color: "primary.contrastText",
              "&:hover": {
                backgroundColor: "primary.dark",
              },
            }}
            title={rightPanelOpen ? t("Hide Controls") : t("Show Controls")}
          >
            <MenuIcon />
          </IconButton>
        </Box>

        {/* Exposure, gain, binning right above the image: on a large screen the
            Camera card below the image is out of view while you watch it. */}
        <CameraHealthBanner sx={{ mb: 1 }} />
        <Box data-tour="camera-controls" sx={{ mt: 1.5, mb: 1 }}>
          <DetectorParameters hostIP={hostIP} hostPort={hostPort} />
        </Box>

        {/* Live View Container */}
        <Box
          data-tour="live-view"
          sx={{
            flex: "0 0 auto",
            mb: 2,
            position: "relative",
            minHeight: 0,
          }}
        >
          <LiveViewControlWrapper />
        </Box>

        {/* Camera (stream + detector parameters + presets) and Capture */}
        <Box sx={{ mb: 2 }}>{streamControls}</Box>
      </Box>

      {/* RIGHT - Controls Panel (Drawer on mobile, inline on desktop) */}
      {isMobile ? (
        // Mobile: Use Drawer component for slide-in panel
        <Drawer
          anchor="right"
          open={rightPanelOpen}
          onClose={() => setRightPanelOpen(false)}
          PaperProps={{
            sx: {
              width: "85%",
              maxWidth: 360,
              backgroundColor: "background.paper",
            },
          }}
        >
          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              p: 1,
              borderBottom: 1,
              borderColor: "divider",
            }}
          >
            <Typography variant="h6">{t("Controls")}</Typography>
            <IconButton onClick={() => setRightPanelOpen(false)}>
              <ChevronRightIcon />
            </IconButton>
          </Box>
          <Box
            sx={{
              p: 2,
              overflowY: "auto",
              height: "100%",
            }}
          >
            <RightPanelContent
              stageControlTab={stageControlTab}
              setStageControlTab={setStageControlTab}
              hostIP={hostIP}
              hostPort={hostPort}
              hasObjectiveController={hasObjectiveController}
              hasLEDMatrixController={hasLEDMatrixController}
            />
          </Box>
        </Drawer>
      ) : (
        // Desktop: Show inline panel when open
        rightPanelOpen && (
          <Box
            sx={{
              width: "40%",
              height: "100%",
              overflowY: "auto",
              p: 2,
              transition: "width 0.3s ease",
              "&::-webkit-scrollbar": {
                width: "8px",
              },
              "&::-webkit-scrollbar-track": {
                background: "transparent",
              },
              "&::-webkit-scrollbar-thumb": {
                background: "rgba(128, 128, 128, 0.3)",
                borderRadius: "4px",
              },
              "&::-webkit-scrollbar-thumb:hover": {
                background: "rgba(128, 128, 128, 0.5)",
              },
            }}
          >
            <RightPanelContent
              stageControlTab={stageControlTab}
              setStageControlTab={setStageControlTab}
              hostIP={hostIP}
              hostPort={hostPort}
              hasObjectiveController={hasObjectiveController}
              hasLEDMatrixController={hasLEDMatrixController}
            />
          </Box>
        )
      )}
    </Box>
  );
}

// The functions beside the image (or in the drawer of a phone), each one foldable
function RightPanelContent({
  stageControlTab,
  setStageControlTab,
  hostIP,
  hostPort,
  hasObjectiveController,
  hasLEDMatrixController,
}) {
  const t = useT();
  return (
    <>
      <AufgabenMacros
        wrap={(macros) => (
          <FunctionPanel
            id="macros"
            icon={<PlaylistPlayIcon fontSize="small" color="action" />}
            title={t("Macros")}
          >
            {macros}
          </FunctionPanel>
        )}
      />

      <FunctionPanel
        id="stage"
        icon={<ControlCameraIcon fontSize="small" color="action" />}
        title={t("Stage Control")}
        data-tour="stage-control"
      >
        {/* Stage Control Tabs */}
        <Tabs
          value={stageControlTab}
          onChange={(_, v) => setStageControlTab(v)}
          sx={{ mb: 2, borderBottom: 1, borderColor: "divider" }}
          variant="scrollable"
          scrollButtons="auto"
        >
          <Tab label={t("Axis View")} />
          <Tab label={t("Joystick")} />
          <Tab label={t("Virtual Joystick")} />
        </Tabs>

        {/* Multiple Axis View */}
        {stageControlTab === 0 && (
          <AxisControl hostIP={hostIP} hostPort={hostPort} />
        )}
        <TravelLimitsNote />

        {/* Joystick Control */}
        {stageControlTab === 1 && (
          <JoystickControl hostIP={hostIP} hostPort={hostPort} />
        )}

        {/* Virtual Joystick Speed Control */}
        {stageControlTab === 2 && (
          <VirtualJoystickControl hostIP={hostIP} hostPort={hostPort} />
        )}
      </FunctionPanel>

      <FunctionPanel
        id="autofocus"
        icon={<CenterFocusStrongIcon fontSize="small" color="action" />}
        title={t("Autofocus")}
        data-tour="autofocus"
      >
        <AutofocusController hostIP={hostIP} hostPort={hostPort} />
      </FunctionPanel>

      <Box mb={3}>
        <CanPowerControl />
      </Box>

      <FunctionPanel
        id="illumination"
        icon={<LightModeIcon fontSize="small" color="action" />}
        title={t("Illumination")}
        info={t("Laser power and enabled state are updated in real-time via WebSocket. Adjust laser intensity and observe the color change on the detector stream.")}
        data-tour="illumination"
      >
        <IlluminationController hostIP={hostIP} hostPort={hostPort} />
      </FunctionPanel>

      {hasObjectiveController && (
        <FunctionPanel
          id="objective"
          icon={<VisibilityIcon fontSize="small" color="action" />}
          title={t("Objective")}
          data-tour="objective"
        >
          <ObjectiveSwitcher hostIP={hostIP} hostPort={hostPort} />
        </FunctionPanel>
      )}

      {hasLEDMatrixController && (
        <FunctionPanel
          id="ledMatrix"
          icon={<GridOnIcon fontSize="small" color="action" />}
          title={t("Extended LED Matrix")}
        >
          <ExtendedLEDMatrixController hostIP={hostIP} hostPort={hostPort} />
        </FunctionPanel>
      )}

      <FunctionPanel
        id="detectorTrigger"
        icon={<SensorsIcon fontSize="small" color="action" />}
        title={t("Detector Trigger")}
      >
        <DetectorTriggerController hostIP={hostIP} hostPort={hostPort} />
      </FunctionPanel>
    </>
  );
}
