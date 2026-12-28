import React, { useState, useCallback, useEffect, useRef } from "react";
import {
  Button,
  IconButton,
  Tooltip,
  Box,
  Chip,
  Typography,
  LinearProgress,
  Stack,
} from "@mui/material";
import {
  Gamepad,
  GamepadOutlined,
  PlayArrow,
  Videocam,
  ZoomIn,
  ZoomOut,
  RestartAlt,
} from "@mui/icons-material";
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch";
import LiveViewComponent from "./LiveViewComponent";
import LiveViewerGL from "../components/LiveViewerGL";
import WebRTCViewer from "./WebRTCViewer";
import MJPEGViewer from "./MJPEGViewer";
import PositionControllerComponent from "./PositionControllerComponent";
import { LiveBadge } from "../components/LiveFrameDisplays";
import DisplayRangeControl from "../components/DisplayRangeControl";
import FocusSlider from "../components/FocusSlider";
import LiveViewQuickBar from "../components/LiveViewQuickBar";
import RegionMap from "../components/RegionMap";
import AlignmentOverlay from "../components/AlignmentOverlay";
import apiPositionerControllerMovePositionerXYZ from "../backendapi/apiPositionerControllerMovePositionerXYZ";
import {
  apiSlideScannerGetInfo,
  apiSlideScannerOverviewPixelToStage,
} from "../backendapi/apiSlideScannerController";
import { errorText } from "../components/slidescanner/slideScanner";
import { setNotification } from "../state/slices/NotificationSlice";
import { useSelector, useDispatch } from "react-redux";
import * as liveStreamSlice from "../state/slices/LiveStreamSlice.js";
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import { getUIPreferences } from "../state/slices/UIPreferencesSlice.js";
import { useDetailWindow, useStartLive } from "../hooks/useLiveStream";
import getLiveViewActive from "../backendapi/apiViewControllerGetLiveViewActive";
import { useUmPerCameraPixel } from "../utils/liveScale";
import { SNAP_PREVIEW_EVENT } from "../utils/snapPreview.js";
import { apiRecordingControllerCancelSnap } from "../backendapi/apiRecordingControllerSnapJob";
import { useTourStep } from "../utils/tourStep";
import { useT } from "../i18n";

/**
 * LiveViewControlWrapper - Unified wrapper for different stream viewers
 * Automatically selects the appropriate viewer based on stream format (WebRTC, Binary/WebGL, JPEG)
 *
 * @param {function} onClick - Callback for single click: (pixelX, pixelY, imageWidth, imageHeight, displayInfo)
 * @param {function} onImageLoad - Callback when image dimensions change: (width, height)
 * @param {React.ReactNode} overlayContent - Optional overlay content to render on top of the viewer
 * @param {boolean} enableStageMovement - Enable default double-click stage movement behavior (default: true)
 * @param {boolean} enableZoomPan - Wrap the viewer in the zoom/pan shell (default: true).
 *   Set to false for precise single-click workflows (e.g. pixel calibration marking):
 *   the react-zoom-pan-pinch panning layer otherwise intercepts pointer events and
 *   swallows the click, so the viewer is rendered directly and clicks reach the canvas.
 * @param {boolean} fill - Size the viewport to the parent's height instead of the
 *   default 480 px minimum / viewport-relative maximum (compact touch layouts,
 *   where the parent is a flex cell next to the control dock).
 * @param {boolean} quickBar - The controls at the image (components/LiveViewQuickBar.jsx).
 */
const LiveViewControlWrapper = ({
  onClick,
  onImageLoad,
  overlayContent,
  enableStageMovement = true,
  enableZoomPan = true,
  fill = false,
  quickBar = true,
}) => {
  const dispatch = useDispatch();
  const t = useT();
  const umPerCameraPixel = useUmPerCameraPixel();
  const { liveFocusSlider } = useSelector(getUIPreferences);
  const { view, cropped, move: moveDetail, close: closeDetail } = useDetailWindow();
  const startLive = useStartLive();
  // also on pages other than Live View: is there a stream, or did the server restart?
  useEffect(() => {
    getLiveViewActive()
      .then((active) => dispatch(liveViewSlice.setIsStreamRunning(Boolean(active))))
      .catch(() => {});
  }, [dispatch]);
  const liveStreamState = useSelector(liveStreamSlice.getLiveStreamState);
  const liveViewState = useSelector(liveViewSlice.getLiveViewState);
  const transformFrameRef = useRef(null);
  const pendingTransformRef = useRef({
    scale: 1,
    positionX: 0,
    positionY: 0,
  });

  // Get persistent position controller visibility from Redux
  const showPositionController = liveViewState.showPositionController || false;
  const [isHovering, setIsHovering] = useState(false);
  const [transformState, setTransformState] = useState({
    scale: 1,
    positionX: 0,
    positionY: 0,
  });

  // Determine which viewer to use based on stream format
  // - WebRTC: Use WebRTCViewer for real-time low-latency streaming
  //   (currently hidden from the dropdown — the code path is kept
  //    intact for when we revisit the aiortc setup).
  // - MJPEG: Use MJPEGViewer (direct HTTP multipart, no socket.io).
  //          Recommended on Windows where the socket.io ws upgrade is
  //          flaky and the JPEG-over-ws path runs at 3–4× lower FPS.
  // - Binary: Use LiveViewerGL for high-performance WebGL rendering.
  // - JPEG: Use LiveViewComponent (legacy) for JPEG-over-socket.io.
  const useWebRTC = liveStreamState.imageFormat === "webrtc";
  const useMJPEG = liveStreamState.imageFormat === "mjpeg";
  const useWebGL =
    !useWebRTC &&
    !useMJPEG &&
    liveStreamState.backendCapabilities.webglSupported &&
    !liveStreamState.isLegacyBackend &&
    liveStreamState.imageFormat !== "jpeg";
  const canHover =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(hover: hover)").matches;
  const inGuide = useTourStep("live-view"); // it points at the stage buttons
  const showInteractiveControls =
    showPositionController || (isHovering && canHover) || inGuide;
  const zoomPercent = Math.round(transformState.scale * 100);

  // The whole field in small, sent now and then while only a detail window is streamed
  const [overview, setOverview] = useState(null);
  useEffect(() => {
    const onOverview = (e) => setOverview(`data:image/jpeg;base64,${e.detail.image}`);
    window.addEventListener("uc2:overview", onOverview);
    return () => window.removeEventListener("uc2:overview", onOverview);
  }, []);

  // ── Snap preview ────────────────────────────────────────────────────────
  // With the stream stopped (the long-exposure workflow) no frames ever reach
  // the viewers, so the viewport stays blank. LiveView pushes the captured
  // frame here as a PNG data URL and we show it in place of the live image.
  // Handled at wrapper level rather than inside one viewer so it works for
  // every protocol (binary/WebGL, JPEG, MJPEG, WebRTC). A restarted stream
  // clears it again.
  const [snapPreview, setSnapPreview] = useState(null);
  useEffect(() => {
    const onSnapPreview = (e) => {
      const dataUrl = e.detail && e.detail.dataUrl;
      if (dataUrl) setSnapPreview(dataUrl);
    };
    window.addEventListener(SNAP_PREVIEW_EVENT, onSnapPreview);
    return () => window.removeEventListener(SNAP_PREVIEW_EVENT, onSnapPreview);
  }, []);
  useEffect(() => {
    if (liveViewState.isStreamRunning) setSnapPreview(null);
  }, [liveViewState.isStreamRunning]);
  const showSnapPreviewImage = Boolean(snapPreview) && !liveViewState.isStreamRunning;

  // ── Snap countdown ──────────────────────────────────────────────────────
  // A long-exposure snap can run for a minute with no visible feedback. The
  // countdown ticks entirely client-side off the start time and the expected
  // duration (one exposure + overhead) — deliberately independent of the
  // backend, so it stays smooth even if a status poll is slow or dropped and it
  // starts the instant the user clicks. It is an estimate, so it stops at "any
  // moment now…" instead of hitting zero and pretending the frame is late.
  const { isSnapping, snapStartedAt, snapExpectedMs, snapJobId, snapCancelling } =
    liveViewState;
  const [snapElapsedMs, setSnapElapsedMs] = useState(0);
  useEffect(() => {
    if (!isSnapping || !snapStartedAt) {
      setSnapElapsedMs(0);
      return undefined;
    }
    const tick = () => setSnapElapsedMs(Date.now() - snapStartedAt);
    tick();
    const id = setInterval(tick, 100);
    return () => clearInterval(id);
  }, [isSnapping, snapStartedAt]);

  const snapRemainingMs = Math.max(0, snapExpectedMs - snapElapsedMs);
  const snapOverrun = snapExpectedMs > 0 && snapRemainingMs <= 0;
  const snapProgress =
    snapExpectedMs > 0
      ? Math.min(99, (snapElapsedMs / snapExpectedMs) * 100)
      : null;
  const snapLabel = snapCancelling
    ? t("Cancelling…")
    : snapExpectedMs <= 0
      ? t("Capturing… {seconds} s", { seconds: (snapElapsedMs / 1000).toFixed(1) })
      : snapOverrun
        ? t("Capturing… any moment now ({seconds} s elapsed)", { seconds: (snapElapsedMs / 1000).toFixed(1) })
        : t("Capturing… {seconds} s remaining", { seconds: (snapRemainingMs / 1000).toFixed(1) });

  // Cancel is offered here rather than only in the controls panel: when a
  // 60 s exposure is running this bar is where the user is looking.
  const handleCancelSnap = useCallback(async () => {
    dispatch(liveViewSlice.setSnapCancelling(true));
    try {
      await apiRecordingControllerCancelSnap(snapJobId);
    } catch (error) {
      console.error("Failed to cancel snap:", error);
      dispatch(liveViewSlice.setSnapCancelling(false));
    }
  }, [dispatch, snapJobId]);

  useEffect(() => {
    return () => {
      if (transformFrameRef.current !== null) {
        cancelAnimationFrame(transformFrameRef.current);
      }
    };
  }, []);

  const handleTransformed = useCallback((_, state) => {
    pendingTransformRef.current = {
      scale: state.scale,
      positionX: state.positionX,
      positionY: state.positionY,
    };

    if (transformFrameRef.current !== null) {
      return;
    }

    transformFrameRef.current = requestAnimationFrame(() => {
      transformFrameRef.current = null;

      setTransformState((prevState) => {
        const nextState = pendingTransformRef.current;

        if (
          Math.abs(prevState.scale - nextState.scale) < 0.001 &&
          Math.abs(prevState.positionX - nextState.positionX) < 0.001 &&
          Math.abs(prevState.positionY - nextState.positionY) < 0.001
        ) {
          return prevState;
        }

        return nextState;
      });
    });
  }, []);

  // The overview camera is fixed to the stand and looks at the whole tray: a
  // pixel of it is not "an offset in the objective's field". Its calibration
  // (SlideScannerController) knows which stage position puts the clicked place
  // under the objective. Its name is asked once; null: none in this setup.
  const overviewNameRef = useRef(undefined);
  const overviewCameraName = async () => {
    if (overviewNameRef.current === undefined) {
      try {
        const info = await apiSlideScannerGetInfo();
        overviewNameRef.current = info?.overviewCamera?.name || null;
      } catch (e) {
        overviewNameRef.current = null; // no slide scanner in this setup
      }
    }
    return overviewNameRef.current;
  };

  const moveToOverviewPixel = async (pixelX, pixelY, imageWidth, imageHeight) => {
    try {
      const target = await apiSlideScannerOverviewPixelToStage(pixelX, pixelY, imageWidth, imageHeight);
      if (target.warning) {
        dispatch(setNotification({ message: target.warning, type: "warning", autoHideDuration: 6000 }));
      }
      await apiPositionerControllerMovePositionerXYZ({
        x: target.x,
        y: target.y,
        isAbsolute: true,
        isBlocking: false,
      });
    } catch (error) {
      dispatch(
        setNotification({
          message: errorText(error, t("Could not move to the place in the overview picture.")),
          type: "error",
          autoHideDuration: 8000,
        }),
      );
    }
  };

  // Handle double-click for stage movement
  const handleImageDoubleClick = async (
    pixelX,
    pixelY,
    imageWidth,
    imageHeight,
  ) => {
    if (!enableStageMovement) return;

    const shown = liveViewState.detectors?.[liveViewState.activeTab];
    if (shown && shown === (await overviewCameraName())) {
      await moveToOverviewPixel(pixelX, pixelY, imageWidth, imageHeight);
      return;
    }

    if (!umPerCameraPixel) {
      dispatch(setNotification({
        message: t("Not moved: the pixel size of this objective is not known yet."), type: "warning",
      }));
      return;
    }
    // µm per pixel of the shown image: every n-th pixel of a part of the camera may be shown
    const um = umPerCameraPixel * (view ? view.width / imageWidth : 1);
    // The clicked point goes to the middle of the image. Image and stage axes point the same way
    // (the camera flip comes from the affine calibration); flip a sign where they do not.
    const IMAGE_TO_STAGE_SIGN_X = 1;
    const IMAGE_TO_STAGE_SIGN_Y = 1;
    try {
      // One coordinated XY move: X and Y as separate requests make the stage travel an L-shape.
      await apiPositionerControllerMovePositionerXYZ({
        x: IMAGE_TO_STAGE_SIGN_X * (pixelX - imageWidth / 2) * um,
        y: IMAGE_TO_STAGE_SIGN_Y * (pixelY - imageHeight / 2) * um,
        isAbsolute: false,
        isBlocking: false,
      });
    } catch (error) {
      console.error("Failed to move stage:", error);
    }
  };

  // Handle image load - forward to parent if callback provided
  const handleImageLoadInternal = useCallback(
    (width, height) => {
      if (onImageLoad) {
        onImageLoad(width, height);
      }
    },
    [onImageLoad],
  );

  const renderViewer = () => {
    if (useWebRTC && liveViewState.isStreamRunning) {
      return (
        <WebRTCViewer
          key="webrtc-viewer"
          onClick={onClick}
          onDoubleClick={handleImageDoubleClick}
          onImageLoad={handleImageLoadInternal}
        />
      );
    }

    if (useMJPEG && liveViewState.isStreamRunning) {
      return (
        <MJPEGViewer
          key="mjpeg-viewer"
          onClick={onClick}
          onDoubleClick={handleImageDoubleClick}
          onImageLoad={handleImageLoadInternal}
          overlayContent={overlayContent}
        />
      );
    }

    if (!liveViewState.isStreamRunning) {
      return (
        <Box
          sx={{
            width: "100%",
            height: "100%",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: 2,
          }}
        >
          <Videocam
            sx={{
              fontSize: 80,
              color: "text.disabled",
            }}
          />
          <Typography
            variant="h6"
            sx={{
              color: "text.secondary",
            }}
          >
            {t("Stream not active")}
          </Typography>
          <Button variant="outlined" startIcon={<PlayArrow />}
            onClick={() => startLive().catch((e) => console.error("The live view did not start:", e))}>
            {t("Start")}
          </Button>
        </Box>
      );
    }

    if (useWebGL) {
      return (
        <LiveViewerGL
          onClick={onClick}
          onDoubleClick={handleImageDoubleClick}
          onImageLoad={handleImageLoadInternal}
          overlayContent={overlayContent}
          enableViewportControls={false}
        />
      );
    }

    return (
      <LiveViewComponent
        onClick={onClick}
        onDoubleClick={handleImageDoubleClick}
        onImageLoad={handleImageLoadInternal}
        overlayContent={overlayContent}
        fill={fill}
      />
    );
  };

  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        ...(fill && { height: "100%", minHeight: 0 }),
        overflow: "hidden",
        display: "flex",
        flexDirection: "column",
      }}
      onMouseEnter={() => setIsHovering(true)}
      onMouseLeave={() => setIsHovering(false)}
    >
      {/* Always at hand: the stage pad, the palette and, below it, the histogram. The state of the
          stream is in the same row, so that the palette wraps instead of running under it. */}
      <Box
        sx={{
          position: "absolute", top: 8, left: 8, right: 8, zIndex: 4, pointerEvents: "none",
          display: "flex", flexDirection: "column", gap: 0.5,
        }}
      >
        <Box sx={{ display: "flex", alignItems: "flex-start", gap: 0.5, "& > *": { pointerEvents: "auto" } }}>
          <Tooltip
            title={showPositionController ? t("Hide controls") : t("Show controls")}
          >
            <IconButton
              onClick={() =>
                dispatch(
                  liveViewSlice.setShowPositionController(!showPositionController),
                )
              }
              size="small"
              sx={{
                backgroundColor: "rgba(0, 0, 0, 0.6)",
                color: "white",
                "&:hover": {
                  backgroundColor: "rgba(0, 0, 0, 0.7)",
                },
              }}
            >
              {showPositionController ? <Gamepad /> : <GamepadOutlined />}
            </IconButton>
          </Tooltip>
          {quickBar && <Box sx={{ minWidth: 0 }}><LiveViewQuickBar /></Box>}
          <Box sx={{ ml: "auto", flexShrink: 0 }}>
            {liveViewState.isStreamRunning ? (
              <LiveBadge />
            ) : liveViewState.isLongExposure ? (
              <Tooltip
                title={t("Exposure is {exposureMs} ms (> {longExposureThresholdMs} ms). Live streaming is disabled at this exposure — use Snap to capture single frames.", { exposureMs: Math.round(liveViewState.exposureMs), longExposureThresholdMs: liveViewState.longExposureThresholdMs })}
                arrow
              >
                <Chip
                  label={t("LONG EXPOSURE • {exposureMs} s", { exposureMs: (liveViewState.exposureMs / 1000).toFixed(1) })}
                  size="small"
                  sx={{
                    backgroundColor: "warning.main",
                    color: "white",
                    fontWeight: "bold",
                  }}
                />
              </Tooltip>
            ) : (
              <Chip
                label={t("PAUSED")}
                size="small"
                sx={{
                  backgroundColor: "rgba(128, 128, 128, 0.8)",
                  color: "white",
                  fontWeight: "bold",
                }}
              />
            )}
          </Box>
        </Box>
        {liveStreamState.showHistogram && (
          // on the right the focus slider, if it is shown
          <Box sx={{ ml: 5, mr: liveFocusSlider && quickBar ? 17 : 0 }}>
            <Box
              sx={{
                p: 1, borderRadius: 1, bgcolor: "rgba(0,0,0,0.7)", width: "22rem", maxWidth: "100%",
                pointerEvents: "auto",
              }}
            >
              <DisplayRangeControl onDark />
            </Box>
          </Box>
        )}
      </Box>
      {liveFocusSlider && quickBar && (
        <Box sx={{ position: "absolute", right: 8, top: 44, zIndex: 4 }}>
          <FocusSlider onDark height={fill ? 110 : 170} />
        </Box>
      )}
      {cropped && liveViewState.isStreamRunning && (
        <RegionMap
          full={[view.sensorWidth, view.sensorHeight]} region={view} picture={overview}
          label={t("Detail window in the whole field")} caption={`${view.width} × ${view.height} px`}
          closeTitle={t("Show the whole field")} onClose={closeDetail}
          onMove={(x, y) => moveDetail(
            (x + view.width / 2) / view.sensorWidth, (y + view.height / 2) / view.sensorHeight,
          )}
          sx={{ right: liveFocusSlider && quickBar ? 120 : 8, bottom: 56 }}
        />
      )}

      <Box
        sx={{
          position: "relative",
          flex: "1",
          width: "100%",
          // Prevent collapse before stream loads; in fill mode the parent
          // decides the height.
          minHeight: fill ? 160 : "480px",
          maxHeight: fill ? "none" : "calc(100vh - 220px)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: "background.default",
          border: 1,
          borderColor: "divider",
          borderRadius: 1,
        }}
      >
        <AlignmentOverlay />

        {/* Snap progress: a long exposure can run for a minute with no other
            feedback, so show how far along the capture is right over the
            viewport. Determinate against the exposure-based estimate, then
            indeterminate if the capture outlives it. */}
        {isSnapping && (
          <Box
            sx={{
              position: "absolute",
              top: 0,
              left: 0,
              right: 0,
              zIndex: 5,
              px: 1.5,
              pt: 1,
            }}
          >
            <LinearProgress
              variant={
                snapProgress === null || snapOverrun
                  ? "indeterminate"
                  : "determinate"
              }
              value={snapProgress ?? 0}
              sx={{ height: 6, borderRadius: 3 }}
            />
            <Box
              sx={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 1,
                mt: 0.5,
              }}
            >
              <Typography
                variant="caption"
                sx={{
                  color: "white",
                  textShadow: "0 1px 3px rgba(0,0,0,0.9)",
                  fontWeight: 600,
                }}
              >
                {snapLabel}
              </Typography>
              <Button
                size="small"
                variant="outlined"
                color="inherit"
                onClick={handleCancelSnap}
                disabled={snapCancelling}
                sx={{
                  color: "white",
                  borderColor: "rgba(255,255,255,0.6)",
                  backgroundColor: "rgba(0,0,0,0.45)",
                  minWidth: 0,
                  py: 0,
                }}
              >
                {t("Cancel")}
              </Button>
            </Box>
          </Box>
        )}

        {showSnapPreviewImage ? (
          <Box
            sx={{
              width: "100%",
              height: "100%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              position: "relative",
            }}
          >
            <img
              src={snapPreview}
              alt={t("Last captured frame")}
              style={{
                maxWidth: "100%",
                maxHeight: "100%",
                objectFit: "contain",
                imageRendering: "pixelated",
              }}
            />
            <Chip
              label={t("SNAPSHOT")}
              size="small"
              sx={{
                position: "absolute",
                bottom: 10,
                left: 10,
                backgroundColor: "rgba(0, 0, 0, 0.6)",
                color: "white",
                fontWeight: "bold",
              }}
            />
          </Box>
        ) : liveViewState.isStreamRunning && enableZoomPan ? (
          <TransformWrapper
            initialScale={1}
            minScale={1}
            maxScale={8}
            centerOnInit
            limitToBounds={false}
            smooth
            doubleClick={{ disabled: true }}
            wheel={{
              step: 0.15,
              smoothStep: 0.01,
              wheelDisabled: true,
              touchPadDisabled: true,
            }}
            pinch={{ step: 5 }}
            panning={{
              velocityDisabled: true,
            }}
            onTransformed={handleTransformed}
          >
            {({ zoomIn, zoomOut, resetTransform }) => {
              const hasTransform =
                Math.abs(transformState.scale - 1) > 0.01 ||
                Math.abs(transformState.positionX) > 0.5 ||
                Math.abs(transformState.positionY) > 0.5;

              return (
                <>
                  <TransformComponent
                    wrapperStyle={{
                      width: "100%",
                      height: "100%",
                      touchAction: "none",
                    }}
                    contentStyle={{
                      width: "100%",
                      height: "100%",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    {renderViewer()}
                  </TransformComponent>

                  {showInteractiveControls && (
                    <>
                      <Stack
                        direction="row"
                        spacing={1}
                        sx={{
                          position: "absolute",
                          right: 12,
                          bottom: 12,
                          zIndex: 4,
                          alignItems: "center",
                        }}
                      >
                        <Chip
                          label={t("Zoom {zoomPercent}%", { zoomPercent })}
                          size="small"
                          color={hasTransform ? "primary" : "default"}
                          sx={{
                            backgroundColor: hasTransform
                              ? "primary.main"
                              : "rgba(0, 0, 0, 0.55)",
                            color: "white",
                            fontWeight: 700,
                            backdropFilter: "blur(4px)",
                          }}
                        />
                        <Stack
                          direction="row"
                          spacing={0.5}
                          sx={{
                            p: 0.5,
                            borderRadius: 999,
                            backgroundColor: "rgba(0, 0, 0, 0.55)",
                            backdropFilter: "blur(4px)",
                          }}
                        >
                          <Tooltip title={t("Zoom out")}>
                            <IconButton
                              size="small"
                              onClick={() => zoomOut(0.2)}
                              sx={{ color: "white" }}
                            >
                              <ZoomOut fontSize="small" />
                            </IconButton>
                          </Tooltip>
                          <Tooltip title={t("Reset view")}>
                            <span>
                              <IconButton
                                size="small"
                                onClick={() => resetTransform(200)}
                                disabled={!hasTransform}
                                sx={{ color: "white" }}
                              >
                                <RestartAlt fontSize="small" />
                              </IconButton>
                            </span>
                          </Tooltip>
                          <Tooltip title={t("Zoom in")}>
                            <IconButton
                              size="small"
                              onClick={() => zoomIn(0.2)}
                              sx={{ color: "white" }}
                            >
                              <ZoomIn fontSize="small" />
                            </IconButton>
                          </Tooltip>
                        </Stack>
                      </Stack>
                    </>
                  )}
                </>
              );
            }}
          </TransformWrapper>
        ) : (
          renderViewer()
        )}
      </Box>

      {/* Position controller - shown on hover OR when toggled on */}
      {showInteractiveControls && (
        <div
          style={{
            position: "absolute",
            bottom: "10px",
            left: "0px",
            zIndex: 2,
            opacity: isHovering ? 0.9 : 0.7,
            transition: "opacity 0.3s ease-in-out",
          }}
        >
          <PositionControllerComponent />
        </div>
      )}
    </div>
  );
};

export default LiveViewControlWrapper;
