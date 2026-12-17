import React, { useRef, useEffect, useState, useCallback } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Typography } from "@mui/material";
import * as liveViewSlice from "../state/slices/LiveStreamSlice.js";
import { sharpnessGrid } from "../utils/sharpnessMap";
import { useUmPerCameraPixel } from "../utils/liveScale";

/**
 * LiveViewComponent - canvas for the JPEG stream. Its brightness levels are set on the server
 * (hooks/useLiveStream.js), where all bits of the camera are still there.
 *
 * @param {function} onClick - Callback for single click: (pixelX, pixelY, imageWidth, imageHeight, displayInfo)
 * @param {function} onDoubleClick - Callback for double click: (pixelX, pixelY, imageWidth, imageHeight)
 * @param {function} onImageLoad - Callback when image dimensions change: (width, height)
 * @param {React.ReactNode} overlayContent - Optional overlay content to render on top of the canvas
 * @param {boolean} fill - The parent fixes the size (floating preview, touch
 *   layouts): fit the whole frame inside it instead of filling the width.
 */
const LiveViewComponent = ({
  onClick,
  onDoubleClick,
  onImageLoad,
  overlayContent,
  fill = false,
}) => {
  // redux dispatcher
  const dispatch = useDispatch();

  // Access global Redux state
  const liveStreamState = useSelector(liveViewSlice.getLiveStreamState);
  const umPerCameraPixel = useUmPerCameraPixel();

  const canvasRef = useRef(null);
  const containerRef = useRef(null);

  // FPS tracking for JPEG stream
  const fpsCounterRef = useRef({
    frames: 0,
    lastTime: performance.now(),
  });

  // Track FPS for the JPEG stream. Frames are counted in the uc2:jpeg-frame
  // listener below (Redux now updates only ~3 Hz, so we can't infer FPS from it).
  useEffect(() => {
    const id = setInterval(() => {
      const counter = fpsCounterRef.current;
      const now = performance.now();
      const elapsed = now - counter.lastTime;
      if (elapsed >= 1000) {
        const fps = Math.round((counter.frames * 1000) / elapsed);
        dispatch(liveViewSlice.setStats({ fps, bps: 0 })); // bps not available for JPEG
        counter.frames = 0;
        counter.lastTime = now;
      }
    }, 1000);
    return () => clearInterval(id);
  }, [dispatch]);
  const prevDimensionsRef = useRef({ width: 0, height: 0 }); // Track dimensions to avoid redundant callbacks
  const [imageLoaded, setImageLoaded] = useState(false);
  const [containerSize, setContainerSize] = useState({
    width: 800,
    height: 600,
  });
  const [canvasStyle, setCanvasStyle] = useState({});

  // Alignment aid: per-cell sharpness of the frame, every 5th frame while shown.
  const sharpnessCounterRef = useRef(0);
  const computeSharpnessFromCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !liveStreamState.showSharpnessMap) return;
    if (++sharpnessCounterRef.current % 5 !== 0) return;
    try {
      const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
      const cols = 8;
      const rows = 6;
      const stride = Math.max(1, Math.round(canvas.width / 640)); // ~640 samples per line
      const values = sharpnessGrid(data, canvas.width, canvas.height, cols, rows, stride);
      dispatch(liveViewSlice.setSharpnessGrid({ cols, rows, values }));
    } catch (error) {
      console.warn("Sharpness map failed:", error);
    }
  }, [dispatch, liveStreamState.showSharpnessMap]);

  // Monitor container size changes
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const resizeObserver = new ResizeObserver((entries) => {
      for (let entry of entries) {
        const { width, height } = entry.contentRect;
        setContainerSize({ width, height });
      }
    });

    resizeObserver.observe(container);

    // Initial size
    const rect = container.getBoundingClientRect();
    setContainerSize({ width: rect.width, height: rect.height });

    return () => resizeObserver.disconnect();
  }, []);

  // Calculate responsive canvas dimensions
  const getDisplayDimensions = useCallback(
    (imageWidth, imageHeight) => {
      if (!imageWidth || !imageHeight) {
        return { width: 400, height: 300 };
      }

      if (!containerSize.width || !containerSize.height) {
        return { width: 400, height: 300 };
      }

      // Fill: the parent decides the height, so fit the whole frame in.
      // Otherwise use the full container width and let the height follow
      // (the container then grows with the canvas).
      const scale = fill
        ? Math.min(
            containerSize.width / imageWidth,
            containerSize.height / imageHeight,
          )
        : containerSize.width / imageWidth;

      return {
        width: Math.floor(imageWidth * scale),
        height: Math.floor(imageHeight * scale),
      };
    },
    [containerSize, fill],
  );

  // Apply responsive sizing (canvas CSS box) for the given frame dimensions.
  // Pure layout — no pixel work, no decoding.
  const applyResponsiveSizing = useCallback(
    (imgWidth, imgHeight) => {
      if (!imgWidth || !imgHeight) return;

      const displayDimensions = getDisplayDimensions(imgWidth, imgHeight);

      setCanvasStyle({
        width: `${displayDimensions.width}px`,
        height: `${displayDimensions.height}px`,
        display: "block",
        margin: fill ? 0 : "20px auto", // Center the canvas horizontally
        objectFit: "contain",
      });

      // Notify parent of image dimensions only if they changed
      if (
        onImageLoad &&
        (imgWidth !== prevDimensionsRef.current.width ||
          imgHeight !== prevDimensionsRef.current.height)
      ) {
        prevDimensionsRef.current = { width: imgWidth, height: imgHeight };
        onImageLoad(imgWidth, imgHeight);
      }
    },
    [getDisplayDimensions, onImageLoad, fill],
  );

  // ── Efficient JPEG render path ──────────────────────────────────────────
  // Decode each base64 JPEG ONCE via createImageBitmap (off the main thread)
  // and blit it with drawImage — replacing the old path that built several
  // <img src="data:image/jpeg;base64,…"> per frame and ran an always-on
  // per-pixel intensity loop, which pegged the CPU. Frames are coalesced: while
  // one frame is decoding we keep only the most recent incoming frame, so no
  // backlog builds up. This is render-side only — the socket frame_ack
  // backpressure is untouched.
  const latestB64Ref = useRef(null);
  const decodingRef = useRef(false);
  const lastDimsRef = useRef({ width: 0, height: 0 });

  const decodeAndDraw = useCallback(() => {
    if (decodingRef.current) return; // a decode is in flight; it picks up the latest
    const b64 = latestB64Ref.current;
    if (!b64) return;
    decodingRef.current = true;

    let blob;
    try {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      blob = new Blob([bytes], { type: "image/jpeg" });
    } catch (e) {
      decodingRef.current = false;
      return;
    }

    // Promise.resolve().then(...) so a missing createImageBitmap (old browsers /
    // jsdom test env) becomes a rejected promise handled below, not a throw.
    Promise.resolve()
      .then(() => createImageBitmap(blob))
      .then((bitmap) => {
        try {
          const canvas = canvasRef.current;
          if (canvas) {
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            const ctx = canvas.getContext("2d");
            ctx.drawImage(bitmap, 0, 0);

            computeSharpnessFromCanvas();

            if (
              bitmap.width !== lastDimsRef.current.width ||
              bitmap.height !== lastDimsRef.current.height
            ) {
              lastDimsRef.current = { width: bitmap.width, height: bitmap.height };
              applyResponsiveSizing(bitmap.width, bitmap.height);
            }
            if (!imageLoaded) setImageLoaded(true);
          }
        } finally {
          bitmap.close();
        }
      })
      .catch((err) => console.error("createImageBitmap failed:", err))
      .finally(() => {
        decodingRef.current = false;
        // A newer frame arrived during decode → render it now (coalesced).
        if (latestB64Ref.current && latestB64Ref.current !== b64) {
          decodeAndDraw();
        }
      });
  }, [
    computeSharpnessFromCanvas,
    applyResponsiveSizing,
    imageLoaded,
  ]);

  // Keep a ref to the latest decodeAndDraw so the mount-once frame listener
  // always uses the current one without re-binding.
  const decodeRef = useRef(decodeAndDraw);
  useEffect(() => {
    decodeRef.current = decodeAndDraw;
  }, [decodeAndDraw]);

  // Live render path: each JPEG frame arrives as an imperative CustomEvent
  // (dispatched by WebSocketHandler), NOT through Redux — so the canvas runs at
  // full FPS while the React tree does not re-render per frame.
  useEffect(() => {
    const onFrame = (e) => {
      const image = e.detail && e.detail.image;
      if (!image) return;
      latestB64Ref.current = image;
      fpsCounterRef.current.frames++;
      decodeRef.current();
    };
    window.addEventListener("uc2:jpeg-frame", onFrame);
    return () => window.removeEventListener("uc2:jpeg-frame", onFrame);
  }, []);

  // Reset the canvas when the stream stops (Redux liveViewImage cleared). The
  // Redux mirror is throttled, but this only needs to fire on stop.
  useEffect(() => {
    if (!liveStreamState.liveViewImage) {
      latestB64Ref.current = null;
      setImageLoaded(false);
      setCanvasStyle({});
    }
  }, [liveStreamState.liveViewImage]);

  // Re-apply responsive sizing when the container resizes — no re-decode needed.
  useEffect(() => {
    if (lastDimsRef.current.width && lastDimsRef.current.height) {
      applyResponsiveSizing(lastDimsRef.current.width, lastDimsRef.current.height);
    }
  }, [containerSize, applyResponsiveSizing]);

  // µm per pixel of the canvas: the stream may send every n-th pixel of a part of the camera
  const getAdaptivePixelSize = () => {
    const shown = canvasRef.current?.width;
    const { view } = liveStreamState;
    if (!umPerCameraPixel || !shown) return null;
    return umPerCameraPixel * (view ? view.width / shown : 1);
  };

  // Handle single click for ROI selection etc.
  const handleCanvasClick = useCallback(
    (event) => {
      const canvas = canvasRef.current;

      if (!canvas || !onClick) return;

      // Get click position relative to canvas
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;

      const clickX = (event.clientX - rect.left) * scaleX;
      const clickY = (event.clientY - rect.top) * scaleY;

      // Provide display info
      const displayInfo = {
        displayWidth: rect.width,
        displayHeight: rect.height,
        scale: 1, // No zoom/pan in LiveViewComponent
        translateX: 0,
        translateY: 0,
      };

      onClick(clickX, clickY, canvas.width, canvas.height, displayInfo);
    },
    [onClick],
  );

  const handleCanvasDoubleClick = useCallback(
    (event) => {
      const canvas = canvasRef.current;
      if (!canvas || !onDoubleClick) return;
      const rect = canvas.getBoundingClientRect();
      onDoubleClick(
        ((event.clientX - rect.left) * canvas.width) / rect.width,
        ((event.clientY - rect.top) * canvas.height) / rect.height,
        canvas.width,
        canvas.height,
      );
    },
    [onDoubleClick],
  );

  // Scale bar. adaptivePixelSize is µm per *canvas* pixel; the canvas is drawn
  // scaled to fit its box, so the bar works in screen (CSS) pixels: a round
  // length (1-2-5 steps) about 100 px long. Multiplying a fixed 50 px by the
  // canvas pixel size labelled the bar 2-4x too short.
  const adaptivePixelSize = getAdaptivePixelSize();
  const canvasEl = canvasRef.current;
  const shownWidth = canvasEl ? canvasEl.getBoundingClientRect().width : 0;
  const umPerScreenPx =
    adaptivePixelSize && canvasEl && canvasEl.width > 0 && shownWidth > 0
      ? (adaptivePixelSize * canvasEl.width) / shownWidth
      : null;
  let scaleBarPx = 0;
  let scaleBarMicrons = null;
  if (umPerScreenPx) {
    const target = 100 * umPerScreenPx;
    const decade = Math.pow(10, Math.floor(Math.log10(target)));
    const nice = [1, 2, 5, 10].map((m) => m * decade).filter((v) => v <= target).pop() || decade;
    scaleBarPx = nice / umPerScreenPx;
    scaleBarMicrons = nice >= 1000 ? `${nice / 1000} mm` : `${nice} µm`;
  }

  return (
    <Box
      ref={containerRef}
      sx={{
        position: "relative",
        width: fill ? "100%" : "80%",
        height: "100%",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        backgroundColor: "black",
        overflow: "hidden",
      }}
    >
      {/* Canvas is always mounted so the imperative uc2:jpeg-frame listener can
          draw into it immediately; it stays hidden until the first frame is
          decoded (then imageLoaded flips it visible). */}
      <canvas
        ref={canvasRef}
        style={{
          ...canvasStyle,
          display: imageLoaded ? canvasStyle.display : "none",
          cursor: adaptivePixelSize ? "crosshair" : "default",
        }}
        onClick={handleCanvasClick}
        onDoubleClick={handleCanvasDoubleClick}
      />
      {!imageLoaded && (
        <Box
          sx={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            height: "100%",
          }}
        >
          <Typography>Loading image...</Typography>
        </Box>
      )}

      {/* External overlay content (e.g., ROI overlays) */}
      {overlayContent}

      {/* Scale bar */}
      {scaleBarMicrons && (
        <Box
          sx={{
            position: "absolute",
            bottom: 50,
            transform: "translateX(-10%)",
            color: "#fff",
            display: "flex",
            alignItems: "center",
            zIndex: 4,
          }}
        >
          <Box
            sx={{
              width: `${scaleBarPx}px`,
              height: "10px",
              backgroundColor: "white",
              mr: 2,
            }}
          />
          <Typography variant="body2">{scaleBarMicrons}</Typography>
        </Box>
      )}
    </Box>
  );
};

export default LiveViewComponent;
