"""
LiveViewController - Centralized controller for all live streaming functionality.

This controller manages per-detector streaming with dedicated worker threads and supports
multiple streaming protocols (binary, JPEG, MJPEG, WebRTC).
"""
import asyncio
import base64
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Any
from abc import abstractmethod
import numpy as np
import threading
import queue
import time
from pydantic import BaseModel

from imswitch.imcommon.framework import Signal, Worker
from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.model.live_levels import Levels, Overview, crop
from imswitch.imcontrol.model.managers.detectors.DetectorManager import getDetectorExposureMs
from ..basecontrollers import LiveUpdatedController
from ..busy import busy_reasons


# Above this exposure a live stream delivers less than one frame every two
# seconds, so the preview is a slideshow of stale frames and the worker's
# grab timeouts start firing. Streams are refused/stopped above it and the
# frontend switches to snap-on-demand; see the same constant in
# imswitch.imcontrol.model.interfaces.toupcamcamera.
LONG_EXPOSURE_THRESHOLD_MS = 2000.0

# A camera whose live view was closed during a scan is stopped after it: checked this often.
STOP_CHECK_S = 2.0
# What may run for hours without taking a picture (names in busy.CHECKS)
_NEEDS_NO_CAMERA = ("Processing", "SiLa2", "SiLa2:Handover")


@dataclass
class StreamParams:
    """Unified dataclass for stream parameters that can be interpreted by frontend/backend."""

    # Common parameters
    detector_name: Optional[str] = None  # None means use first available detector
    protocol: str = "jpeg"  # binary, jpeg, mjpeg, webrtc

    # Binary stream parameters
    compression_algorithm: str = "lz4"  # lz4, zstandard
    compression_level: int = 0
    # Only every n-th pixel of every n-th row is sent. 0 = automatic, about SHOWN_PX of them along
    # the longer side: 4 for a 3000 px camera, 1 when the camera reads out a region of 512 px.
    subsampling_factor: int = 0
    throttle_ms: int = 50

    # Detail window (applied before subsampling): a square of crop_size camera pixels around
    # (crop_x, crop_y), given as a fraction of the frame; 0 = the whole field. JPEG and binary
    # then also carry a small picture of the whole field. Only the stream, not the camera. Its
    # subsampling is always automatic: to see every pixel is what the window is for.
    crop_size: int = 0
    crop_x: float = 0.5
    crop_y: float = 0.5

    # JPEG/MJPEG parameters
    jpeg_quality: int = 80

    # Levels of the 8-bit protocols (JPEG, MJPEG, WebRTC), in camera counts; see
    # model/live_levels.py. auto_contrast: the darkest to the brightest pixels fill the 8 bits,
    # for dim samples (SMLM). window_low/window_high: these counts are black and white. Neither:
    # a fixed shift, so brightness is comparable but below some 100 counts it is nearly black.
    auto_contrast: bool = False
    window_low: Optional[float] = None
    window_high: Optional[float] = None

    # WebRTC parameters
    stun_servers: list = field(default_factory=list)  # Empty by default - works without internet!
    turn_servers: list = field(default_factory=list)
    max_width: int = 1280  # Maximum frame width in pixels, 0 = no limit

    # Fan-out control: when True, the StreamWorker also emits raw frames on
    # ``sigUpdateFrame`` (wired to ``CommunicationChannel.sigUpdateImage``),
    # which then triggers every connected controller's ``update()``
    # synchronously on the streaming thread (HistogrammController,
    # FFTController, InLineHoloController, OffAxisHoloController,
    # ImageController, RecordingService for streaming recordings, …).
    # For large sensors on a Pi 5 this is a major source of streaming lag:
    # the broadcast cost is linear in (n_listeners × pixel_count). Set to
    # False on detectors that don't need realtime per-frame analysis. Can be
    # overridden per-detector via ``DetectorInfo.defaultStreamSettings`` in
    # the setup JSON, e.g. ``{"broadcast_frames": false}``.
    broadcast_frames: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "detector_name": self.detector_name,
            "protocol": self.protocol,
            "compression_algorithm": self.compression_algorithm,
            "compression_level": self.compression_level,
            "subsampling_factor": self.subsampling_factor,
            "throttle_ms": self.throttle_ms,
            "crop_size": self.crop_size,
            "crop_x": self.crop_x,
            "crop_y": self.crop_y,
            "jpeg_quality": self.jpeg_quality,
            "auto_contrast": self.auto_contrast,
            "window_low": self.window_low,
            "window_high": self.window_high,
            "stun_servers": self.stun_servers,
            "turn_servers": self.turn_servers,
            "max_width": self.max_width,
            "broadcast_frames": self.broadcast_frames,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StreamParams':
        """Create StreamParams from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


SHOWN_PX = 800      # streamed pixels along the longer side that automatic subsampling aims at


def subsampling_step(factor: int, longest: int) -> int:
    """Camera pixels per streamed pixel: ``factor``, or with 0 what suits a frame whose longer
    side has ``longest`` pixels."""
    return int(factor) if factor >= 1 else max(1, round(longest / SHOWN_PX))


class _JpegEncoder:
    """JPEG encoder backed by ``cv2.imencode``.

    Kept as a tiny wrapper (rather than calling ``cv2.imencode`` inline)
    so the JPEG and MJPEG workers share one ``encode()`` API and one
    ``backend`` check. cv2 is already a hard dependency of the streaming
    path; we deliberately do NOT pull in PyTurboJPEG — the marginal
    encode speedup wasn't worth the extra native dependency and the
    per-session probing it added.
    """

    def __init__(self, logger=None):
        self._logger = logger
        self._cv2 = None
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            if logger is not None:
                logger.error(
                    "opencv-python (cv2) is required for JPEG streaming"
                )

    @property
    def backend(self) -> str:
        return "cv2" if self._cv2 is not None else "none"

    def encode(self, img: np.ndarray, quality: int) -> bytes:
        """Encode ``img`` (uint8, BGR or grayscale) as JPEG bytes.

        Raises ``RuntimeError`` if cv2 is unavailable or the encode fails.
        """
        if self._cv2 is None:
            raise RuntimeError("No JPEG encoder available (cv2 missing)")
        quality = max(1, min(100, int(quality)))
        ok, encoded = self._cv2.imencode(
            '.jpg', img,
            [int(self._cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if ok:
            return bytes(encoded)
        raise RuntimeError("cv2.imencode returned False")


def _freeRunning(detector) -> bool:
    """False when the camera waits for software or hardware triggers (frames come on demand)."""
    try:
        mode = str(detector.getCurrentTriggerType()).lower()
    except Exception:
        return True
    return not any(k in mode for k in ("soft", "ext", "hard", "trigger"))


class StreamWorker(Worker):
    """
    Base class for protocol-specific stream workers.
    Each worker runs in its own thread and waits for new frames without using a timer.
    This avoids skipping frames and ensures consistent frame rate.
    Workers do the actual encoding and emit encoded bytes that match socket.io message format.
    
    In headless mode, this worker is responsible for broadcasting frames to other controllers
    via sigUpdateFrame, which should be connected to CommunicationChannel.sigUpdateImage.
    """

    sigStreamFrame = Signal(dict)  # Emits pre-formatted message dict ready for socket.io emission
    sigUpdateFrame = Signal(str, np.ndarray, bool, bool, float, bool)  # (detectorName, image, init, scale, isCurrentDetector) - for broadcasting to other controllers
    def __init__(self, detectorManager, updatePeriodMs: int, streamParams: StreamParams):
        super().__init__()
        self._detector = detectorManager
        self._updatePeriod = updatePeriodMs / 1000.0  # Convert to seconds
        self._params = streamParams
        self._running = False
        self._thread = None
        self._logger = initLogger(self)
        self._last_frame_time = 0
        self._was_running = False
        # When the camera last delivered a NEW frame (its frame number changed).
        # A lost camera keeps returning its last buffered frame, so without this
        # the live view freezes silently; getCameraHealth reports the age.
        self.lastNewFrameAt = time.monotonic()
        self.stoppedOnFailure = False

        # Frame broadcasting is disabled by default to avoid performance issues
        # Enable via enableFrameBroadcast() if controllers need frame updates
        self._broadcast_frames = True

        # Preallocated buffers for the uint16 → uint8 cast used by
        # subclasses' ``_u16_to_u8_no_alloc`` (§4.B.8). Sized to the most
        # recently seen post-crop+subsample shape; reallocated only when
        # the shape changes. ``None`` until first use.
        self._u8_buf: Optional[np.ndarray] = None
        self._u16_tmp: Optional[np.ndarray] = None
        # Right-shift used to map uint16 → uint8. 4 == 12-bit sensor (the common
        # case). For >12-bit cameras (14/16-bit) a fixed >>4 overflows the uint8
        # cast and the image "wraps"; we ratchet this up from the observed data
        # max so deeper cameras scale correctly (never down, to avoid flicker).
        self._u16_shift = 4
        self._levels = Levels()
        self._overview = None       # made with the first detail window
        self._step = None           # subsampling of the current frame

    def _cropped(self, frame: np.ndarray) -> np.ndarray:
        """The detail window of ``frame`` (a view), the whole frame without one."""
        p = self._params
        detail, self._shown = crop(frame, p.crop_size, p.crop_x, p.crop_y)
        longest = max(self._shown[2:])
        whole = longest == max(frame.shape[:2])
        self._step = subsampling_step(p.subsampling_factor if whole else 0, longest)
        return detail

    def _about(self, frame: np.ndarray, detail: np.ndarray, histogram: bool = False) -> dict:
        """What goes along with a streamed frame. view: the part of the camera frame shown, in
        camera pixels, and the pixels of it per streamed pixel. levels and histogram (8-bit
        streams): camera counts. overview: a small JPEG of the whole field, now and then."""
        x, y, width, height = self._shown
        about = {"view": {"x": x, "y": y, "width": width, "height": height,
                          "sensorWidth": frame.shape[1], "sensorHeight": frame.shape[0],
                          "subsampling": self._step}}
        if histogram:
            about["levels"] = self._levels.as_dict()
            counts = self._levels.histogram(detail)
            if counts:
                about["histogram"] = counts
        if (width, height) != (frame.shape[1], frame.shape[0]):
            if self._overview is None:
                self._overview = Overview(_JpegEncoder(logger=self._logger).encode)
            picture = self._overview.picture(frame)
            if picture:
                about["overview"] = base64.b64encode(picture).decode("ascii")
        return about

    def _to_u8(self, src: np.ndarray) -> np.ndarray:
        """``src`` (uint8 or uint16) in the 8 bits of the stream, with the chosen levels."""
        if src.dtype == np.uint16:
            return self._u16_to_u8_no_alloc(src)
        self._levels.window(src, self._params)
        if self._levels.low <= 0 and self._levels.high == 255:
            return src
        return self._levels.table(256)[src]

    def _u16_to_u8_no_alloc(self, src: np.ndarray) -> np.ndarray:
        """Convert ``src`` (uint16) → uint8 via ``>> 4`` without allocating.

        After §4.A the cast already runs on a small post-crop+subsample
        frame (~1 MB for a 4× subsampled 9 MP sensor), so the residual
        per-frame allocation is small. This helper removes it anyway by
        reusing two preallocated buffers across calls — useful when the
        worker is steady-state and Python's allocator would otherwise
        churn on the matched alloc/free pair.

        The returned buffer is **reused** across calls. Anything that
        needs to outlive the next ``_captureAndEmit`` iteration must copy
        it first (cv2.imencode produces a fresh ``bytes`` object, so the
        workers' main paths are safe).
        """
        if (self._u8_buf is None
                or self._u8_buf.shape != src.shape):
            self._u8_buf = np.empty(src.shape, dtype=np.uint8)
            self._u16_tmp = np.empty(src.shape, dtype=np.uint16)
        self._levels.window(src, self._params)
        if self._params.auto_contrast or self._params.window_high is not None:
            return np.take(self._levels.table(65536), src, out=self._u8_buf, mode='clip')
        # Pick a right-shift that maps the data into 0..255 without wrapping.
        # >>4 is correct for a 12-bit sensor; for >12-bit data the uint8 cast
        # would otherwise overflow (modulo-256 "wrapping"). Derive the minimum
        # shift from the largest value seen (maxval >> shift <= 255) and ratchet
        # it up only, so a deeper camera scales correctly without per-frame
        # brightness flicker. The reduction runs on the already cropped+subsampled
        # frame, so it is cheap.
        maxval = int(src.max())
        if maxval > 0:
            needed = maxval.bit_length() - 8
            if needed > self._u16_shift:
                self._u16_shift = needed
        # Two passes over the data, zero allocations. ``np.right_shift``
        # requires matching dtypes for ``out``, hence the u16 scratch
        # buffer plus ``np.copyto`` with ``casting='unsafe'`` for the
        # truncation to u8.
        self._levels.low, self._levels.high = 0.0, float(2 ** (8 + self._u16_shift) - 1)
        np.right_shift(src, self._u16_shift, out=self._u16_tmp)
        np.copyto(self._u8_buf, self._u16_tmp, casting='unsafe')
        return self._u8_buf

    def run(self):
        """Start polling frames without timer - wait and push immediately."""
        self._running = True
        self._logger.info(f"StreamWorker started with update period {self._updatePeriod}s")
        frameReadAttempts = 0
        last_detector_frame_number = -1
        # Transport-side latency metrics, exposed via getStreamDiagnostics():
        # if the camera-side stats stay fresh but emit_ms/fps_emit here degrade,
        # the buildup is in encode/socket; if BOTH look healthy while the browser
        # lags, the buildup is in the frontend.
        self.stats = {
            "frames_emitted": 0,
            "emit_ms_avg": 0.0,   # encode + socket emit cost per frame
            "emit_ms_max": 0.0,
            "fps_emit": 0.0,      # achieved outgoing frame rate
            "_last_emit_t": None,
        }
        while self._running:
            try:
                self._updatePeriod = self._params.throttle_ms / 1000.0  # Update in case params changed # TODO: This is a weird place to change it
                # Check if enough time has passed since last frame
                if (time.time() - self._last_frame_time) >= self._updatePeriod:  # TODO: and  imswitch.__is_stream_ready_for_sending__
                    # Get frame with actual detector frame number
                    result = self._detector.getLatestFrame(returnFrameNumber=True)

                    if isinstance(result, tuple) and len(result) == 2:
                        frame, detector_frame_number = result
                    else:
                        frame = result
                        detector_frame_number = None

                    # Broadcast frame to other controllers (HistogrammController, InLineHoloController, etc.)
                    # This is DISABLED by default for performance - enable via enableFrameBroadcast()
                    # Controllers that need frames should use getCachedFrame() or subscribe explicitly
                    if frame is not None and self._broadcast_frames:
                        self.sigUpdateFrame.emit(self._detector.name, frame, False, False, self._detector.pixelSizeUm, True) # (str, np.ndarray, bool, bool, float, bool)

                    if frame is not None and (detector_frame_number is None
                                              or detector_frame_number != last_detector_frame_number):
                        self.lastNewFrameAt = time.monotonic()

                    if (frame is None and last_detector_frame_number == detector_frame_number) and frameReadAttempts > 3:
                        self._logger.warning("Frame capture failed, stopping worker (Frame none or no new frame: {})".format(detector_frame_number==last_detector_frame_number))
                        self.stoppedOnFailure = True
                        self._running = False
                        break  # No frame available, but not an error - keep running
                    else:
                        frameReadAttempts = 0  # Reset attempts on successful read

                    last_detector_frame_number = detector_frame_number

                    # A detector that has nothing to show returns None (e.g. the
                    # FLIM card while disarmed). Encoding that would raise inside
                    # _captureAndEmit and log once per throttle tick, so skip the
                    # emit and keep the worker alive for when frames resume.
                    if frame is None:
                        self._last_frame_time = time.time()
                        continue

                    _t0 = time.time()
                    frameResult = self._captureAndEmit(frame, detector_frame_number)
                    _dt_ms = (time.time() - _t0) * 1000.0
                    st = self.stats
                    st["frames_emitted"] += 1
                    st["emit_ms_avg"] = _dt_ms if st["frames_emitted"] == 1 \
                        else 0.95 * st["emit_ms_avg"] + 0.05 * _dt_ms
                    if _dt_ms > st["emit_ms_max"]:
                        st["emit_ms_max"] = _dt_ms
                    if st["_last_emit_t"] is not None and _t0 > st["_last_emit_t"]:
                        _inst = 1.0 / (_t0 - st["_last_emit_t"])
                        st["fps_emit"] = _inst if st["fps_emit"] == 0.0 \
                            else 0.95 * st["fps_emit"] + 0.05 * _inst
                    st["_last_emit_t"] = _t0
                    self._last_frame_time = time.time()

                    # Only stop on explicit failure, not on None frames
                    if frameResult is False and frameReadAttempts > 3:  # Explicitly check for False, not None
                        self._logger.warning("Frame capture failed, stopping worker")
                        self.stoppedOnFailure = True
                        self._running = False
                        break
                    else:
                        frameReadAttempts = 0  # Reset attempts on successful read
                        
                    frameReadAttempts += 1
                else:
                    # Sleep for a small amount to avoid busy waiting
                    time.sleep(0.01)

            except Exception as e:
                self._logger.error(f"Error in StreamWorker loop: {e}")
                time.sleep(0.1)  # Brief pause on error
                # Continue running unless explicitly stopped

        self._logger.info("StreamWorker run loop exited")

    def stop(self):
        """Stop polling frames."""
        self._running = False
        self._logger.info("StreamWorker stopped")

    def enableFrameBroadcast(self, enable: bool = True):
        """
        Enable or disable frame broadcasting to other controllers.
        
        When enabled, sigUpdateFrame is emitted for each captured frame,
        allowing controllers like HistogrammController to receive updates.
        
        WARNING: This can significantly impact performance if many controllers
        are connected. Consider using getCachedFrame() instead for on-demand access.
        
        Args:
            enable: True to enable broadcasting, False to disable
        """
        self._broadcast_frames = enable
        self._logger.info(f"Frame broadcasting {'enabled' if enable else 'disabled'}")

    @abstractmethod
    def _captureAndEmit(self, frame, detector_frame_number=None):
        """Capture frame from detector, encode it, and emit processed data."""
        pass


class BinaryStreamWorker(StreamWorker):
    """Worker for binary frame streaming with LZ4/Zstandard compression."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_id = 0  # Unified frame counter (will sync with detector frame number)
        # Import compression libraries on demand
        self._encoder = None

    def _get_encoder(self):
        """Get or create encoder with current parameters."""
        try:
            from imswitch.imcommon.framework.binary_streaming import BinaryFrameEncoder
            return BinaryFrameEncoder(
                compression_algorithm=self._params.compression_algorithm,
                compression_level=self._params.compression_level,
                subsampling_factor=self._step,
            )
        except ImportError:
            self._logger.error("BinaryFrameEncoder not available")
            return None

    def _captureAndEmit(self, frame, detector_frame_number=None):
        """Capture frame from detector, compress it, and emit pre-formatted socket.io message."""
        try:

            # Use detector frame number if available, otherwise use our counter
            if detector_frame_number is not None:
                self._frame_id = detector_frame_number
            else:
                self._frame_id = (self._frame_id + 1) % 65536  # Handle rollover at 16-bit boundary

            # Get detector info
            detector_name = self._detector.name
            pixel_size = 1.0
            try:
                pixel_size = self._detector.pixelSizeUm[-1]
            except:
                pass

            # Ensure frame is contiguous and proper type
            frame = np.ascontiguousarray(frame)
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                frame = np.uint8(frame * 255)
            if frame.dtype not in [np.uint8, np.uint16]:
                frame = np.uint8(frame)

            whole = frame
            frame = self._cropped(frame)

            # Get encoder
            encoder = self._get_encoder()
            if encoder is None:
                self._logger.error("Failed to get encoder")
                return False  # This is a real error

            # Encode frame
            packet, encoding_metadata = encoder.encode_frame(frame)

            # Create unified metadata structure
            metadata = {
                'server_timestamp': time.time(),
                'frame_id': self._frame_id,  # Unified field name
                'detector_name': detector_name,
                'pixel_size': float(pixel_size),
                'format': 'binary',
                'protocol': 'binary'
            }
            # Merge encoding metadata (compression info, etc.)
            metadata.update(encoding_metadata)
            metadata.update(self._about(whole, frame))

            # Create pre-formatted message for socket.io
            message = {
                'type': 'binary_frame',
                'event': 'frame',
                'data': packet,
                'metadata': metadata
            }

            # Emit pre-formatted message
            self.sigStreamFrame.emit(message)

            return True

        except Exception as e:
            self._logger.error(f"Error in BinaryStreamWorker: {e}")
            return False  # Real error - stop worker


class JPEGStreamWorker(StreamWorker):
    """Worker for JPEG frame streaming with compression."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_id = 0  # Unified frame counter (will sync with detector frame number)
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            self._logger.error("opencv-python required for JPEG streaming")
            self._cv2 = None
        # Shared cv2.imencode wrapper (see _JpegEncoder).
        self._jpeg = _JpegEncoder(logger=self._logger)
        if self._jpeg.backend == "none" and self._cv2 is None:
            self._logger.error(
                "No JPEG encoder available (cv2 missing)."
            )

    def _captureAndEmit(self, frame, detector_frame_number=None):
        """Capture frame from detector, encode as JPEG, and emit pre-formatted socket.io message."""
        if self._cv2 is None:
            return False  # This is a configuration error

        try:
            # Use detector frame number if available, otherwise use our counter
            if detector_frame_number is not None:
                self._frame_id = detector_frame_number
            else:
                self._frame_id = (self._frame_id + 1) % 65536  # Handle rollover at 16-bit boundary

            # Get detector info
            detector_name = self._detector.name
            pixel_size = 1.0
            try:
                pixel_size = self._detector.pixelSizeUm[-1]
            except:
                pass

            if frame is None:
                self._logger.warning("Received None frame, skipping")
                return None  # Not an error, but skip processing

            # Order matters for large sensors: shrink the frame BEFORE
            # converting dtype, so the dtype cast runs on the small frame,
            # not the full sensor. ``crop_size`` is interpreted in sensor
            # pixels (unchanged semantics from the previous implementation).
            #
            # 1) Crop (slice view, no copy).
            whole = frame
            frame = detail = self._cropped(frame)

            # 2) Subsample (stride view, no copy).
            frame = frame[::self._step, ::self._step]

            # 3) Convert uint16 → uint8 via right-shift, into a preallocated
            # buffer (see StreamWorker._u16_to_u8_no_alloc). Avoids both the
            # float64 intermediate the old ``frame / 16`` produced AND the
            # per-frame alloc that ``(frame >> 4).astype(np.uint8)`` does.
            if frame.dtype in (np.uint16, np.uint8):
                frame = self._to_u8(frame)

            # 4) Ensure C-contiguous for the encoder. The preallocated
            # buffer above is contiguous, so this is a no-op on the u16
            # path; it covers the uint8-input path where step 2 produced
            # a strided view.
            if not frame.flags.c_contiguous:
                frame = np.ascontiguousarray(frame)

            # 5) Convert RGB → BGR for JPEG encoding (both libjpeg-turbo and
            # OpenCV expect BGR for 3-channel input).
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                if self._cv2 is not None:
                    frame = self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
                else:
                    # No cv2 — flip channel order in NumPy.
                    frame = np.ascontiguousarray(frame[..., ::-1])

            # 6) Encode as JPEG (cv2.imencode via _JpegEncoder).
            try:
                jpeg_bytes = self._jpeg.encode(frame, self._params.jpeg_quality)
                success = True
            except Exception as enc_err:
                self._logger.warning(f"JPEG encode failed: {enc_err!r}")
                jpeg_bytes = b''
                success = False

            if success:
                # Encode the JPEG bytes as a base64 string. The frontend
                # consumes ``data:image/jpeg;base64,<liveViewImage>`` in a
                # plain <img>, which is the simplest, most robust path
                # (the raw-bytes/Blob experiment was reverted). msgpack
                # ships the string as-is.
                encoded_image = base64.b64encode(jpeg_bytes).decode('utf-8')

                # Create unified metadata structure
                metadata = {
                    'server_timestamp': time.time(),
                    'frame_id': self._frame_id,  # Unified field name
                    'detector_name': detector_name,
                    'pixel_size': float(pixel_size),
                    'format': 'jpeg',
                    'protocol': 'jpeg',
                    'jpeg_quality': self._params.jpeg_quality
                }
                metadata.update(self._about(whole, detail, histogram=True))

                # Create pre-formatted message for socket.io
                # Use unified 'frame' event for consistency with binary
                message = {
                    'type': 'jpeg_frame',
                    'event': 'frame',
                    'data': {
                        'image': encoded_image,
                        'metadata': metadata
                    }
                }

                # Emit pre-formatted message
                self.sigStreamFrame.emit(message)

                return True
            else:
                self._logger.warning("JPEG encoding failed")
                return None  # Encoding failed, but keep trying

        except Exception as e:
            self._logger.error(f"Error in JPEGStreamWorker: {e}")
            return False  # Real error - stop worker


class MJPEGStreamWorker(StreamWorker):
    """
    Worker for MJPEG HTTP streaming.
    Replaces RecordingController.video_feeder functionality.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_queue = queue.Queue(maxsize=10)
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            self._logger.error("opencv-python required for MJPEG streaming")
            self._cv2 = None
        # Shared cv2.imencode wrapper (see _JpegEncoder).
        self._jpeg = _JpegEncoder(logger=self._logger)
        if self._jpeg.backend == "none" and self._cv2 is None:
            self._logger.error(
                "No JPEG encoder available (cv2 missing)."
            )

    def _captureAndEmit(self, frame, detector_frame_number=None):
        """Capture frame and put in queue for MJPEG streaming."""
        if self._cv2 is None and self._jpeg.backend == "none":
            return False  # This is a configuration error

        try:
            if frame is None:
                self._logger.warning("Received None frame, skipping")
                return None

            # Same ordering as JPEGStreamWorker: shrink first, then convert
            # dtype, so the cast runs on the small frame. The previous
            # ``np.min / np.max → float → cast`` did 4+ full-frame passes in
            # float64 — the worst case for large sensors. We use the same
            # fixed right-shift as JPEGStreamWorker for consistency. This
            # trades per-frame auto-stretch for ~10x lower CPU; if
            # auto-stretch is needed in MJPEG specifically, compute
            # vmin/vmax on the already-subsampled thumbnail (step 2 below).

            # 1) Crop (view).
            frame = self._cropped(frame)

            # 2) Subsample (view). The MJPEG worker previously skipped this
            # entirely, encoding the full sensor every frame — single biggest
            # win on this path.
            frame = frame[::self._step, ::self._step]

            # 3) Convert to uint8.
            if frame.dtype in (np.uint16, np.uint8):
                frame = self._to_u8(frame)      # the levels, as in JPEGStreamWorker
            else:
                # Float or other dtype: rare path. Keep the previous min/max
                # stretch, but it now runs on the already-cropped+subsampled
                # frame (≪ 1/16 the cost) instead of the full sensor.
                vmin = float(frame.min())
                vmax = float(frame.max())
                if vmax > vmin:
                    frame = ((frame - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
                else:
                    frame = np.zeros(frame.shape, dtype=np.uint8)

            # 4) Ensure C-contiguous for cv2.imencode.
            if not frame.flags.c_contiguous:
                frame = np.ascontiguousarray(frame)

            # 5) Convert RGB → BGR for JPEG encoding (both libjpeg-turbo and
            # OpenCV expect BGR for 3-channel input).
            if len(frame.shape) == 3 and frame.shape[2] == 3:  # TODO: Is this correct for all RGB cameras?
                if self._cv2 is not None:
                    frame = self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
                else:
                    frame = np.ascontiguousarray(frame[..., ::-1])

            # 6) Encode as JPEG (cv2.imencode via _JpegEncoder).
            try:
                jpeg_bytes = self._jpeg.encode(frame, self._params.jpeg_quality)
                success = True
            except Exception as enc_err:
                self._logger.warning(f"MJPEG encode failed: {enc_err!r}")
                jpeg_bytes = b''
                success = False

            if success:
                # Build MJPEG frame with proper headers
                header = (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n'
                )
                content_length = f'Content-Length: {len(jpeg_bytes)}\r\n\r\n'.encode('ascii')
                mjpeg_frame = header + content_length + jpeg_bytes + b'\r\n'

                # Put in queue, drop frame if full
                try:
                    self._frame_queue.put_nowait(mjpeg_frame)
                except queue.Full:
                    pass  # Drop frame if queue is full
                return True
            else:
                self._logger.warning("MJPEG encoding failed")
                return None  # Encoding failed, but keep trying

        except Exception as e:
            self._logger.error(f"Error in MJPEGStreamWorker: {e}")
            return False  # Real error - stop worker

    def get_frame(self, timeout=1.0):
        """Get next frame from queue (for HTTP streaming)."""
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None


class WebRTCStreamWorker(StreamWorker):
    """
    Worker for WebRTC streaming using aiortc.
    Provides low-latency real-time streaming using WebRTC protocol.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._video_track = None
        self._frame_queue = queue.Queue(maxsize=2)  # Small queue for latest frames

        try:
            from aiortc import VideoStreamTrack
            import av
            self._VideoStreamTrack = VideoStreamTrack
            self._av = av
            self._has_webrtc = True
        except ImportError:
            self._logger.error("aiortc and av required for WebRTC streaming")
            self._has_webrtc = False

    def _captureAndEmit(self, frame, detector_frame_number=None):
        """Capture frame, prepare it fully for av.VideoFrame, and enqueue.

        All the expensive preprocessing (dtype cast, crop, subsample,
        grayscale→RGB, target-size resize, even-dim alignment) runs *here*
        on the StreamWorker thread instead of inside ``recv()`` on the
        aiortc event loop. The queue therefore holds frames that are
        rgb24, contiguous, even-dimensioned, and already at the target
        size — ``recv()`` only needs to wrap them in ``av.VideoFrame``.
        """
        if not self._has_webrtc:
            return False  # This is a configuration error

        try:
            if frame is None:
                return None

            # 1) Crop (view).
            frame = self._cropped(frame)

            # 2) Subsample via stride slice (view; cheap).
            frame = frame[::self._step, ::self._step]

            # 3) uint16 → uint8. Preallocated-buffer right-shift; matches
            # JPEG/MJPEG workers. (For genuinely 16-bit data this
            # discards 4 low bits — fine for a lossy WebRTC codec.)
            if frame.dtype in (np.uint16, np.uint8):
                frame = self._to_u8(frame)
            else:
                # Rare path: float or other dtype. Run min/max stretch on
                # the already-cropped+subsampled frame, not the full sensor.
                vmin = float(frame.min())
                vmax = float(frame.max())
                if vmax > vmin:
                    frame = ((frame - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
                else:
                    frame = np.zeros(frame.shape, dtype=np.uint8)

            # 4) Make sure it's RGB-channels-last for av.VideoFrame("rgb24").
            if frame.ndim == 2:
                # Grayscale → RGB via broadcasting (no extra alloc beyond
                # the final contiguous copy below).
                frame = np.repeat(frame[..., None], 3, axis=2)
            elif frame.ndim == 3 and frame.shape[2] == 1:
                frame = np.repeat(frame, 3, axis=2)
            elif frame.ndim == 3 and frame.shape[2] == 4:
                frame = frame[:, :, :3]

            # 5) Target size: respect ``max_width`` and a hard 720p cap so
            # software libx264 inside aiortc can keep up on a Pi 5. This
            # used to run inside ``recv()`` — moving it here means the
            # asyncio loop only does the lightweight VideoFrame wrap.
            orig_h, orig_w = frame.shape[:2]
            max_width = int(getattr(self._params, "max_width", 1280)) or orig_w
            # Hard cap to 720p — pi5 software h264 can't handle more
            # at any reasonable framerate.
            hard_w_cap = 1280
            target_w = min(max_width, hard_w_cap)

            if orig_w > target_w:
                scale = target_w / orig_w
                new_w = int(orig_w * scale)
                new_h = int(orig_h * scale)
                # Even dims (codec requirement).
                new_w -= new_w % 2
                new_h -= new_h % 2
                try:
                    import cv2
                    frame = cv2.resize(
                        frame, (new_w, new_h), interpolation=cv2.INTER_AREA
                    )
                except ImportError:
                    # No cv2: stride-subsample down by a power of 2 as a
                    # last resort. Loses aspect-ratio precision but
                    # functional.
                    step = max(1, orig_w // new_w)
                    frame = frame[::step, ::step]

            # 6) Strip a row/col if necessary to land on even dims.
            h, w = frame.shape[:2]
            if w % 2:
                frame = frame[:, : w - 1]
            if h % 2:
                frame = frame[: h - 1, :]

            # 7) Contiguous, ready for av.VideoFrame.from_ndarray("rgb24").
            if not frame.flags.c_contiguous:
                frame = np.ascontiguousarray(frame)

            # Single-slot semantics: drop any stale frame, push the new
            # one. Lowest latency at the cost of dropping intermediate
            # frames when the consumer is slow — exactly what WebRTC
            # wants for live preview.
            while not self._frame_queue.empty():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self._frame_queue.put_nowait(frame)
                return True
            except queue.Full:
                return None

        except Exception as e:
            self._logger.error(f"Error in WebRTCStreamWorker: {e}")
            return False  # Real error - stop worker

    def get_video_track(self):
        """Get or create video track for WebRTC."""
        if self._video_track is None and self._has_webrtc:
            track_wrapper = DetectorVideoTrack(
                self._frame_queue,
                self._detector.name,
                self._VideoStreamTrack,
                self._av,
                self._params  # Pass stream parameters
            )
            # Return the actual track, not the wrapper
            self._video_track = track_wrapper._track
        return self._video_track


class DetectorVideoTrack:
    """Custom video track that reads frames from detector queue."""

    def __init__(self, frame_queue, detector_name, VideoStreamTrack, av, stream_params=None):
        self._queue = frame_queue
        self._detector_name = detector_name
        self._av = av
        self._stream_params = stream_params or StreamParams(protocol='webrtc')
        self._logger = initLogger(self)

        # Create custom track class that inherits from VideoStreamTrack
        class CustomVideoTrack(VideoStreamTrack):
            def __init__(inner_self):
                super().__init__()
                inner_self.kind = "video"
                inner_self._queue = frame_queue
                inner_self._av = av
                inner_self._timestamp = 0
                inner_self._stream_params = stream_params or StreamParams(protocol='webrtc')
                inner_self._logger = initLogger(inner_self)
                # time_base must be a Fraction, not a float
                from fractions import Fraction
                inner_self._time_base = Fraction(1, 30)  # 30 fps

            async def recv(inner_self):
                """Receive next video frame."""

                # Try to get frame from queue with shorter timeout for faster response
                frame = None
                start_time = asyncio.get_event_loop().time()
                timeout = 0.1  # Reduced from 0.5 to 0.1 seconds for faster response

                # Try to get the latest frame immediately
                try:
                    frame = inner_self._queue.get_nowait()
                except queue.Empty:
                    # If no frame available, wait briefly
                    for _ in range(3):  # Max 3 attempts, 30ms total
                        await asyncio.sleep(0.01)
                        try:
                            frame = inner_self._queue.get_nowait()
                            break
                        except queue.Empty:
                            continue

                if frame is None:
                    # Use last frame if available, otherwise create a small placeholder frame.
                    if hasattr(inner_self, '_last_frame') and inner_self._last_frame is not None:
                        frame = inner_self._last_frame  # already prepared by producer
                    else:
                        # Create a small black frame to reduce bandwidth.
                        frame = np.zeros((240, 320, 3), dtype=np.uint8)
                        inner_self._logger.info("Using placeholder frame")
                else:
                    # Frames coming out of the queue are already rgb24,
                    # contiguous, even-dimensioned, and sized to the WebRTC
                    # target by WebRTCStreamWorker._captureAndEmit. We just
                    # need to wrap them. Keep one as a fallback for the
                    # next empty-queue tick.
                    inner_self._last_frame = frame

                # Defensive sanity checks — cheap and protect against an
                # accidental upstream change. If any of these trigger
                # we'd rather pay a one-frame cv2 hit than send a malformed
                # buffer to libx264.
                if frame.ndim == 2:
                    frame = np.repeat(frame[..., None], 3, axis=2)
                elif frame.ndim == 3 and frame.shape[2] == 1:
                    frame = np.repeat(frame, 3, axis=2)
                elif frame.ndim == 3 and frame.shape[2] == 4:
                    frame = frame[:, :, :3]
                if not frame.flags.c_contiguous:
                    frame = np.ascontiguousarray(frame)
                h, w = frame.shape[:2]
                if (w % 2) or (h % 2):
                    frame = frame[: h - (h % 2), : w - (w % 2)]

                try:
                    new_frame = inner_self._av.VideoFrame.from_ndarray(frame, format="rgb24")
                    new_frame.pts = inner_self._timestamp
                    new_frame.time_base = inner_self._time_base
                    inner_self._timestamp += 1
                    return new_frame
                except Exception as e:
                    inner_self._logger.warning(f"Error creating av.VideoFrame: {e}, using fallback frame")
                    # If frame creation fails, create a minimal frame
                    fallback_frame = np.zeros((240, 320, 3), dtype=np.uint8)
                    new_frame = inner_self._av.VideoFrame.from_ndarray(fallback_frame, format="rgb24")
                    new_frame.pts = inner_self._timestamp
                    new_frame.time_base = inner_self._time_base
                    inner_self._timestamp += 1
                    return new_frame

        self._track = CustomVideoTrack()

    def __getattr__(self, name):
        """Delegate attribute access to the underlying track."""
        return getattr(self._track, name)


class WebRTCOfferRequest(BaseModel):
    """Request model for WebRTC offer."""
    sdp: str
    sdp_type: str  # Should be "offer"
    detectorName: Optional[str] = None
    params: Optional[Dict[str, Any]] = None  # Stream parameters


class LiveViewController(LiveUpdatedController):
    """
    Centralized controller for all live streaming functionality.
    Manages per-detector streaming with dedicated worker threads.
    Only one protocol can be active per detector at a time.
    """

    sigStreamStarted = Signal(str, str)      # (detectorName, protocol)
    sigStreamStopped = Signal(str, str)      # (detectorName, protocol)
    sigStreamFrame = Signal(dict)            # Pre-formatted socket.io message

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)

        # Active streams: {detectorName: (protocol, StreamWorker)}
        # Only one protocol per detector allowed
        self._activeStreams: Dict[str, tuple] = {}
        self._streamThreads: Dict[str, threading.Thread] = {}
        self._streamIsRunning = False
        self._streamLock = threading.Lock()  # Protects _activeStreams and _streamThreads
        # One stream start or stop at a time. Without it two concurrent starts for
        # one detector both passed the "already running" check; the first worker
        # was then overwritten in _activeStreams and kept sending frames that no
        # stop could reach.
        self._lifecycleLock = threading.RLock()
        self._stopLater = set()     # cameras to stop once a scan no longer needs them

        # WebRTC peer connections: {detectorName: RTCPeerConnection}
        self._webrtc_peers: Dict[str, Any] = {}
        self._webrtc_loop = None
        self._webrtc_loop_thread = None

        # Global stream parameters per protocol (defaults)
        self._streamParams: Dict[str, StreamParams] = {
            'binary': StreamParams(protocol='binary'),
            'jpeg': StreamParams(protocol='jpeg'),
            'mjpeg': StreamParams(protocol='mjpeg'),
            'webrtc': StreamParams(protocol='webrtc'),
        }

        # Per-detector stream parameters: {detectorName: StreamParams}
        # Stores the last-used params for each detector so they survive detector switches.
        self._detectorParams: Dict[str, StreamParams] = {}

        # Load per-detector defaults from the setup config (DetectorInfo.defaultStreamSettings).
        # These are *fixed* defaults — the frontend can override them for the
        # current session via setStreamParameters but cannot persist changes
        # back to the config. They are seeded into _detectorParams here so
        # the first startLiveView() call uses them.
        self._loadDetectorDefaultsFromConfig()
        self._loadKeptStreamParams()

        # Connect to communication channel signals
        self._commChannel.sigStartLiveAcquistion.connect(self._onStartLiveAcquisition)
        self._commChannel.sigStopLiveAcquisition.connect(self._onStopLiveAcquisition)
        '''
        TODO: need to handle 
        
            self.execOnAll(lambda c: c.stopAcquisition(), condition=lambda c: c.forAcquisition)
            self.sigAcquisitionStopped.emit()
            self.execOnAll(lambda c: c.startAcquisition(), condition=lambda c: c.forAcquisition)
            self.sigAcquisitionStarted.emit()
            '''
        self._logger.info("LiveViewController initialized")

    # What the user chose for a camera's stream is kept over a restart, in the config folder.
    # Not kept: the detail window (after a restart the whole field is shown) and everything
    # that is the setup's business (STUN servers, frame fan-out).
    KEPT = ("protocol", "compression_algorithm", "compression_level", "subsampling_factor",
            "throttle_ms", "jpeg_quality", "auto_contrast", "window_low", "window_high",
            "max_width")

    def _keptPath(self):
        from imswitch.imcommon.model import dirtools
        return os.path.join(dirtools.UserFileDirs.Config, "liveview_streams.json")

    def _loadKeptStreamParams(self) -> None:
        """The stream settings of the last session on top of the setup's defaults."""
        try:
            with open(self._keptPath(), encoding="utf-8") as f:
                kept = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            self._logger.warning(f"Stream settings of the last session not read: {e}")
            return
        for name, values in kept.items():
            if not isinstance(values, dict) or values.get("protocol") not in self._streamParams:
                continue
            base = self._detectorParams.get(name) or StreamParams()
            self._detectorParams[name] = StreamParams.from_dict(
                {**base.to_dict(), **{k: v for k, v in values.items() if k in self.KEPT}})

    def _keepStreamParams(self) -> None:
        """Write the stream settings of all cameras (a crash mid-write keeps the old file)."""
        try:
            path = self._keptPath()
            kept = {name: {k: getattr(p, k) for k in self.KEPT}
                    for name, p in self._detectorParams.items()}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(kept, f, indent=1)
            os.replace(path + ".tmp", path)
        except Exception as e:
            self._logger.warning(f"Stream settings not kept for the next session: {e}")

    def _loadDetectorDefaultsFromConfig(self) -> None:
        """Seed per-detector stream params from ``DetectorInfo.defaultStreamSettings``.

        Called once during ``__init__``. Each detector's defaultStreamSettings
        dict (from setup JSON) is merged on top of the global protocol
        defaults and stored in ``_detectorParams[detectorName]``. Any later
        ``startLiveView`` call without explicit params will use this entry,
        giving each camera its own sensible default protocol + subsampling.
        default dict structure example:
        "defaultStreamSettings": {
            "protocol": "jpeg",
            "jpeg_quality": 80,
            "subsampling_factor": 4,
            "throttle_ms": 50,
            "broadcast_frames": false   // optional; default true. Set false
                                        // on large sensors to skip the
                                        // per-frame fan-out to Histogram/
                                        // FFT/Holo/RecordingService.
        }
        """
        detector_infos = {}
        try:
            if hasattr(self, '_setupInfo') and self._setupInfo is not None:
                detector_infos = getattr(self._setupInfo, 'detectors', None) or {}
        except Exception:
            detector_infos = {}

        for detector_name, info in detector_infos.items():
            try:
                defaults = getattr(info, 'defaultStreamSettings', None) or {}
                if not isinstance(defaults, dict) or not defaults:
                    continue
                protocol = str(defaults.get('protocol') or 'binary').lower()
                if protocol not in self._streamParams:
                    self._logger.warning(
                        f"Detector {detector_name}: unknown defaultStreamSettings.protocol "
                        f"'{protocol}', falling back to 'binary'."
                    )
                    protocol = 'binary'

                # Start from the global protocol baseline so we don't drop
                # required fields, then layer the detector-specific defaults
                # on top.
                base = self._streamParams[protocol].to_dict()
                base.update({k: v for k, v in defaults.items() if k != 'protocol'})
                base['protocol'] = protocol

                # StreamParams.from_dict is lenient about unknown keys.
                try:
                    params = StreamParams.from_dict(base)
                except Exception:
                    params = StreamParams(protocol=protocol)
                    for k, v in defaults.items():
                        if k != 'protocol' and hasattr(params, k):
                            setattr(params, k, v)

                self._detectorParams[detector_name] = params
                self._logger.info(
                    f"Detector {detector_name}: loaded default stream settings "
                    f"protocol={protocol}, subsampling={getattr(params, 'subsampling_factor', '?')}"
                )
            except Exception as e:
                self._logger.warning(
                    f"Failed to load defaultStreamSettings for detector {detector_name}: {e}"
                )

    def _get_or_create_webrtc_loop(self):
        """Get or create a persistent event loop for WebRTC in a separate thread."""
        if self._webrtc_loop is None or not self._webrtc_loop.is_running():
            import asyncio

            def run_loop():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._webrtc_loop = loop
                self._logger.info("WebRTC event loop started")
                loop.run_forever()

            self._webrtc_loop_thread = threading.Thread(target=run_loop, daemon=True)
            self._webrtc_loop_thread.start()

            # Wait for loop to be ready
            import time
            max_wait = 2.0
            start = time.time()
            while self._webrtc_loop is None and (time.time() - start) < max_wait:
                time.sleep(0.01)

        return self._webrtc_loop

    def _stop_webrtc_loop(self):
        """Stop the WebRTC event loop."""
        if self._webrtc_loop and self._webrtc_loop.is_running():
            self._webrtc_loop.call_soon_threadsafe(self._webrtc_loop.stop)
            if self._webrtc_loop_thread:
                self._webrtc_loop_thread.join(timeout=1.0)
            self._webrtc_loop = None
            self._webrtc_loop_thread = None
            self._logger.info("WebRTC event loop stopped")

    def _onStartLiveAcquisition(self, start: bool):
        """Handle start live acquisition signal."""
        if start:
            self._logger.info("Received start live acquisition signal")
            # This can be used to automatically start default streaming
            # For now, streaming is explicitly controlled via API
        else:
            self._logger.info("Received stop live acquisition signal")

    def _onStopLiveAcquisition(self, stop: bool):
        """Handle stop live acquisition signal."""
        if stop:
            self._logger.info("Stopping all live acquisitions")
            # Stop all active streams (take snapshot of keys under lock)
            with self._streamLock:
                detector_names = list(self._activeStreams.keys())
            for detector_name in detector_names:
                self.stopLiveView(detector_name, stopCamera=False)

    @APIExport()
    def getLiveViewActive(self) -> bool:
        """Check if any live view stream is currently active."""

        return bool(len(self._activeStreams) > 0)

    @APIExport()
    def getLongExposureInfo(self, detectorName: Optional[str] = None) -> Dict[str, Any]:
        """Report whether the detector's exposure rules out a live stream.

        The frontend calls this before auto-starting the stream on page load and
        after every exposure change, so a long-exposure setup never ends up with
        a stream that just times out.

        Returns a dict with ``exposureMs``, ``thresholdMs`` and
        ``isLongExposure``.
        """
        try:
            if detectorName is None:
                detectorName = self._master.detectorsManager.getCurrentDetectorName()
            detector = self._master.detectorsManager[detectorName]
            exposureMs = getDetectorExposureMs(detector)
            return {
                "detector": detectorName,
                "exposureMs": exposureMs,
                "thresholdMs": LONG_EXPOSURE_THRESHOLD_MS,
                "isLongExposure": exposureMs > LONG_EXPOSURE_THRESHOLD_MS,
            }
        except Exception as e:
            self._logger.warning(f"Could not determine long-exposure state: {e}")
            return {
                "detector": detectorName,
                "exposureMs": 0.0,
                "thresholdMs": LONG_EXPOSURE_THRESHOLD_MS,
                "isLongExposure": False,
                "error": str(e),
            }

    @APIExport()
    def stopLiveViewForLongExposure(self, detectorName: Optional[str] = None) -> Dict[str, Any]:
        """Stop any running stream if the exposure is now above the threshold.

        Called after an exposure change. A no-op when the exposure is short or
        no stream is running, so it is safe to fire on every change.
        """
        info = self.getLongExposureInfo(detectorName)
        if not info.get("isLongExposure"):
            return {**info, "stopped": False}

        with self._streamLock:
            streaming = list(self._activeStreams.keys())
        stopped = []
        for name in streaming:
            try:
                self.stopLiveView(name)
                stopped.append(name)
            except Exception as e:
                self._logger.error(f"Failed to stop stream for {name}: {e}")
        if stopped:
            self._logger.info(
                f"Stopped live view on {', '.join(stopped)}: exposure "
                f"{info['exposureMs']:.0f} ms exceeds {LONG_EXPOSURE_THRESHOLD_MS:.0f} ms. "
                f"Use Snap to capture single frames."
            )
        return {**info, "stopped": bool(stopped), "stoppedDetectors": stopped}

    @APIExport(requestType="POST")
    def startLiveView(self, detectorName: Optional[str] = None, protocol: str = "jpeg",
                      params: Optional[Dict[str, Any]] = None,
                      force: bool = False) -> Dict[str, Any]:
        """
        Start live streaming for a specific detector.
        Only one protocol can be active per detector at a time.

        Args:
            detectorName: Name of detector to stream from (None = first available)
            protocol: Streaming protocol (binary, jpeg, mjpeg, webrtc)
            params: Optional parameters to override defaults
            force: Start even when the exposure exceeds
                ``LONG_EXPOSURE_THRESHOLD_MS``. Without it such a request is
                refused with ``status="long_exposure"`` so the UI can offer Snap
                instead of a stream that would only time out.

        Returns:
            Dictionary with status and stream info
            
        Example:
            -> binary
            params: {"compression_algorithm": "lz4", "compression_level": 0, "subsampling_factor": 4, "throttle_ms": 50}
            -> jpeg
            params: {"jpeg_quality": 80, "subsampling_factor": 4, "throttle_ms": 50}
            -> mjpeg
            params: {"jpeg_quality": 80, "throttle_ms": 50}
            -> webrtc
            params: {"stun_servers": ["stun:stun.l.google.com:19302"], "turn_servers": []}
        """
        with self._lifecycleLock:
            return self._startLiveView(detectorName, protocol, params, force)

    def _startLiveView(self, detectorName, protocol, params, force) -> Dict[str, Any]:
        try:
            # Get detector
            if detectorName is None:
                detectorName = self._master.detectorsManager.getAllDeviceNames()[0]
            detector = self._master.detectorsManager[detectorName]

            # A stream at multi-second exposures delivers a frame slower than
            # the worker's grab timeout, so it would spin on stale/None frames
            # and stop itself anyway. Refuse up front and tell the caller to
            # snap instead — unless it explicitly asked for it.
            exposureMs = getDetectorExposureMs(detector)
            if not force and exposureMs > LONG_EXPOSURE_THRESHOLD_MS:
                self._logger.info(
                    f"Not starting live view on {detectorName}: exposure "
                    f"{exposureMs:.0f} ms exceeds {LONG_EXPOSURE_THRESHOLD_MS:.0f} ms."
                )
                return {
                    "status": "long_exposure",
                    "detector": detectorName,
                    "protocol": protocol,
                    "exposureMs": exposureMs,
                    "thresholdMs": LONG_EXPOSURE_THRESHOLD_MS,
                    "message": (
                        f"Exposure is {exposureMs:.0f} ms (> "
                        f"{LONG_EXPOSURE_THRESHOLD_MS:.0f} ms). Live streaming is "
                        f"disabled at this exposure — use Snap to capture single "
                        f"frames, or pass force=true to stream anyway."
                    ),
                }

            # ensure the detector is actually started
            if not detector._running:
                detector.startAcquisition()

            with self._streamLock:
                # Check if detector already has an active stream
                if detectorName in self._activeStreams:
                    old_protocol, old_worker = self._activeStreams[detectorName]
                    return {
                        "status": "already_running",
                        "detector": detectorName,
                        "protocol": old_protocol,
                        "message": f"Stream already active for {detectorName} with protocol {old_protocol}. Stop it first."
                    }

            # Resolve effective stream parameters. Priority:
            # 1. Explicit params from this call
            # 2. Previously saved per-detector params (matching the requested protocol)
            # 3. Global protocol defaults
            global_params = self._streamParams.get(protocol, StreamParams(protocol=protocol))
            saved_detector = self._detectorParams.get(detectorName)

            if params:
                # Caller provided explicit overrides — start from global and apply
                stream_params = StreamParams(**global_params.to_dict())
                for key, value in params.items():
                    if hasattr(stream_params, key):
                        setattr(stream_params, key, value)
            elif saved_detector is not None and saved_detector.protocol == protocol:
                # Re-use the params from the last time this detector was streamed
                # with the same protocol
                stream_params = StreamParams(**saved_detector.to_dict())
            elif saved_detector is not None and saved_detector.protocol != protocol:
                # Detector has saved params but for a different protocol —
                # start from global defaults but keep detector-specific settings
                # like subsampling_factor, throttle_ms that are protocol-agnostic
                stream_params = StreamParams(**global_params.to_dict())
                # Carry over common detector-specific settings
                for common_key in ('subsampling_factor', 'throttle_ms', 'crop_size', 'crop_x',
                                   'crop_y', 'auto_contrast', 'window_low', 'window_high'):
                    if hasattr(saved_detector, common_key):
                        setattr(stream_params, common_key, getattr(saved_detector, common_key))
            else:
                stream_params = StreamParams(**global_params.to_dict())

            stream_params.detector_name = detectorName
            stream_params.protocol = protocol

            # Persist effective params for this detector
            self._detectorParams[detectorName] = StreamParams(**stream_params.to_dict())
            self._keepStreamParams()

            # Create appropriate worker
            worker = self._createWorker(detector, protocol, stream_params)
            if worker is None:
                return {
                    "status": "error",
                    "message": f"Failed to create worker for protocol {protocol}"
                }

            # Connect worker signal to controller's signal, which is then handled by noqt
            # The worker emits pre-formatted messages ready for socket.io emission
            worker.sigStreamFrame.connect(self._commChannel.sigUpdateStreamFrame)

            # Frame broadcasting (sigUpdateImage fan-out to every controller's
            # update() — Histogram, FFT, Holo, RecordingService for streaming
            # recordings, ImageController, …) is gated by
            # ``stream_params.broadcast_frames``. Default True preserves prior
            # behaviour; set ``"broadcast_frames": false`` in a detector's
            # ``defaultStreamSettings`` (setup JSON) to turn it off for big
            # sensors where the per-frame fan-out cost is dominant.
            worker.sigUpdateFrame.connect(self._commChannel.sigUpdateImage)
            worker.enableFrameBroadcast(bool(stream_params.broadcast_frames))

            # Start worker in thread
            thread = threading.Thread(target=worker.run, daemon=True)
            thread.start()

            with self._streamLock:
                # Store worker and thread (only protocol and worker, not tuple key)
                self._activeStreams[detectorName] = (protocol, worker)
                self._streamThreads[detectorName] = thread

            # Emit signal
            self.sigStreamStarted.emit(detectorName, protocol)

            self._logger.info(f"Started {protocol} stream for detector {detectorName}")

            return {
                "status": "success",
                "detector": detectorName,
                "protocol": protocol,
                "params": stream_params.to_dict()
            }
        except Exception as e:
            self._logger.error(f"Error starting live view: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    @APIExport()
    def stopLiveView(self, detectorName: Optional[str] = None, stopCamera: bool=True) -> Dict[str, Any]:
        """
        Stop live streaming for a specific detector.
        If detectorName is None, stops the first active stream.
        Protocol is ignored - we only care about the detector.
        
        Args:
            detectorName: Name of detector (None = stop first active detector)
        
        Returns:
            Dictionary with status
        """
        with self._lifecycleLock:
            return self._stopLiveView(detectorName, stopCamera)

    def _stopLiveView(self, detectorName, stopCamera) -> Dict[str, Any]:
        try:
            with self._streamLock:
                # If no detector specified, stop first active stream
                if detectorName is None:
                    if not self._activeStreams:
                        return {
                            "status": "not_running",
                            "message": "No active streams to stop"
                        }
                    detectorName = list(self._activeStreams.keys())[0]

                # Check if detector has active stream
                if detectorName not in self._activeStreams:
                    return {
                        "status": "not_running",
                        "detector": detectorName,
                        "message": f"No active stream for detector {detectorName}"
                    }

                # Get protocol and worker
                protocol, worker = self._activeStreams[detectorName]

            # Stop worker (outside lock — worker.stop() may take time)
            worker.stop()
            # Cut the worker off now: a frame it is still encoding would otherwise
            # reach the clients after the stop. psygnal emits and disconnects under
            # one lock, so nothing gets through once this returns.
            worker.sigStreamFrame.disconnect()
            worker.sigUpdateFrame.disconnect()

            # If it's WebRTC, close the peer connection
            if protocol == "webrtc" and detectorName in self._webrtc_peers:
                import asyncio
                loop = self._get_or_create_webrtc_loop()

                async def close_pc():
                    pc = self._webrtc_peers[detectorName]
                    await pc.close()
                    del self._webrtc_peers[detectorName]
                    self._logger.info(f"Closed WebRTC peer connection for {detectorName}")

                # Schedule close on the event loop
                future = asyncio.run_coroutine_threadsafe(close_pc(), loop)
                try:
                    future.result(timeout=5.0)
                except Exception as e:
                    self._logger.error(f"Error closing WebRTC peer: {e}")

            with self._streamLock:
                # Clean up
                if detectorName in self._activeStreams:
                    del self._activeStreams[detectorName]
                if detectorName in self._streamThreads:
                    del self._streamThreads[detectorName]

            # Emit signal
            self.sigStreamStopped.emit(detectorName, protocol)

            self._logger.info(f"Stopped {protocol} stream for detector {detectorName}")

            # Optionally stop camera acquisition
            if stopCamera:
                self._stopCamera(detectorName)
            return {
                "status": "success",
                "detector": detectorName,
                "protocol": protocol
            }
        except Exception as e:
            self._logger.error(f"Error stopping live view: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    def _stopCamera(self, detectorName: str) -> None:
        """Stop a camera whose live view was closed. What is running (a scan, a recording, a
        calibration) takes its pictures from the same camera: then only once it is through."""
        reasons = busy_reasons(self._master, self._logger, ignore=_NEEDS_NO_CAMERA)
        if not reasons:
            self._master.detectorsManager[detectorName].stopAcquisition()
        elif detectorName not in self._stopLater:
            self._logger.info(f"Live view closed, camera {detectorName} runs on: {', '.join(reasons)}")
            self._stopLater.add(detectorName)
            threading.Thread(target=self._stopCameraLater, args=(detectorName,), daemon=True).start()

    def _stopCameraLater(self, detectorName: str) -> None:
        try:
            while busy_reasons(self._master, ignore=_NEEDS_NO_CAMERA):
                time.sleep(STOP_CHECK_S)
            with self._lifecycleLock:
                if not self.isStreaming(detectorName):      # opened again meanwhile
                    self._master.detectorsManager[detectorName].stopAcquisition()
        finally:
            self._stopLater.discard(detectorName)

    def isStreaming(self, detectorName: str) -> bool:
        """Whether a live view of this camera is open."""
        return detectorName in self._activeStreams

    def detectorIsRunning(self, detectorName: str=None) -> bool:
        """Check if a detector is currently running acquisition."""
        if detectorName is None:
            detectorName = self._master.detectorsManager.getAllDeviceNames()[0]
        detector = self._master.detectorsManager[detectorName]
        return detector._running

    @APIExport(requestType="POST")
    def setStreamParameters(self, protocol: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Configure streaming parameters for a protocol (global settings).
        
        Args:
            protocol: Streaming protocol (binary, jpeg, mjpeg, webrtc)
            params: Dictionary of parameters to set
        
        Returns:
            Dictionary with status and updated params
            
        example params:
            For binary:
                {'compression_algorithm': 'lz4', 'compression_level': 0, 'subsampling_factor': 4, 'throttle_ms': 50}
            For jpeg:
                {'jpeg_quality': 80, 'subsampling_factor': 4, 'throttle_ms': 50, 'auto_contrast': True}
            For mjpeg:
                {'jpeg_quality': 80, 'subsampling_factor': 4, 'throttle_ms': 50}
            For webrtc:
                {'ice_servers': [{'urls': ['stun:stun.l.google.com:19302']}], 'media_constraints': {'video': True, 'audio': True}}
        """
        try:
            if protocol not in self._streamParams:
                self._streamParams[protocol] = StreamParams(protocol=protocol)

            # Update global parameters
            stream_params = self._streamParams[protocol]
            for key, value in params.items():
                if hasattr(stream_params, key):
                    setattr(stream_params, key, value)

            # Push the same updates into every running worker of this
            # protocol — no restart needed. The worker reads
            # ``self._params.<field>`` on every iteration (``throttle_ms``,
            # ``subsampling_factor``, ``crop_size``, ``max_width``,
            # ``jpeg_quality``), so a plain attribute mutation under the
            # GIL is enough.
            #
            # Why this matters: the old behaviour was stopLiveView +
            # startLiveView per change. The frontend's submit handler
            # also stops/starts on a *format change* (jpeg → mjpeg), so
            # any submit produced 2–3 nested restarts and a thrashing
            # log. The same teardown also dropped any in-flight WebRTC
            # peer connection (the "had to apply twice" symptom). With
            # in-place mutation, a format change does exactly one
            # explicit stop+start from the frontend (required — the
            # worker class is different), while same-protocol param
            # changes just propagate live.
            updated_detectors = []
            for detector_name, (active_protocol, worker) in list(self._activeStreams.items()):
                if active_protocol != protocol:
                    continue
                # Mirror onto the per-detector saved params too so the
                # next startLiveView starts where we left off.
                saved = self._detectorParams.get(detector_name)
                for key, value in params.items():
                    if hasattr(worker._params, key):
                        setattr(worker._params, key, value)
                    if saved is not None and hasattr(saved, key):
                        setattr(saved, key, value)
                updated_detectors.append(detector_name)
            if updated_detectors:
                self._keepStreamParams()

            response = {
                "status": "success",
                "protocol": protocol,
                "params": stream_params.to_dict()
            }

            if updated_detectors:
                response["updated_detectors"] = updated_detectors
                response["message"] = (
                    f"Parameters updated live on {len(updated_detectors)} "
                    f"stream(s); no restart required."
                )
            else:
                response["message"] = "Parameters updated (no active streams)"

            return response

        except Exception as e:
            self._logger.error(f"Error setting stream params: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    # --- Live-view presets (named bundles of objective, exposure, gain, stream settings) ---
    # The frontend owns the preset format; the server only keeps one list per instrument, so a
    # preset made on one browser shows up on every other one.

    def _presetsPath(self):
        from imswitch.imcommon.model import dirtools
        return os.path.join(dirtools.UserFileDirs.Config, "liveview_presets.json")

    @APIExport(runOnUIThread=False)
    def getLiveViewPresets(self) -> Dict[str, Any]:
        """The saved live-view presets: {"presets": [...]}, or {"presets": None} if none were
        ever saved on this instrument (the frontend then uploads its browser copy once)."""
        try:
            with open(self._presetsPath(), encoding="utf-8") as f:
                return {"presets": json.load(f)}
        except FileNotFoundError:
            return {"presets": None}

    @APIExport(runOnUIThread=False, requestType="POST")
    def setLiveViewPresets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Replace the saved live-view presets with body["presets"] (a list)."""
        presets = body.get("presets")
        if not isinstance(presets, list):
            return {"status": "error", "message": "body needs a 'presets' list"}
        path = self._presetsPath()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(presets, f, indent=1)
        os.replace(tmp, path)  # a crash mid-write keeps the old list
        return {"status": "saved", "count": len(presets)}

    @APIExport(runOnUIThread=False)
    def getCameraHealth(self) -> Dict[str, Dict[str, Any]]:
        """Per camera: {"placeholder", "stalled", "secondsSinceNewFrame", "message"}.

        placeholder: the real camera did not open at startup and a simulated camera stands
        in (its images are fake; recordings, snaps to disk and frame-taking jobs refuse to
        start). stalled: the live stream got no new frame for longer than
        max(3 s, 3 x exposure + 1 s), or stopped itself after failed grabs, e.g. the camera
        was unplugged. Both are fixed by plugging the camera in and restarting ImSwitch
        (restartImSwitch). Reads cached state only, never the camera.
        """
        health = {}
        manager = self._master.detectorsManager
        for name in manager.getAllDeviceNames():
            detector = manager[name]
            placeholder = bool(getattr(detector, 'isPlaceholder', False))
            entry = self._activeStreams.get(name)
            worker = entry[1] if entry else None
            age = None if worker is None else round(time.monotonic() - worker.lastNewFrameAt, 1)
            limit = max(3.0, 3 * getDetectorExposureMs(detector) / 1000.0 + 1.0)
            # Triggered cameras and running jobs/scans leave gaps between frames by design
            waiting = not _freeRunning(detector) or bool(busy_reasons(self._master))
            stalled = worker is not None and (worker.stoppedOnFailure
                                              or (age > limit and not waiting))
            if placeholder:
                message = (f"Camera {name} did not open; a simulated camera shows test images. "
                           "Plug it in and restart ImSwitch.")
            elif stalled:
                message = (f"No new frames from camera {name} for {age:.0f} s. Is it unplugged? "
                           "Plug it in and restart ImSwitch.")
            else:
                message = ""
            health[name] = {"placeholder": placeholder, "stalled": stalled,
                            "secondsSinceNewFrame": age, "message": message}
        return health

    @APIExport()
    def getStreamParameters(self, protocol: Optional[str] = None, detectorName: Optional[str] = None) -> Dict[str, Any]:
        """
        Get current streaming parameters.
        
        Args:
            protocol: Optional protocol to get params for (None = all protocols)
            detectorName: Optional detector to get current protocol for (None = first active)
        
        Returns:
            Dictionary with streaming parameters
            
        Example return:
        {
            "status": "success",
            "current_active_protocols": {"detector1": "binary", "detector2": "jpeg"},
            "requested_protocol": "binary",
            "protocols": {
                "binary": {"detector_name": null, "protocol": "binary", ...},
                "jpeg": {"detector_name": null, "protocol": "jpeg", ...}
            }
        }
        """
        try:
            # Build active protocols mapping
            active_protocols = {
                det_name: prot for det_name, (prot, worker) in self._activeStreams.items()
            }

            if protocol:
                # Return specific protocol parameters
                if protocol in self._streamParams:
                    # Check which detectors are using this protocol
                    active_detectors = [det for det, prot in active_protocols.items() if prot == protocol]

                    return {
                        "status": "success",
                        "protocol": protocol,
                        "params": self._streamParams[protocol].to_dict(),
                        "active_detectors": active_detectors,
                        "is_active": len(active_detectors) > 0
                    }
                else:
                    return {
                        "status": "error",
                        "message": f"Unknown protocol: {protocol}"
                    }
            else:
                # Return all protocols with current status
                current_protocol = None
                if detectorName and detectorName in active_protocols:
                    current_protocol = active_protocols[detectorName]
                elif active_protocols:
                    # Use first active protocol if no detector specified
                    current_protocol = next(iter(active_protocols.values()))

                return {
                    "status": "success",
                    "current_active_protocols": active_protocols,
                    "current_protocol": current_protocol,
                    "total_active_streams": len(active_protocols),
                    "protocols": {
                        p: {
                            **params.to_dict(),
                            "subsampling_factor": self._stepInUse(p, detectorName),
                            "active_detectors": [det for det, prot in active_protocols.items() if prot == p],
                            "is_active": any(prot == p for prot in active_protocols.values())
                        }
                        for p, params in self._streamParams.items()
                    },
                    "per_detector": {
                        det: dp.to_dict() for det, dp in self._detectorParams.items()
                    }
                }
        except Exception as e:
            self._logger.error(f"Error getting stream params: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    def _stepInUse(self, protocol: str, detectorName: Optional[str] = None) -> int:
        """Camera pixels per streamed pixel, which clients multiply a click on the image with:
        of the running stream, else what this protocol would use for the camera."""
        params = self._streamParams[protocol]
        for name, (active, worker) in self._activeStreams.items():
            if active == protocol and detectorName in (None, name):
                if getattr(worker, "_step", None):
                    return worker._step
                detectorName, params = name, worker._params
                break
        longest = SHOWN_PX
        if params.subsampling_factor < 1:
            try:
                detectors = self._master.detectorsManager
                longest = max(detectors[detectorName or detectors.getCurrentDetectorName()].shape[:2])
            except Exception as e:
                self._logger.debug(f"Frame size of {detectorName} unknown: {e}")
        return subsampling_step(params.subsampling_factor, longest)

    @APIExport(requestType="POST")
    def setDetectorStreamParameters(self, detectorName: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Set stream parameters for a specific detector, kept over a restart of ImSwitch.

        Levels (JPEG, MJPEG, WebRTC) in camera counts: {"auto_contrast": true} follows the image,
        {"auto_contrast": false, "window_low": 100, "window_high": 400} holds them.
        Detail window in camera pixels: {"crop_size": 512, "crop_x": 0.5, "crop_y": 0.5},
        crop_x/crop_y = its centre as a fraction of the frame, crop_size 0 = the whole field
        (not kept over a restart). {"subsampling_factor": 0} is automatic. Moves nothing and
        leaves the camera and recordings as they are.
        These override the global protocol defaults when the detector is next started.
        If the detector is currently streaming, the stream is restarted with the new params.
        """
        try:
            saved = self._detectorParams.get(detectorName)
            if saved is None:
                saved = StreamParams()
            for key, value in params.items():
                if hasattr(saved, key):
                    setattr(saved, key, value)
            if detectorName in self._activeStreams:     # the worker's class decides
                saved.protocol = self._activeStreams[detectorName][0]
            self._detectorParams[detectorName] = saved
            self._keepStreamParams()

            # If currently active, mutate the running worker's params
            # in place instead of stopping and restarting. Same rationale
            # as setStreamParameters: the worker re-reads its params on
            # every loop iteration, so a plain attribute set under the
            # GIL is enough. Restarting here was causing the second
            # cycle of stop/start in the cascade the frontend triggers
            # on a submit (setStreamParameters → maybe-restart → optional
            # stop+start on format-change → setDetectorStreamParameters
            # → second restart).
            if detectorName in self._activeStreams:
                _protocol, worker = self._activeStreams[detectorName]
                for key, value in params.items():
                    if hasattr(worker._params, key):
                        setattr(worker._params, key, value)
                return {
                    "status": "success",
                    "detector": detectorName,
                    "params": saved.to_dict(),
                    "restarted": False,
                    "updated_live": True,
                }

            return {
                "status": "success",
                "detector": detectorName,
                "params": saved.to_dict(),
                "restarted": False
            }
        except Exception as e:
            self._logger.error(f"Error setting detector stream params: {e}")
            return {"status": "error", "message": str(e)}

    @APIExport()
    def getActiveStreams(self) -> Dict[str, Any]:
        """
        Get list of currently active streams.
        
        Returns:
            Dictionary with active stream information
        """
        return {
            "status": "success",
            "active_streams": [
                {
                    "detector": detector_name,
                    "protocol": protocol
                }
                for detector_name, (protocol, worker) in self._activeStreams.items()
            ]
        }

    @APIExport()
    def getStreamDiagnostics(self, detectorName: Optional[str] = None) -> Dict[str, Any]:
        """Latency metrics for the live-stream pipeline, split by stage.

        Poll this while the live view runs (and lags) to localise frame build-up:

        * ``camera.sdk_lag_ms_now/avg`` growing  -> backlog in the camera SDK /
          driver queue, i.e. upstream of Python.
        * ``camera.latest_frame_age_ms`` small but the browser lags -> buildup is
          downstream: check ``worker.emit_ms_avg`` / ``worker.fps_emit`` (encode +
          socket); if those are healthy too, the backlog is in the frontend.
        * ``camera.frame_gaps`` growing = SDK drops frames when its queue is full
          (keeps latency bounded); zero gaps with growing lag = unbounded FIFO.
        """
        names = ([detectorName] if detectorName
                 else (list(self._activeStreams.keys())
                       or list(self._master.detectorsManager.getAllDeviceNames())))
        out: Dict[str, Any] = {}
        for name in names:
            entry: Dict[str, Any] = {}
            try:
                detector = self._master.detectorsManager[name]
                if hasattr(detector, "getStreamDiagnostics"):
                    entry["camera"] = detector.getStreamDiagnostics()
                elif hasattr(getattr(detector, "_camera", None), "getStreamDiagnostics"):
                    entry["camera"] = detector._camera.getStreamDiagnostics()
            except Exception as e:
                entry["camera_error"] = str(e)
            if name in self._activeStreams:
                protocol, worker = self._activeStreams[name]
                entry["protocol"] = protocol
                worker_stats = getattr(worker, "stats", None)
                if isinstance(worker_stats, dict):
                    entry["worker"] = {k: v for k, v in worker_stats.items()
                                       if not k.startswith("_")}
            out[name] = entry
        return out

    @APIExport()
    def getCurrentStreamProtocol(self, detectorName: Optional[str] = None) -> Dict[str, Any]:
        """
        Get the current streaming protocol for a specific detector.

        Args:
            detectorName: Name of detector (None = first available or first active)

        Returns:
            Dictionary with current protocol information
        """
        try:
            # If no detector specified, use first active stream or first available detector
            if detectorName is None:
                if self._activeStreams:
                    detectorName = list(self._activeStreams.keys())[0]
                else:
                    detectorName = self._master.detectorsManager.getAllDeviceNames()[0]

            # Check if detector has active stream
            if detectorName in self._activeStreams:
                protocol, worker = self._activeStreams[detectorName]
                if protocol is None:
                    protocol = "binary" # Default protocol if none set
                return {
                    "status": "success",
                    "detector": detectorName,
                    "protocol": protocol,
                    "is_streaming": True,
                    "params": self._streamParams[protocol].to_dict() if protocol in self._streamParams else {}
                }
            else:
                return {
                    "status": "success",
                    "detector": detectorName,
                    "protocol": None,
                    "is_streaming": False,
                    "message": f"No active stream for detector {detectorName}"
                }
        except Exception as e:
            self._logger.error(f"Error getting current stream protocol: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    @APIExport()
    def getStreamStatus(self) -> Dict[str, Any]:
        """
        Get comprehensive streaming status for all detectors.
        
        Returns:
            Dictionary with complete streaming status
        """
        try:
            all_detectors = self._master.detectorsManager.getAllDeviceNames()
            detector_status = {}

            for detector_name in all_detectors:
                if detector_name in self._activeStreams:
                    protocol, worker = self._activeStreams[detector_name]
                    detector_status[detector_name] = {
                        "is_streaming": True,
                        "protocol": protocol,
                        "params": self._streamParams[protocol].to_dict() if protocol in self._streamParams else {}
                    }
                else:
                    detector_status[detector_name] = {
                        "is_streaming": False,
                        "protocol": None,
                        "params": {}
                    }

            return {
                "status": "success",
                "total_detectors": len(all_detectors),
                "active_streams": len(self._activeStreams),
                "detectors": detector_status,
                "available_protocols": list(self._streamParams.keys())
            }
        except Exception as e:
            self._logger.error(f"Error getting stream status: {e}")
            return {
                "status": "error",
                "message": str(e)
            }

    def _createWorker(self, detector, protocol: str, params: StreamParams) -> Optional[StreamWorker]:
        """Create appropriate worker for the given protocol."""
        update_period = params.throttle_ms

        if protocol == "binary":
            return BinaryStreamWorker(detector, update_period, params)
        elif protocol == "jpeg":
            return JPEGStreamWorker(detector, update_period, params)
        elif protocol == "mjpeg":
            return MJPEGStreamWorker(detector, update_period, params)
        elif protocol == "webrtc":
            return WebRTCStreamWorker(detector, update_period, params)
        else:
            self._logger.error(f"Unknown protocol: {protocol}")
            return None

    def getMJPEGWorker(self, detectorName: str) -> Optional[MJPEGStreamWorker]:
        """Get MJPEG worker for HTTP streaming (used by video_feeder endpoint)."""
        if detectorName in self._activeStreams:
            protocol, worker = self._activeStreams[detectorName]
            if protocol == "mjpeg" and isinstance(worker, MJPEGStreamWorker):
                return worker
        return None

    @APIExport(runOnUIThread=False)
    def mjpeg_stream(self, startStream: bool = True, detectorName: Optional[str] = None):
        """
        HTTP endpoint for MJPEG streaming.
        Replaces RecordingController.video_feeder with LiveViewController implementation.
        
        Args:
            startStream: Whether to start streaming
            detectorName: Name of detector (None = first available)
        
        Returns:
            StreamingResponse with MJPEG data or status message
        """
        try:
            from fastapi.responses import StreamingResponse
        except ImportError:
            return {"status": "error", "message": "FastAPI not available"}

        if not startStream:
            # Stop the stream - only care about detector
            self.stopLiveView(detectorName=detectorName, stopCamera=False)
            return {"status": "success", "message": "stream stopped"}

        # Start streaming
        if detectorName is None:
            detectorName = self._master.detectorsManager.getAllDeviceNames()[0]

        # Check if stream already exists for this detector
        if detectorName not in self._activeStreams:
            # Start the MJPEG stream
            result = self.startLiveView(detectorName, "mjpeg")
            if result['status'] != 'success':
                return result

        # Get the worker
        worker = self.getMJPEGWorker(detectorName)
        if worker is None:
            return {"status": "error", "message": "Failed to get MJPEG worker"}

        # Create generator for streaming response
        def frame_generator():
            """Generator that yields MJPEG frames."""
            try:
                while detectorName in self._activeStreams:
                    frame = worker.get_frame(timeout=1.0)
                    if frame:
                        yield frame
            except GeneratorExit:
                self._logger.info("MJPEG stream connection closed by client")
            except Exception as e:
                self._logger.error(f"Error in MJPEG frame generator: {e}")

        # Return streaming response with proper headers
        headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace;boundary=frame",
            headers=headers
        )

    def getWebRTCWorker(self, detectorName: str) -> Optional[WebRTCStreamWorker]:
        """Get WebRTC worker for signaling (used by WebRTC endpoints)."""
        if detectorName in self._activeStreams:
            protocol, worker = self._activeStreams[detectorName]
            if protocol == "webrtc" and isinstance(worker, WebRTCStreamWorker):
                return worker
        return None

    @APIExport(runOnUIThread=False, requestType="POST")
    def webrtc_offer(self, request: WebRTCOfferRequest):
        """
        Handle WebRTC offer from client and return answer.
        
        Args:
            request: WebRTCOfferRequest containing SDP offer and detector name
        
        Returns:
            Dictionary with answer SDP
        """
        import time
        start_time = time.time()
        timing = {}

        try:
            from aiortc import RTCPeerConnection, RTCSessionDescription
            import asyncio
        except ImportError:
            return {"status": "error", "message": "aiortc not available"}

        timing['imports'] = time.time() - start_time
        self._logger.info("⚡ WebRTC offer processing started")

        # Extract parameters from request
        sdp = request.sdp
        sdp_type = request.sdp_type
        detectorName = request.detectorName
        params = request.params or {}

        timing['params_extracted'] = time.time() - start_time
        self._logger.info(f"Received WebRTC offer: type={sdp_type}, sdp length={len(sdp)}, params={params}")

        # Get detector name
        if detectorName is None:
            detectorName = self._master.detectorsManager.getAllDeviceNames()[0]

        # Update stream parameters if provided
        if params:
            try:
                current_params = self._streamParams.get('webrtc', StreamParams(protocol='webrtc'))
                # Update with new parameters
                for key, value in params.items():
                    if hasattr(current_params, key):
                        setattr(current_params, key, value)
                        self._logger.info(f"Updated WebRTC param {key}={value}")
                self._streamParams['webrtc'] = current_params
                timing['params_updated'] = time.time() - start_time
            except Exception as e:
                self._logger.warning(f"Failed to update stream parameters: {e}")

        # Start WebRTC stream if not already active
        if detectorName not in self._activeStreams:
            self._logger.info(f"🚀 Starting WebRTC stream for {detectorName}")
            result = self.startLiveView(detectorName, "webrtc", params)
            if result['status'] != 'success':
                return result
            timing['stream_started'] = time.time() - start_time
        else:
            timing['stream_started'] = time.time() - start_time
            self._logger.info(f"🔄 WebRTC stream already active for {detectorName}")

        # Get the worker
        worker = self.getWebRTCWorker(detectorName)
        if worker is None:
            return {"status": "error", "message": "Failed to get WebRTC worker"}

        timing['worker_ready'] = time.time() - start_time

        # Get or create persistent event loop
        loop = self._get_or_create_webrtc_loop()
        timing['loop_ready'] = time.time() - start_time

        # Handle offer and create answer in async context
        async def process_offer():
            offer_start = time.time()
            offer_timing = {}

            # Close existing peer connection for this detector if any
            if detectorName in self._webrtc_peers:
                old_pc = self._webrtc_peers[detectorName]
                try:
                    await old_pc.close()
                    self._logger.info(f"Closed old peer connection for {detectorName}")
                except Exception as e:
                    self._logger.warning(f"Error closing old peer: {e}")

            offer_timing['cleanup'] = time.time() - offer_start

            # Create new peer connection with ICE servers
            from aiortc import RTCConfiguration

            # For local connections, we don't need STUN servers (works without internet)
            # Explicitly disable ICE servers to prevent STUN timeouts
            stream_params = self._streamParams.get('webrtc', StreamParams(protocol='webrtc'))

            # Force empty ICE servers list for local connections to prevent STUN timeouts
            self._logger.info("✅ Disabling ICE servers for local connection (prevents STUN timeouts)")
            config = RTCConfiguration(iceServers=[])  # Only iceServers parameter supported
            pc = RTCPeerConnection(configuration=config)

            # Store PC for this detector
            self._webrtc_peers[detectorName] = pc

            offer_timing['pc_created'] = time.time() - offer_start

            @pc.on("connectionstatechange")
            async def on_connectionstatechange():
                self._logger.info(f"WebRTC connection state for {detectorName}: {pc.connectionState}")
                if pc.connectionState == "failed":
                    self._logger.error(f"WebRTC connection failed for {detectorName}")
                elif pc.connectionState == "closed":
                    self._logger.info(f"WebRTC connection closed for {detectorName}")
                    if detectorName in self._webrtc_peers and self._webrtc_peers[detectorName] == pc:
                        del self._webrtc_peers[detectorName]

            @pc.on("iceconnectionstatechange")
            async def on_iceconnectionstatechange():
                self._logger.info(f"ICE connection state for {detectorName}: {pc.iceConnectionState}")

            # Add video track
            video_track = worker.get_video_track()
            offer_timing['got_track'] = time.time() - offer_start
            self._logger.info(f"Got video track from worker: {video_track}, type: {type(video_track)}")
            if video_track:
                # Verify the track has the recv method
                if hasattr(video_track, 'recv'):
                    self._logger.info(f"Video track has recv method: {video_track.recv}")
                else:
                    self._logger.error("Video track missing recv method!")

                pc.addTrack(video_track)
                offer_timing['track_added'] = time.time() - offer_start
                self._logger.info(f"Added video track to peer connection for {detectorName}")
                self._logger.info(f"Peer connection tracks: {pc.getTransceivers()}")
            else:
                self._logger.error("Failed to get video track from worker")
                raise Exception("No video track available")

            # Process offer
            try:
                self._logger.info("🔄 Processing SDP offer...")
                offer_desc = RTCSessionDescription(sdp=sdp, type=sdp_type)
                await pc.setRemoteDescription(offer_desc)
                offer_timing['remote_desc_set'] = time.time() - offer_start
                self._logger.info(f"Set remote description for {detectorName}")

                # Create and set answer
                self._logger.info("🔄 Creating SDP answer...")
                answer = await pc.createAnswer()
                offer_timing['answer_created'] = time.time() - offer_start

                # Pre-warm the video track by getting a frame
                self._logger.info("🔄 Pre-warming video track...")
                try:
                    if video_track and hasattr(video_track, 'recv'):
                        # Try to get a frame to ensure the track is ready
                        await asyncio.wait_for(video_track.recv(), timeout=0.5)
                        self._logger.info("✅ Video track pre-warmed successfully")
                except (asyncio.TimeoutError, Exception) as e:
                    self._logger.warning(f"⚠️ Video track pre-warm failed (continuing anyway): {e}")

                offer_timing['track_prewarmed'] = time.time() - offer_start

                # Set local description with timeout to prevent hanging
                self._logger.info("🔄 Setting local description...")
                local_desc_success = True
                try:
                    await asyncio.wait_for(pc.setLocalDescription(answer), timeout=2.0)
                    offer_timing['local_desc_set'] = time.time() - offer_start
                    self._logger.info("✅ Local description set successfully")
                except asyncio.TimeoutError:
                    self._logger.error("❌ Timeout setting local description - using answer SDP directly")
                    local_desc_success = False
                    offer_timing['local_desc_set'] = time.time() - offer_start
                except Exception as local_desc_error:
                    self._logger.error(f"❌ Error setting local description: {local_desc_error}")
                    local_desc_success = False
                    offer_timing['local_desc_set'] = time.time() - offer_start

                # Check if we have a valid local description, otherwise use the answer directly
                if pc.localDescription and pc.localDescription.type:
                    self._logger.info(f"WebRTC answer created for {detectorName}: type={pc.localDescription.type}")
                    answer_sdp = pc.localDescription.sdp
                    answer_type = pc.localDescription.type
                else:
                    self._logger.warning("⚠️ Local description not available, using answer SDP directly")
                    answer_sdp = answer.sdp
                    answer_type = answer.type

                # Log detailed timing breakdown
                total_offer_time = time.time() - offer_start
                self._logger.info("🕐 Backend SDP processing timing:")
                self._logger.info(f"   Cleanup: {offer_timing.get('cleanup', 0)*1000:.1f}ms")
                self._logger.info(f"   PC created: {offer_timing.get('pc_created', 0)*1000:.1f}ms")
                self._logger.info(f"   Got track: {(offer_timing.get('got_track', 0) - offer_timing.get('pc_created', 0))*1000:.1f}ms")
                self._logger.info(f"   Track added: {(offer_timing.get('track_added', 0) - offer_timing.get('got_track', 0))*1000:.1f}ms")
                self._logger.info(f"   Remote desc: {(offer_timing.get('remote_desc_set', 0) - offer_timing.get('track_added', 0))*1000:.1f}ms")
                self._logger.info(f"   Answer created: {(offer_timing.get('answer_created', 0) - offer_timing.get('remote_desc_set', 0))*1000:.1f}ms")
                self._logger.info(f"   Track prewarmed: {(offer_timing.get('track_prewarmed', 0) - offer_timing.get('answer_created', 0))*1000:.1f}ms")
                self._logger.info(f"   Local desc: {(offer_timing.get('local_desc_set', 0) - offer_timing.get('track_prewarmed', 0))*1000:.1f}ms")
                self._logger.info(f"   Total SDP processing: {total_offer_time*1000:.1f}ms")

                return {
                    "status": "success",
                    "sdp": answer_sdp,
                    "type": answer_type
                }
            except Exception as offer_error:
                self._logger.error(f"❌ Error processing SDP offer for {detectorName}: {offer_error}")
                # Try to close the peer connection on error
                try:
                    await pc.close()
                    if detectorName in self._webrtc_peers:
                        del self._webrtc_peers[detectorName]
                except Exception as close_error:
                    self._logger.warning(f"Error closing peer connection: {close_error}")

                # Return a fallback error response
                return {
                    "status": "error",
                    "message": f"SDP processing failed: {str(offer_error)}"
                }

        # Run async function on persistent event loop
        try:
            self._logger.info("🔄 Running async SDP processing...")
            timing['async_start'] = time.time() - start_time

            future = asyncio.run_coroutine_threadsafe(process_offer(), loop)
            result = future.result(timeout=15.0)  # Increased timeout for better reliability

            timing['async_complete'] = time.time() - start_time
            total_time = time.time() - start_time

            # Log complete backend timing breakdown
            self._logger.info("🕐 Complete backend timing breakdown:")
            self._logger.info(f"   Total backend time: {total_time*1000:.1f}ms")
            self._logger.info(f"   Imports: {timing.get('imports', 0)*1000:.1f}ms")
            self._logger.info(f"   Params extracted: {timing.get('params_extracted', 0)*1000:.1f}ms")
            self._logger.info(f"   Params updated: {timing.get('params_updated', timing.get('params_extracted', 0))*1000:.1f}ms")
            self._logger.info(f"   Stream started: {(timing.get('stream_started', 0) - timing.get('params_updated', timing.get('params_extracted', 0)))*1000:.1f}ms")
            self._logger.info(f"   Worker ready: {(timing.get('worker_ready', 0) - timing.get('stream_started', 0))*1000:.1f}ms")
            self._logger.info(f"   Loop ready: {(timing.get('loop_ready', 0) - timing.get('worker_ready', 0))*1000:.1f}ms")
            self._logger.info(f"   Async setup: {(timing.get('async_start', 0) - timing.get('loop_ready', 0))*1000:.1f}ms")
            self._logger.info(f"   Async processing: {(timing.get('async_complete', 0) - timing.get('async_start', 0))*1000:.1f}ms")

            self._logger.info(f"✅ WebRTC offer processed successfully in {total_time*1000:.1f}ms")
            return result

        except asyncio.TimeoutError:
            total_time = time.time() - start_time
            self._logger.error(f"❌ Timeout processing WebRTC offer for {detectorName} after {total_time*1000:.1f}ms")
            return {"status": "error", "message": "Timeout processing WebRTC offer"}
        except Exception as e:
            import traceback
            total_time = time.time() - start_time
            full_error = traceback.format_exc()
            self._logger.error(f"❌ Error processing WebRTC offer after {total_time*1000:.1f}ms: {e}\n{full_error}")
            return {"status": "error", "message": str(e)}

    @APIExport(runOnUIThread=False)
    def webrtc_ice_candidate(self, detectorName: Optional[str] = None, candidate: dict = None):
        """
        Handle ICE candidate from client.
        
        Args:
            detectorName: Name of detector
            candidate: ICE candidate information
        
        Returns:
            Status dictionary
        """
        # This is a simplified version - full implementation would need to store
        # and manage ICE candidates per peer connection
        return {"status": "success", "message": "ICE candidate received"}


# Copyright (C) 2020-2024 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
