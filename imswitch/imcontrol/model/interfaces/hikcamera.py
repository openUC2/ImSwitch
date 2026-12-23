import numpy as np
import time
from imswitch.imcommon.model import initLogger
from skimage.filters import gaussian, median
from typing import List, Optional
from ctypes import *
import collections
import threading

from sys import platform
try:
    if platform == "linux" or platform == "linux2":
        # linux
        from imswitch.imcontrol.model.interfaces.hikrobotMac.MvCameraControl_class import *
    elif platform == "darwin":
        # OS X
        from imswitch.imcontrol.model.interfaces.hikrobotMac.MvCameraControl_class import *
        pass
    elif platform == "win32":
        from imswitch.imcontrol.model.interfaces.hikrobotWin.MvCameraControl_class import *
except Exception as e:
    print(e)

# Grab-strategy constant — the Linux/Mac binding's headers don't export it.
# 1 = LatestImagesOnly: the SDK keeps only the newest frame and clears the rest,
# so a slow consumer (e.g. a busy autofocus/calibration loop holding the GIL)
# cannot accumulate a FIFO backlog of stale frames in the SDK queue.
MV_GrabStrategy_LatestImagesOnly = 1
MV_GrabStrategy_OneByOne = 0

# Pixel format constants — 8-bit
PixelType_Gvsp_Mono8 = 17301505
PixelType_Gvsp_Mono8_Signed = 17301506
PixelType_Gvsp_RGB8_Packed = 35127316
PixelType_Gvsp_BayerRG8 = 17301512
PixelType_Gvsp_BayerBG8 = 17301513
PixelType_Gvsp_BayerGB8 = 17301514
PixelType_Gvsp_BayerGR8 = 17301515

# Pixel format constants — 10/12/16-bit (from SDK headers)
PixelType_Gvsp_Mono10 = 17825795
PixelType_Gvsp_Mono12 = 17825797
PixelType_Gvsp_Mono16 = 17825799
PixelType_Gvsp_Mono10_Packed = 17563652
PixelType_Gvsp_Mono12_Packed = 17563654
PixelType_Gvsp_BayerRG10 = 17825805
PixelType_Gvsp_BayerRG12 = 17825809

# Set of pixel types that deliver >8-bit mono data (2 bytes per pixel, unpacked)
_MONO_HIGHBIT_FORMATS = {
    PixelType_Gvsp_Mono10,
    PixelType_Gvsp_Mono12,
    PixelType_Gvsp_Mono16,
}

# Bit-packed mono formats that need SDK conversion before use.
# Mono10_Packed = 4 pixels in 5 bytes, Mono12_Packed = 2 pixels in 3 bytes
# — these CANNOT be interpreted as plain uint16 arrays.
_MONO_PACKED_FORMATS = {
    PixelType_Gvsp_Mono10_Packed,
    PixelType_Gvsp_Mono12_Packed,
}

# Set of pixel types that deliver >8-bit Bayer data
_BAYER_HIGHBIT_FORMATS = {
    PixelType_Gvsp_BayerRG10,
    PixelType_Gvsp_BayerRG12,
}

# Some possible YUV pixel formats:
PixelType_Gvsp_YUV444_Packed = 35127328
PixelType_Gvsp_YUV422_YUYV_Packed = 34603058
PixelType_Gvsp_YUV422_Packed = 34603039
PixelType_Gvsp_YUV411_Packed = 34340894


# ----------------------------------------------------------------------------
#  Callback signature
# ----------------------------------------------------------------------------
CALLBACK_SIG = CFUNCTYPE(
    None,
    POINTER(c_ubyte),               # pUserBuf
    POINTER(MV_FRAME_OUT_INFO_EX),  # pFrameInfo
    c_void_p                        # pUser (void*)
)
# ----------------------------------------------------------------------------
def _cameraCandidates(number, checksums, claimed, logger):
    """Indices of the enumerated cameras to try, in order, for ``cameraListIndex``.

    ``number`` <= 9 is a list index (out of range -> 0). Anything larger is a
    serial checksum (sum of the serial number's bytes, logged at startup as
    "Unique Serial Number of HIK Camera"). If no camera has that checksum --
    the camera was swapped or the setup file is stale -- every camera that no
    other detector of this process holds is a candidate.
    """
    if number <= 9:
        if number >= len(checksums):
            logger.warning(
                f"Requested camera index {number} out of range (only {len(checksums)} "
                f"cameras available). Falling back to camera index 0.")
            return [0]
        return [number]
    matches = [i for i, c in enumerate(checksums) if c == number]
    if matches:
        return matches
    logger.warning(
        f"No camera with serial checksum {number}; falling back to the first free one. "
        f"Set cameraListIndex to its checksum in the setup file to pin it.")
    return [i for i, c in enumerate(checksums) if c not in claimed]


# The Bayer conversion that fits a raw frame after it was mirrored in X or Y (even width and height).
_BAYER_MIRRORED_X = {"RG": "GR", "GR": "RG", "BG": "GB", "GB": "BG"}
_BAYER_MIRRORED_Y = {"RG": "GB", "GB": "RG", "BG": "GR", "GR": "BG"}


class WhiteError(ValueError):
    """Why the picture cannot give the white (shown to the user)."""


def white_of(frame, share=0.05, saturated=250):
    """Mean (R, G, B) of the brightest ``share`` of the picture: the clear glass or the bare
    light in view. Raises WhiteError when that is clipped (the white is unknown) or dark."""
    px = np.asarray(frame)[::4, ::4, :3].reshape(-1, 3).astype(np.float32)
    level = px.mean(axis=1)
    bright = px[level >= np.percentile(level, 100 * (1 - share))]
    if (bright.max(axis=1) >= saturated).mean() > 0.5:
        raise WhiteError("the brightest part of the picture is clipped: shorten the exposure "
                         "(or dim the light) first")
    rgb = bright[bright.max(axis=1) < saturated].mean(axis=0)
    if rgb.min() < 10:
        raise WhiteError("the picture is too dark: nothing bright in view")
    return tuple(float(v) for v in rgb)


def flip_frame(frame, flip):
    """``frame`` mirrored by ``flip`` = (Y, X). cv2 instead of np.flip: copying a view that
    numpy turned on both axes takes 60 ms for 6 MP in colour on a Raspberry Pi 5."""
    import cv2
    y, x = bool(flip[0]), bool(flip[1])
    if not (x or y):
        return frame
    return cv2.flip(frame, -1 if x and y else (0 if y else 1))


def debayer(raw, code, flip=(False, False)):
    """RGB from the mosaic ``raw`` (cv2 ``code`` COLOR_Bayer??2RGB), mirrored by ``flip`` = (Y, X):
    the mosaic is turned first, a third of the bytes of the colour picture."""
    import cv2
    if raw.shape[0] % 2 or raw.shape[1] % 2:
        return flip_frame(cv2.cvtColor(raw, code), flip)
    names = {getattr(cv2, f"COLOR_Bayer{n}2RGB"): n for n in _BAYER_MIRRORED_X}
    name = names[code]
    if flip[0]:
        name = _BAYER_MIRRORED_Y[name]
    if flip[1]:
        name = _BAYER_MIRRORED_X[name]
    return cv2.cvtColor(flip_frame(raw, flip), getattr(cv2, f"COLOR_Bayer{name}2RGB"))


class CameraHIK:
    """Minimal wrapper that grabs frames via SDK callback (no polling)."""

    # Serial checksums of the cameras this process has open, so a detector
    # whose configured checksum matches nothing does not take a sibling's camera.
    _claimedChecksums = set()

    # tap(frame, frame_number, timestamp): gets every frame (see setFrameTap)
    frame_tap = None

    def __init__(self,cameraNo=None, exposure_time = None, gain = 0, frame_rate=30, blacklevel=100, isRGB=False, binning=1, flipImage=(False, False)):
        super().__init__()
        self.__logger = initLogger(self, tryInheritParent=False)

        self.model = "CameraHIK"
        self.shape = (0, 0)
        self.is_connected = False
        self.is_streaming = False
        self.downsamplepreview = 1

        self.blacklevel = blacklevel
        self.exposure_time = exposure_time
        self.gain = gain
        self.frame_rate = frame_rate
        self.cameraNo = cameraNo
        self.flipImage = flipImage  # (flipY, flipX)

        self.NBuffer = 3
        self.frame_buffer = collections.deque(maxlen=self.NBuffer)
        self.frameid_buffer = collections.deque(maxlen=self.NBuffer)
        # nTriggerIndex of every buffered frame, in lock-step with the two
        # deques above (same maxlen, appended/cleared together under
        # _bufferLock) so frame k always pairs with trigger k.
        self.triggerindex_buffer = collections.deque(maxlen=self.NBuffer)
        # Host arrival time (time.time() at the SDK callback) of every buffered
        # frame, same lock-step. In trigger mode the camera produces a frame
        # only for a trigger it accepted, so the spacing of arrivals, in
        # trigger periods, says how many pulses lie between two frames — the
        # fallback for pairing frames with pulses when nTriggerIndex is not
        # reported (this model leaves it at 0).
        self.arrival_buffer = collections.deque(maxlen=self.NBuffer)
        self._bufferLock = threading.Lock()
        # Live-stream latency instrumentation (see getStreamDiagnostics()).
        self._streamStats = self._newStreamStats()
        self._autoRate = None          # frame rate cap set by _keepUp, None: none
        self._hostRate = None          # frames/s the host took when it fell behind (_keepUp)
        self._nodeNumRet = None       # hex return of MV_CC_SetImageNodeNum
        self._grabStrategyRet = None  # hex return of MV_CC_SetGrabStrategy
        self.camera = None
        self.DEBUG = False
        self.binning = binning

        self.SensorHeight = 0
        self.SensorWidth = 0
        self.frame = np.zeros((self.SensorHeight, self.SensorWidth))

        self.lastFrameFromBuffer = None
        self.lastFrameId = -1
        self.frameNumber = -1
        self.g_bExit = False
        # Linux SDK holds the handle lock during callbacks, so MV_CC_ConvertPixelType
        # returns MV_E_HANDLE (0x80000000) when called from within the callback thread.
        # After the first failure we skip the SDK path and go straight to OpenCV.
        self._sdk_convert_works = (platform == "darwin")

        self._open_camera(self.cameraNo)
        # exposure_time is in ms like set_exposure_time(); None keeps the
        # camera's current value (what HikCamManager relies on).
        if exposure_time is not None:
            self.set_exposure_time(exposure_time)

        # use the parameter passed to __init__, or fall back to auto-detect
        if isRGB is not None:
            self.isRGB = bool(isRGB)
        else:
            # fall back to auto-detect from camera parameters
            detected_rgb = self.mParameters.get("isRGB", False)
            self.isRGB = bool(detected_rgb) if detected_rgb is not None else self._detect_rgb()

        self.__logger.info(f"Camera RGB mode: {self.isRGB}")
        self._activePixelFormat = PixelType_Gvsp_Mono8  # safe default

        if self.isRGB:
            formats_to_try = [
                (PixelType_Gvsp_BayerRG8,       "BayerRG8"),
                (PixelType_Gvsp_BayerBG8,       "BayerBG8"),
                (PixelType_Gvsp_BayerGB8,       "BayerGB8"),
                (PixelType_Gvsp_BayerGR8,       "BayerGR8"),
                (PixelType_Gvsp_RGB8_Packed,    "RGB8_Packed"),
            ]
            for pixel_format, name in formats_to_try:
                ret = self.camera.MV_CC_SetEnumValue("PixelFormat", pixel_format)
                self.__logger.info(
                    f"Trying RGB pixel format {name} (0x{pixel_format:x}): "
                    f"{'OK' if ret == 0 else f'FAILED ret=0x{ret:x}'}"
                )
                if ret == 0:
                    self._activePixelFormat = pixel_format
                    self.__logger.info(f"Active pixel format set to {name}")
                    break
            else:
                # Nothing worked — force Mono8 so we at least get frames,
                # then demosaic manually in the callback
                self.__logger.warning(
                    "Could not set any RGB format. Forcing Mono8 and will "
                    "demosaic in software. Check camera supports colour output."
                )
                self.camera.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_Mono8)
                self._activePixelFormat = PixelType_Gvsp_Mono8
        else:
            # mono camera — try highest bit depth, fall back to Mono8
            for pixel_format, name in [
                (PixelType_Gvsp_Mono12, "Mono12"),
                (PixelType_Gvsp_Mono10, "Mono10"),
                (PixelType_Gvsp_Mono8,  "Mono8"),
            ]:
                ret = self.camera.MV_CC_SetEnumValue("PixelFormat", pixel_format)
                self.__logger.info(
                    f"Trying mono pixel format {name} (0x{pixel_format:x}): "
                    f"{'OK' if ret == 0 else f'FAILED ret=0x{ret:x}'}"
                )
                if ret == 0:
                    self._activePixelFormat = pixel_format
                    break

        # verify what actually got set
        stCheck = MVCC_ENUMVALUE()
        ret = self.camera.MV_CC_GetEnumValue("PixelFormat", stCheck)
        if ret == 0:
            self.__logger.info(
                f"Verified active pixel format: 0x{stCheck.nCurValue:x} "
                f"(requested isRGB={self.isRGB})"
            )

        stActualFormat = MVCC_ENUMVALUE()
        ret = self.camera.MV_CC_GetEnumValue("PixelFormat", stActualFormat)
        if ret == 0:
            self.__logger.info(
                f"Active pixel format after negotiation: "
                f"0x{stActualFormat.nCurValue:x} "
                f"(isRGB={self.isRGB})"
            )

        # Mark camera as connected after successful initialization
        self.is_connected = True

        # register callback -----------------------------------------------
        self._sdk_cb = self._wrap_cb(self._on_frame)   # keep ref
        ret = self.camera.MV_CC_RegisterImageCallBackEx(self._sdk_cb, None)
        if ret != 0:
            self.is_connected = False
            raise RuntimeError(f"Register cb failed 0x{ret:x}")

        # Track callback registration state
        self._callback_registered = True


    # ---------------------------------------------------------------------
    # Camera discovery / opening
    # ---------------------------------------------------------------------
    def _open_camera(self, number: int):
        # gather all devices (GigE then USB)
        infos = []  # List[MV_CC_DEVICE_INFO]
        for layer in (MV_GIGE_DEVICE, MV_USB_DEVICE):
            lst = MV_CC_DEVICE_INFO_LIST()
            # print available cameras
            self.__logger.debug(f"Searching for cameras on layer {layer}...")
            memset(byref(lst), 0, sizeof(lst))
            if MvCamera.MV_CC_EnumDevices(layer, lst) == 0:
                for i in range(lst.nDeviceNum):
                    device_info = cast(lst.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
                    infos.append(device_info)
                    self.__logger.debug(f"Found camera {i}: Layer {layer}")

        self.__logger.info(f"Total cameras found: {len(infos)}")
        if not infos:
            raise RuntimeError("No suitable Hik cameras found.")

        # A reconnect re-opens our own camera, which must not count as taken.
        CameraHIK._claimedChecksums.discard(getattr(self, '_serial_checksum', None))
        checksums = [int(np.sum(info.SpecialInfo.stUsb3VInfo.chSerialNumber)) for info in infos]
        self.__logger.info(f"Serial checksums of the cameras found: {checksums}")

        # Try the chosen camera; if it cannot be opened, the next candidate.
        # The old checksum-mismatch path test-opened every camera and then
        # indexed infos[None] when none of those probes succeeded, which sent
        # a perfectly connected camera to the mock.
        candidates = _cameraCandidates(number, checksums, CameraHIK._claimedChecksums,
                                       self.__logger)
        for number in candidates:
            camera = MvCamera()
            ret = camera.MV_CC_CreateHandle(infos[number])
            if ret == 0:
                ret = camera.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
            if ret == 0:
                break
            camera.MV_CC_DestroyHandle()
            self.__logger.warning(
                f"Opening camera {number} (serial checksum {checksums[number]}) failed 0x{ret:x}")
        else:
            raise RuntimeError(
                f"Could not open a Hik camera for cameraListIndex {self.cameraNo} "
                f"(serial checksums found: {checksums})")

        self.camera = camera
        self._serial_checksum = checksums[number]
        CameraHIK._claimedChecksums.add(self._serial_checksum)
        self.__logger.info(f"Opened camera {number} out of {len(infos)} available cameras")

        # optimise packet size for GigE
        if infos[number].nTLayerType == MV_GIGE_DEVICE:
            psize = self.camera.MV_CC_GetOptimalPacketSize()
            if psize > 0:
                self.camera.MV_CC_SetIntValue("GevSCPSPacketSize", psize)
                self.__logger.debug(f"Set packet size to {psize} for GigE camera")
        # Put this number in the setup file as cameraListIndex to pin this camera
        self.__logger.info(f"Unique Serial Number of HIK Camera: {self._serial_checksum}")
        # get available parameters
        self.mParameters = self.get_camera_parameters()
        self.__logger.info(f"Camera parameters: model={self.mParameters.get('model_name', 'Unknown')}, isRGB={self.mParameters.get('isRGB', False)}")

        # set parameters
        self.setBinning(binning=self.binning)
        self.trigger_source = self.mParameters.get("trigger_source", "Continuous")
        # TODO: This is necessary to ensure that we don't create delays when operating multiple cameras
        stBool = c_bool(False)
        ret = self.camera.MV_CC_GetBoolValue("AcquisitionFrameRateEnable", stBool)
        if ret != 0:
            self.__logger.debug("Get AcquisitionFrameRateEnable fail! ret[0x%x]" % ret)
        # TODO: Limit our framerate (force) to 30 fps for now
        if self.frame_rate > 0:
            stBool.value = True
            ret = self.camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", stBool)
            if ret != 0:
                self.__logger.debug("Set AcquisitionFrameRateEnable fail! ret[0x%x]" % ret)
            ret = self.camera.MV_CC_SetFloatValue("AcquisitionFrameRate", self.frame_rate)
            # Only claim success when the write succeeded: this line used to be
            # unconditional with the failure logged at DEBUG, so the log read
            # "Set frame rate to 30 fps" for a rate the camera never took.
            if ret != 0:
                self.__logger.warning(
                    f"Set AcquisitionFrameRate to {self.frame_rate} fps FAILED ret[0x{ret:x}] "
                    f"— the camera keeps its previous rate")
            else:
                self.__logger.info(f"Set frame rate to {self.frame_rate} fps")
        else:
            stBool.value = False
            ret = self.camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", stBool)
            if ret != 0:
                self.__logger.debug("Set AcquisitionFrameRateEnable fail! ret[0x%x]" % ret)
        ret = self.camera.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        if ret != 0:
            # Used to sys.exit() here, which took the whole server down.
            self.__logger.warning(f"Set trigger mode to continuous failed ret[0x{ret:x}]")

        # setup sensor size
        mWidth = MVCC_INTVALUE()
        mHeight = MVCC_INTVALUE()
        self.camera.MV_CC_GetIntValue("WidthMax", mWidth)
        self.camera.MV_CC_GetIntValue("HeightMax", mHeight)
        self.SensorWidth = mWidth.nCurValue
        self.SensorHeight = mHeight.nCurValue

        print(f"Current number of pixels: Width = {self.SensorWidth}, Height = {self.SensorHeight}")

    def reconnectCamera(self):
        # Safely close any existing handle
        # todo: Need to store the current camerano and other settings and open it in case it's the hash/referenc enumber
        if self.camera is not None:
            try:
                # Deregister callback if registered
                if hasattr(self, '_callback_registered') and self._callback_registered:
                    self.camera.MV_CC_RegisterImageCallBackEx(None, None)
                    self._callback_registered = False

                self.camera.MV_CC_CloseDevice()
                self.camera.MV_CC_DestroyHandle()
            except Exception as e:
                self.__logger.error(f"Error while closing camera handle: {e}")
            self.camera = None

        # Re-initialize camera with original cameraNo
        try:
            self._open_camera(number=self.cameraNo)
            self.__logger.debug("Camera reconnected successfully.")
        except Exception as e:
            self.__logger.error(f"Failed to reconnect camera: {e}")

    # ---------------------------------------------------------------------
    # RGB detection (very rough – checks model string for "UC")
    # ---------------------------------------------------------------------
    def _detect_rgb(self) -> bool:
        name = MVCC_STRINGVALUE(); self.camera.MV_CC_GetStringValue("DeviceModelName", name)
        return "UC" in name.chCurValue.decode()

    def getTriggerTypes(self) -> List[str]:
        """Return a list of available trigger types."""
        if not self.is_connected:
            return ["Camera not connected"]
        return [
            "Continuous (Free Run)",
            "Software Trigger",
            "External Trigger (LINE0)"
        ]

    def getTriggerSource(self) -> str:
        """Return the current trigger source as a string."""
        if not self.is_connected:
            return "Camera not connected"
        if self.trigger_source == MV_TRIGGER_SOURCE_SOFTWARE:
            return "Software Trigger"
        elif self.trigger_source == MV_TRIGGER_SOURCE_LINE0:
            return "External Trigger (LINE0)"
        else:
            return "Continuous (Free Run)"
    # ---------------------------------------------------------------------
    # C callback factory ---------------------------------------------------
    # ---------------------------------------------------------------------
    def _on_frame(self, frame: np.ndarray, fid: int, ts: int, trigger_index: int = -1,
                  arrival: Optional[float] = None):
        # CRITICAL: `frame` is a zero-copy NumPy view over the SDK's capture
        # buffer (see `_wrap_cb`), which the SDK overwrites in place for every
        # subsequent frame. Storing the view directly makes every entry in the
        # ring buffer alias the same continuously-overwritten memory, so
        # getLast() / the debug stack return whatever the SDK wrote most
        # recently — not the frame acquired at this fid. This is what made grabs
        # appear "out of sync" with the stage unless the settle time was large.
        # Store an owned, contiguous array; a colour conversion or a flip already made one.
        if not (frame.flags.owndata and frame.flags.c_contiguous):
            frame = np.array(frame, copy=True)
        with self._bufferLock:
            self.frame_buffer.append(frame)
            self.frameid_buffer.append(fid)
            self.triggerindex_buffer.append(trigger_index)
            self.arrival_buffer.append(time.time() if arrival is None else float(arrival))
        self.frameNumber = fid
        self.timestamp   = ts
        tap = self.frame_tap
        if tap is not None:
            tap(frame, fid, ts)
        if self.DEBUG:
            print("frame received:", fid, "timestamp:", ts, "mean:", np.mean(frame), "from camera name: ", self.mParameters.get("model_name", "Unknown"))

    def _wrap_cb(self, user_cb):
        '''
        Wrap a user callback function to be used with the SDK.
        The main task is to convert the SDK buffer into a NumPy array and
        pass it to the user callback.'''
        @CALLBACK_SIG
        def _cb(pData, pInfo, _):
            t_entry = time.time()  # wall clock at callback entry (for lag stats)
            info = pInfo.contents
            w, h   = info.nWidth, info.nHeight
            nSize  = info.nFrameLen
            pix    = int(info.enPixelType)
            fid    = info.nFrameNum
            ts     = self._hw_timestamp(info)        # ← fixed
            # Trigger counter of the camera; only meaningful in trigger mode
            # (and on some models only with the embedded frame info enabled,
            # see setTriggerIndexEmbedding). -1 when the binding lacks it.
            trig   = int(getattr(info, "nTriggerIndex", -1))
            src_buf = (c_ubyte * nSize).from_address(addressof(pData.contents))

            if not getattr(self, '_pix_logged', False):
                self.__logger.info(f"First frame pixel type: {pix}  w={w} h={h}")
                self._pix_logged = True

            frame = None
            flipped = False     # the raw mosaic was turned before the colour conversion

            # build NumPy view over the SDK buffer (zero-copy)
            # For >8-bit unpacked mono formats, each pixel is 2 bytes (uint16)
            if pix in _MONO_HIGHBIT_FORMATS:
                buf = np.frombuffer(
                    src_buf,
                    dtype=np.uint16
                )
                frame = buf.reshape(h, w)
            elif pix in _MONO_PACKED_FORMATS:
                nDst = w * h * 2
                dst  = (c_ubyte * nDst)()

                conv = MV_CC_PIXEL_CONVERT_PARAM()
                memset(byref(conv), 0, sizeof(conv))
                conv.nWidth         = w
                conv.nHeight        = h
                conv.enSrcPixelType = pix
                conv.enDstPixelType = PixelType_Gvsp_Mono16
                conv.pSrcData       = src_buf
                conv.nSrcDataLen    = nSize
                conv.pDstBuffer     = dst
                conv.nDstBufferSize = nDst

                ret = self.camera.MV_CC_ConvertPixelType(conv)
                if ret != 0:
                    self.__logger.error(
                        f"Packed mono convert failed 0x{ret:x} "
                        f"pix=0x{pix:x} w={w} h={h} nSize={nSize}"
                    )
                    # Last-resort: treat raw bytes as uint8, reshape, caller gets garbage
                    # but at least the callback doesn't silently drop every frame
                    buf = np.frombuffer(src_buf, dtype=np.uint8)
                    frame = buf[:w*h].reshape(h, w).astype(np.uint16)
                else:
                    buf = np.frombuffer(dst, dtype=np.uint16, count=w * h)
                    frame = buf.reshape(h, w)

            elif pix in (PixelType_Gvsp_BayerRG8,
                        PixelType_Gvsp_BayerBG8,
                        PixelType_Gvsp_BayerGB8,
                        PixelType_Gvsp_BayerGR8):
                import cv2
                bayer_map = {
                    PixelType_Gvsp_BayerRG8: cv2.COLOR_BayerRG2RGB,
                    PixelType_Gvsp_BayerBG8: cv2.COLOR_BayerBG2RGB,
                    PixelType_Gvsp_BayerGB8: cv2.COLOR_BayerGB2RGB,
                    PixelType_Gvsp_BayerGR8: cv2.COLOR_BayerGR2RGB,
                }
                sdk_ok = False
                if self._sdk_convert_works:
                    nRGB = w * h * 3
                    dst  = (c_ubyte * nRGB)()
                    conv = MV_CC_PIXEL_CONVERT_PARAM()
                    memset(byref(conv), 0, sizeof(conv))
                    conv.nWidth         = w
                    conv.nHeight        = h
                    conv.enSrcPixelType = pix
                    conv.enDstPixelType = PixelType_Gvsp_RGB8_Packed
                    conv.pSrcData       = pData
                    conv.nSrcDataLen    = nSize
                    conv.pDstBuffer     = dst
                    conv.nDstBufferSize = nRGB
                    ret = self.camera.MV_CC_ConvertPixelType(conv)
                    if ret == 0:
                        sdk_ok = True
                        buf   = np.frombuffer(dst, dtype=np.uint8, count=nRGB)
                        frame = buf.reshape(h, w, 3)
                    else:
                        self.__logger.warning(
                            f"MV_CC_ConvertPixelType returned 0x{ret:x} — "
                            "disabling SDK Bayer conversion, using OpenCV for all future frames"
                        )
                        self._sdk_convert_works = False
                if not sdk_ok:
                    raw = np.frombuffer(
                        (c_ubyte * nSize).from_address(addressof(pData.contents)),
                        dtype=np.uint8
                    ).reshape(h, w)
                    frame = debayer(raw, bayer_map[pix], self.flipImage)
                    flipped = True

            else:
                buf = np.frombuffer(
                    (c_ubyte * nSize).from_address(addressof(pData.contents)),
                    dtype=np.uint8
                )

            # reshape according to pixel type
            if pix in _MONO_HIGHBIT_FORMATS or pix in _MONO_PACKED_FORMATS:  # mono 10/12/16-bit
                frame = buf.reshape(h, w)
            elif pix == PixelType_Gvsp_Mono8:              # mono 8-bit
                frame = buf.reshape(h, w)
            elif pix in (PixelType_Gvsp_RGB8_Packed,
                        PixelType_Gvsp_BayerRG8,
                        PixelType_Gvsp_BayerBG8,
                        PixelType_Gvsp_BayerGB8,
                        PixelType_Gvsp_BayerGR8):
                if pix == PixelType_Gvsp_RGB8_Packed:
                    frame = buf.reshape(h, w, 3)
                # else: Bayer frame was already converted to RGB in the block above
                # (via SDK or OpenCV fallback) — reuse that result directly
            elif pix in (PixelType_Gvsp_YUV422_YUYV_Packed,
                        PixelType_Gvsp_YUV422_Packed,
                        PixelType_Gvsp_YUV444_Packed,
                        PixelType_Gvsp_YUV411_Packed):
                # convert YUV to RGB
                nRGB = w * h * 3
                dst  = (c_ubyte * nRGB)()
                conv = MV_CC_PIXEL_CONVERT_PARAM()
                memset(byref(conv), 0, sizeof(conv))
                conv.nWidth         = w
                conv.nHeight        = h
                conv.enSrcPixelType = pix
                conv.enDstPixelType = PixelType_Gvsp_RGB8_Packed
                conv.pSrcData       = src_buf
                conv.nSrcDataLen    = nSize
                conv.pDstBuffer     = dst
                conv.nDstBufferSize = nRGB
                ret = self.camera.MV_CC_ConvertPixelType(conv)
                if ret != 0:
                    self.__logger.error(f"YUV pixel convert failed 0x{ret:x}")
                    return
                buf = np.frombuffer(dst, dtype=np.uint8, count=nRGB)
                frame = buf.reshape(h, w, 3)
                self.__logger.debug(f"Converted YUV format 0x{pix:x} to RGB")
            else:
                self.__logger.error(f"Unsupported pixel type 0x{pix:x}")
                return

            if not flipped:
                frame = flip_frame(frame, self.flipImage)

            # on mac we want to print the current pixel
            if platform == "darwin" and self.frame_tap is None:
                self.__logger.debug(f"Frame {fid} received with pixel format 0x{pix:x}, shape {frame.shape}")

            # pass to user callback
            user_cb(frame, fid, ts, trigger_index=trig, arrival=t_entry)

            # Latency instrumentation: cheap dict updates only (runs on the SDK
            # delivery thread). nHostTimeStamp is the host-driver receive time
            # (ms); (t_entry - nHostTimeStamp) therefore measures how long the
            # frame sat in the SDK/driver queue BEFORE Python saw it.
            self._updateStreamStats(
                t_entry,
                getattr(info, "nHostTimeStamp", 0),
                fid,
                getattr(info, "nLostPacket", 0),
                dev_ts=ts,
            )

        return _cb

    def get_camera_parameters(self):
        param_dict = {}

        # PixelFormat and check if color
        stPixelFormat = MVCC_ENUMVALUE()
        ret = self.camera.MV_CC_GetEnumValue("PixelFormat", stPixelFormat)
        if ret == 0:
            param_dict["pixel_format"] = stPixelFormat.nCurValue

        # camera Name
        stName = MVCC_STRINGVALUE()
        param_dict["isRGB"] = False
        ret = self.camera.MV_CC_GetStringValue("DeviceModelName", stName)
        if ret == 0:
            param_dict["model_name"] = stName.chCurValue.decode("utf-8")
            if param_dict["model_name"].find("UC")>0:
                param_dict["isRGB"] = True
        # White balance is left as the camera has it; scans lock it (see
        # ExperimentController), the white-balance API changes it.


        # Image Width
        stWidth = MVCC_INTVALUE()
        ret = self.camera.MV_CC_GetIntValue("Width", stWidth)
        if ret == 0:
            param_dict["width"] = stWidth.nCurValue

        # Image Height
        stHeight = MVCC_INTVALUE()
        ret = self.camera.MV_CC_GetIntValue("Height", stHeight)
        if ret == 0:
            param_dict["height"] = stHeight.nCurValue

        # get exposure time
        mExposureValues = self.get_exposuretime()
        if mExposureValues[0] is not None:
            param_dict["exposure_current"] = mExposureValues[0]
            param_dict["exposure_min"] = mExposureValues[1]
            param_dict["exposure_max"] = mExposureValues[2]

        # get gain
        mGainValues = self.get_gain()
        if mGainValues[0] is not None:
            param_dict["gain_current"] = mGainValues[0]
            param_dict["gain_min"] = mGainValues[1]
            param_dict["gain_max"] = mGainValues[2]

        # TODO: add blacklevel
        return param_dict

    def get_gain(self):
        # Current / Min / Max Gain
        stGain = MVCC_FLOATVALUE()
        ret = self.camera.MV_CC_GetFloatValue("Gain", stGain)
        if ret == 0:
            return (stGain.fCurValue, stGain.fMin, stGain.fMax)
        else:
            self.__logger.error(f"Get gain failed 0x{ret:x}")
            return (None, None, None)


    def get_exposuretime(self):
        # Current / Min / Max Exposure
        stExposure = MVCC_FLOATVALUE()
        ret = self.camera.MV_CC_GetFloatValue("ExposureTime", stExposure)
        if ret == 0:
            return (stExposure.fCurValue, stExposure.fMin, stExposure.fMax)
        else:
            self.__logger.error(f"Get exposure time failed 0x{ret:x}")
            return (None, None, None)


    def start_live(self):
        if self.is_streaming:
            return
        self.flushBuffer()
        # The camera numbers its pictures from the start again: a second run of one picture
        # would otherwise wait for a number other than the one it already has.
        self.frameNumber = -1

        if self.camera is None:
            self.reconnectCamera()

        # Set pixel format every time before grabbing, don't touch white balance
        if self.isRGB:
            for fmt, name in [
                (PixelType_Gvsp_BayerRG8, "BayerRG8"),
                (PixelType_Gvsp_BayerGB8, "BayerGB8"),
                (PixelType_Gvsp_BayerBG8, "BayerBG8"),
                (PixelType_Gvsp_BayerGR8, "BayerGR8"),
            ]:
                ret = self.camera.MV_CC_SetEnumValue("PixelFormat", fmt)
                if ret == 0:
                    self._activePixelFormat = fmt
                    self.__logger.info(f"Fell back to {name} for demosaic in callback")
                        # break

        # Re-register callback if needed
        if hasattr(self, '_callback_registered') and not self._callback_registered:
            ret = self.camera.MV_CC_RegisterImageCallBackEx(self._sdk_cb, None)
            if ret != 0:
                raise RuntimeError(f"Re-register callback failed 0x{ret:x}")
            self._callback_registered = True

        # Cap the SDK's internal node queue so the free-running (continuous) live
        # view can't build up a large FIFO backlog of stale frames. Return codes
        # are recorded (0x0 = MV_OK) and exposed via getStreamDiagnostics() so we
        # can verify the caps are actually in effect on this SDK build.
        # MV_CC_SetGrabStrategy(LatestImagesOnly) is rejected with MV_E_CALLORDER
        # (0x80000003) while grabbing; here — BEFORE StartGrabbing — is the one
        # legal moment it might be accepted, so try once and record the verdict.
        # Deterministic in-sync grabs for autofocus/calibration use software
        # trigger regardless (see snapSoftwareTrigger).
        # With a frame tap it is the other way round: every frame counts, so the
        # SDK queues all of them, deep enough to ride out a stall of the host.
        try:
            tapped = self.frame_tap is not None
            nodes = self._burstNodes() if tapped else 2
            strategy = MV_GrabStrategy_OneByOne if tapped else MV_GrabStrategy_LatestImagesOnly
            if hasattr(self.camera, "MV_CC_SetImageNodeNum"):
                ret = self.camera.MV_CC_SetImageNodeNum(nodes)
                if ret != 0 and nodes > 30:   # some SDK versions take 30 at most
                    nodes = 30
                    ret = self.camera.MV_CC_SetImageNodeNum(nodes)
                self._nodeNumRet = f"0x{ret:x}"
                self.__logger.info(f"MV_CC_SetImageNodeNum({nodes}) -> 0x{ret:x}")
            if hasattr(self.camera, "MV_CC_SetGrabStrategy"):
                ret = self.camera.MV_CC_SetGrabStrategy(strategy)
                self._grabStrategyRet = f"0x{ret:x}"
                self.__logger.info(f"MV_CC_SetGrabStrategy({strategy}) -> 0x{ret:x}"
                                   + ("" if ret == 0 else " (rejected; FIFO capped by node num only)"))
        except Exception as e:
            self.__logger.debug(f"Set node num / grab strategy failed: {e}")

        # Fresh latency stats for this streaming session.
        self._streamStats = self._newStreamStats()
        # A host that fell behind before will again: start below it (see _keepUp).
        if self._hostRate and "cont" in str(getattr(self, "trigger_source", "Continuous")).lower():
            self._autoRate = 0.85 * self._hostRate
            self._applyAutoRate(self._autoRate)
        # What the camera itself expects to deliver (exposure/bandwidth-limited).
        # If the callback fps ends up BELOW this, the surplus is piling up in the
        # camera's on-board memory (see cam_lag_ms_* in the stream stats).
        self._refreshResultingFrameRate()

        try:
            ret = self.camera.MV_CC_StartGrabbing()
            if ret != 0:
                self.reconnectCamera()
                ret = self.camera.MV_CC_StartGrabbing()
                if ret != 0:
                    raise RuntimeError(f"StartGrabbing failed after reconnect 0x{ret:x}")
        except Exception:
            raise RuntimeError(f"StartGrabbing failed 0x{ret:x}")

        self.is_streaming = True

    def stop_live(self):
        if not self.is_streaming:
            return

        diag = self.getDiagnostics()
        self.__logger.info(f"Camera diagnostics before stopping live: {diag}")

        # Stop grabbing first
        self.camera.MV_CC_StopGrabbing()

        # Deregister callback to ensure clean state for next start
        if hasattr(self, '_callback_registered') and self._callback_registered:
            ret = self.camera.MV_CC_RegisterImageCallBackEx(None, None)
            if ret == 0:
                self._callback_registered = False
                self.__logger.debug("Callback deregistered successfully")
            else:
                self.__logger.warning(f"Failed to deregister callback: 0x{ret:x}")

        self.is_streaming = False

    def suspend_live(self):
        self.stop_live()

    def prepare_live(self):
        pass

    def close(self):
        if self.is_streaming:
            self.stop_live()

        # Ensure callback is deregistered before closing
        if hasattr(self, '_callback_registered') and self._callback_registered:
            self.camera.MV_CC_RegisterImageCallBackEx(None, None)
            self._callback_registered = False

        self.camera.MV_CC_CloseDevice()
        self.camera.MV_CC_DestroyHandle()
        CameraHIK._claimedChecksums.discard(getattr(self, '_serial_checksum', None))

    def set_exposure_time(self, exposure_time):
        self.exposure_time = exposure_time
        self.camera.MV_CC_SetFloatValue("ExposureTime", self.exposure_time * 1000)

    def set_exposure_mode(self, exposure_mode="manual"):
        exposure_mode = exposure_mode.lower()
        if exposure_mode == "manual":
            self.camera.MV_CC_SetEnumValue("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF)
        elif exposure_mode == "auto":
            self.camera.MV_CC_SetEnumValue("ExposureAuto", MV_EXPOSURE_AUTO_MODE_CONTINUOUS)
        elif exposure_mode == "once":
            self.camera.MV_CC_SetEnumValue("ExposureAuto", MV_EXPOSURE_AUTO_MODE_ONCE)
        else:
            self.__logger.warning("Exposure mode not recognized")

    def set_camera_mode(self, isAutomatic):
        self.set_exposure_mode(isAutomatic)

    def set_gain(self, gain):
        self.gain = gain
        self.camera.MV_CC_SetFloatValue("Gain", self.gain)

    def set_frame_rate(self, frame_rate):
        """Cap the acquisition rate; ``frame_rate <= 0`` means "no cap".

        Returns the rate the camera actually ended up with (``-1`` when the
        limiter is off), which is NOT necessarily what was asked for.

        Three things used to go wrong here and each one hid the next:

        * ``frame_rate`` arrives as a *string* from the REST API (the query
          parameter is typed ``Any``), and ``c_float("25")`` raises TypeError
          before the SDK is ever called — so setting the rate from the UI
          silently did nothing at all.
        * "no cap" is expressed as ``-1`` in the setup file, but that was
          written straight into the node; the SDK rejects it with
          MV_E_GC_RANGE (0x80000102) and LEAVES THE PREVIOUS CAP IN FORCE.
          Disabling AcquisitionFrameRateEnable is how you actually free-run.
        * ``self.frame_rate`` was never updated, so ``getPropertyValue`` kept
          reporting the requested value while the camera ran at another rate.

        A cap set above what the link can carry is the root of the growing
        live-view latency: the sensor keeps producing, the host drains slower,
        and the surplus queues in the camera's on-board memory (watch
        ``cam_lag_ms_*`` in getStreamDiagnostics).
        """
        try:
            frame_rate = float(frame_rate)
        except (TypeError, ValueError):
            self.__logger.error(
                f"set_frame_rate: {frame_rate!r} is not a number; frame rate left unchanged")
            return self.frame_rate

        # <= 0 means free-run: turn the limiter OFF instead of writing a
        # negative value that the SDK will reject.
        if frame_rate <= 0:
            ret = self.camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", False)
            if ret != 0:
                self.__logger.error(f"Disable AcquisitionFrameRateEnable failed 0x{ret:x}")
                return self.frame_rate
            self.frame_rate = -1
            self.__logger.info("Frame rate limiter disabled (free-run)")
            self._refreshResultingFrameRate()
            return self.frame_rate

        ret = self.camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
        if ret != 0:
            self.__logger.error(f"Enable AcquisitionFrameRateEnable failed 0x{ret:x}")

        # Clamp into the node's writable range, so an out-of-range request
        # lands on the nearest legal rate instead of being dropped.
        stRate = MVCC_FLOATVALUE()
        if self.camera.MV_CC_GetFloatValue("AcquisitionFrameRate", stRate) == 0:
            lo, hi = float(stRate.fMin), float(stRate.fMax)
            if frame_rate < lo or frame_rate > hi:
                clamped = min(max(frame_rate, lo), hi)
                self.__logger.warning(
                    f"Frame rate {frame_rate:.3f} fps outside the camera range "
                    f"[{lo:.3f}, {hi:.3f}] — using {clamped:.3f} fps")
                frame_rate = clamped

        ret = self.camera.MV_CC_SetFloatValue("AcquisitionFrameRate", frame_rate)
        if ret != 0:
            self.__logger.error(f"set AcquisitionFrameRate fail! ret[0x{ret:x}]")
            return self.frame_rate

        # Read back: the camera may quantise the value.
        applied = frame_rate
        if self.camera.MV_CC_GetFloatValue("AcquisitionFrameRate", stRate) == 0:
            applied = float(stRate.fCurValue)
        self.frame_rate = applied
        self.__logger.info(f"Frame rate set to {applied:.3f} fps (requested {frame_rate:.3f})")
        self._refreshResultingFrameRate()
        return applied

    def _refreshResultingFrameRate(self):
        """Record what the camera says it will now deliver.

        ResultingFrameRate folds in exposure and link bandwidth. Compare it
        against ``fps_callback``: if the host drains slower than this, the
        difference is what piles up inside the camera.
        """
        try:
            stFps = MVCC_FLOATVALUE()
            for node in ("ResultingFrameRate", "AcquisitionResultingFrameRate"):
                if self.camera.MV_CC_GetFloatValue(node, stFps) == 0:
                    self._streamStats["resulting_fps"] = float(stFps.fCurValue)
                    self.__logger.info(f"Camera ResultingFrameRate is now {stFps.fCurValue:.3f} fps")
                    return
        except Exception as e:
            self.__logger.debug(f"ResultingFrameRate read failed: {e}")

    def set_blacklevel(self, blacklevel):
        """BlackLevel is an integer node on the MV-CS cameras (a float write fails silently)."""
        self.blacklevel = blacklevel
        ret = self.camera.MV_CC_SetIntValue("BlackLevel", int(round(float(blacklevel))))
        if ret != 0:
            ret = self.camera.MV_CC_SetFloatValue("BlackLevel", float(blacklevel))
        if ret != 0:
            self.__logger.warning(f"Set BlackLevel {blacklevel} failed 0x{ret:x}")

    def get_blacklevel(self):
        st = MVCC_INTVALUE()
        if self.camera.MV_CC_GetIntValue("BlackLevel", st) == 0:
            return st.nCurValue
        stf = MVCC_FLOATVALUE()
        if self.camera.MV_CC_GetFloatValue("BlackLevel", stf) == 0:
            return stf.fCurValue
        return None

    # ------------------------------------------------------------------ white balance
    # BalanceWhiteAuto: Off (0) = gains locked, Continuous (1), Once (2, then Off).
    # BalanceRatio is an integer per colour (BalanceRatioSelector Red/Green/Blue);
    # 1024 is unity gain on the MV-CS series, so the API speaks ratio / 1024.
    _AWB_MODES = {"manual": 0, "auto": 1, "once": 2}
    _BALANCE_UNITY = 1024.0

    def get_white_balance_mode(self):
        st = MVCC_ENUMVALUE()
        if self.camera.MV_CC_GetEnumValue("BalanceWhiteAuto", st) != 0:
            return None
        return {0: "manual", 1: "auto", 2: "once"}.get(st.nCurValue, "manual")

    def set_white_balance_mode(self, mode):
        mode = str(mode).lower()
        if mode not in self._AWB_MODES:
            raise ValueError(f"white balance mode must be one of {list(self._AWB_MODES)}")
        if mode == "once" and self.isRGB:
            if self.white_balance_once() is not None:      # WhiteError propagates: the reason
                return "manual"
            self.__logger.warning("White balance on the picture failed (no live frame?): "
                                  "the camera's own Once instead")
        ret = self.camera.MV_CC_SetEnumValue("BalanceWhiteAuto", self._AWB_MODES[mode])
        if ret != 0:
            self.__logger.warning(f"Set BalanceWhiteAuto={mode} failed 0x{ret:x}")
            return None
        if mode == "once":
            # The camera measures on the next frames. Per GenICam it then returns to
            # Off by itself; the MV-CS060-10UC-PRO stays in "Once" and keeps adapting,
            # so lock what it found: "once" means measure once, then keep the gains.
            deadline = time.time() + 1.5
            while time.time() < deadline and self.get_white_balance_mode() == "once":
                time.sleep(0.05)
            if self.get_white_balance_mode() != "manual":
                self.camera.MV_CC_SetEnumValue("BalanceWhiteAuto", self._AWB_MODES["manual"])
            return "manual"
        return mode

    def _fresh_frame(self, timeout, frames=4, settle=0.3):
        """A frame exposed after this call: ``frames`` new ones and ``settle`` s later (frames
        in the camera's and the SDK's buffers still carry the old gains; with 2 the white
        balance measured one of them and blue overshot from 1.39 to 3.28, FRAME 2026-12-22).
        In software-trigger mode it triggers them."""
        with self._bufferLock:
            last = self.frameid_buffer[-1] if self.frameid_buffer else None
        start = time.time()
        deadline, seen = start + timeout, 0
        triggered = self.trigger_source == MV_TRIGGER_SOURCE_SOFTWARE
        next_trigger = 0.0
        while time.time() < deadline:
            if triggered and time.time() >= next_trigger:
                self.send_trigger()
                next_trigger = time.time() + 0.2
            with self._bufferLock:
                fid = self.frameid_buffer[-1] if self.frameid_buffer else None
                frame = self.frame_buffer[-1] if self.frame_buffer else None
            if fid is not None and fid != last:
                last, seen = fid, seen + 1
                if seen >= frames and time.time() - start >= settle:
                    return frame
            time.sleep(0.01)
        return None

    def white_balance_once(self, timeout=3.0):
        """White balance on what is in view: put clear glass (no tissue, no pen) or the bare
        light under the objective. The camera's red and blue gains (BalanceRatio) are set so
        its brightest unsaturated pixels come out grey, white balance manual after; (red,
        blue) or None without live frames. The camera's own Once does not get there: on the
        MV-CS060-10UC with the FRAME's LED (2026-12-22) it stopped at red 1.55, blue 1.39
        where 1.49 and 2.29 made the light grey (blue 22 % short: the yellow tissue scans)."""
        if self.camera.MV_CC_SetEnumValue("BalanceWhiteAuto", self._AWB_MODES["manual"]) != 0:
            return None
        started = not self.is_streaming          # the live view may be off: frames for the measurement
        if started:
            self.start_live()
        try:
            return self._white_balance_rounds(timeout)
        finally:
            if started:
                self.stop_live()

    def _white_balance_rounds(self, timeout):
        red, blue = self.get_balance_ratio("red") or 1.0, self.get_balance_ratio("blue") or 1.0
        for _ in range(3):
            frame = self._fresh_frame(timeout)
            if frame is None or frame.ndim != 3:
                return None
            r, g, b = white_of(frame)        # WhiteError: the caller says why
            if max(abs(g / r - 1), abs(g / b - 1)) < 0.02:
                break
            red = float(np.clip(red * g / r, 0.25, 3.9))
            blue = float(np.clip(blue * g / b, 0.25, 3.9))
            self.set_balance_ratio("red", red)
            self.set_balance_ratio("blue", blue)
        self.__logger.info(f"White balance on the picture: red x{red:.3f}, blue x{blue:.3f}")
        return red, blue

    def _balance_selector(self, colour):
        return {"red": 0, "green": 1, "blue": 2}[colour]

    def get_balance_ratio(self, colour):
        """Gain of one colour channel relative to unity (1.0), or None."""
        ret = self.camera.MV_CC_SetEnumValue("BalanceRatioSelector", self._balance_selector(colour))
        if ret == 0:
            st = MVCC_INTVALUE()
            ret = self.camera.MV_CC_GetIntValue("BalanceRatio", st)
            if ret == 0:
                return st.nCurValue / self._BALANCE_UNITY
        if not getattr(self, "_warned_balance_ratio", False):
            self._warned_balance_ratio = True
            self.__logger.warning(f"Reading BalanceRatio ({colour}) failed 0x{ret:x}")
        return None

    def set_balance_ratio(self, colour, gain):
        """Set one colour's gain (1.0 = unity); only acts while white balance is manual."""
        if self.camera.MV_CC_SetEnumValue("BalanceRatioSelector", self._balance_selector(colour)) != 0:
            return None
        ret = self.camera.MV_CC_SetIntValue("BalanceRatio", int(round(float(gain) * self._BALANCE_UNITY)))
        if ret != 0:
            self.__logger.warning(f"Set BalanceRatio {colour}={gain} failed 0x{ret:x}")
            return None
        return self.get_balance_ratio(colour)

    def set_pixel_format(self, format):
        # Apply the requested pixel format (or fall back to current)
        if format is None:
            format = getattr(self, '_activePixelFormat', PixelType_Gvsp_Mono8)
        ret = self.camera.MV_CC_SetEnumValue("PixelFormat", format)
        if ret == 0:
            self._activePixelFormat = format
            self.__logger.info(f"Pixel format set to 0x{format:x}")
        else:
            self.__logger.warning(f"Failed to set pixel format 0x{format:x}, ret=0x{ret:x}")

    def setBinning(self, binning=1):
        """Square hardware binning. HikCamManager stops and restarts acquisition around it.

        Newer models follow GenICam SFNC (BinningHorizontal/Vertical, some behind
        BinningSelector, e.g. MV-CS200-10UC), older ones have BinningX/Y. Some answer
        MV_E_GC_GENERIC although the value was applied, so the result is read back.
        """
        try:
            binning = int(binning)
            if hasattr(self.camera, "MV_CC_SetEnumValueByString"):
                # absent on older models, which is fine
                self.camera.MV_CC_SetEnumValueByString("BinningSelector", "Sensor")
            actual = []
            for node, legacy in (("BinningHorizontal", "BinningX"),
                                 ("BinningVertical", "BinningY")):
                if self.camera.MV_CC_SetIntValue(node, binning) != 0:
                    self.camera.MV_CC_SetIntValue(legacy, binning)
                read = self._read_int_safe(node)
                actual.append(read if read is not None else self._read_int_safe(legacy))
            if None not in actual and actual != [binning, binning]:
                self.__logger.warning(f"Binning {binning}x{binning} requested, "
                                      f"camera reports {actual[0]}x{actual[1]}")

            # Changing binning shifts WidthMax/HeightMax to the binned resolution.
            # The camera keeps the old (now out-of-range) Width/Height values and
            # silently reverts binning unless they are explicitly updated.
            mWidth = MVCC_INTVALUE()
            mHeight = MVCC_INTVALUE()
            self.camera.MV_CC_GetIntValue("WidthMax", mWidth)
            self.camera.MV_CC_GetIntValue("HeightMax", mHeight)
            self.camera.MV_CC_SetIntValue("Width", mWidth.nCurValue)
            self.camera.MV_CC_SetIntValue("Height", mHeight.nCurValue)
            self.SensorWidth = mWidth.nCurValue
            self.SensorHeight = mHeight.nCurValue

            self.binning = actual[0] or binning   # the camera's word when it gives one
            self.__logger.debug(
                f"Binning set to {self.binning}x{self.binning}, "
                f"sensor size {self.SensorWidth}x{self.SensorHeight}"
            )
        except Exception as e:
            self.__logger.error(e)

    def _read_int_safe(self, feature: str) -> Optional[int]:
        """A GenICam integer feature, or None when the camera does not report it."""
        try:
            val = MVCC_INTVALUE()
            if self.camera.MV_CC_GetIntValue(feature, val) == 0 and val.nCurValue > 0:
                return int(val.nCurValue)
        except Exception:
            pass
        return None

    def getLast(self,
                returnFrameNumber: bool = False,
                timeout: float = 1.0,
                auto_trigger: bool = False): # TODO: This is weird; shall we use it or not?
        """
        Return the newest frame in the ring-buffer.
        If the buffer is empty *and* the camera is in **software-trigger**
        mode, a trigger is fired automatically (once) so the caller does not
        have to worry about it.

        Parameters
        ----------
        returnFrameNumber : bool
            If True return a tuple ``(frame, fid)``.
        timeout : float
            Seconds to wait for a frame before giving up.
        auto_trigger : bool
            Disable if you need manual control over the trigger pulse.
        """
        # one-shot trigger if necessary ---------------------------------------
        if auto_trigger and getattr(self, "trigger_source", "").lower() in (
            "internal trigger", "software", "software trigger"
        ):
            self.send_trigger()

        # wait for a frame ----------------------------------------------------
        t0 = time.time()
        while not self.frame_buffer:
            if time.time() - t0 > timeout:
                return (None, None) if returnFrameNumber else None
            if self.lastFrameFromBuffer is not None: # in case we are in trigger mode
                return (self.lastFrameFromBuffer, self.lastFrameId) if returnFrameNumber else self.lastFrameFromBuffer
            time.sleep(0.005)

        # Get the latest frame and remove it from the buffer to avoid repeated consumption
        latest_frame = self.frame_buffer[-1] # TODO: Does this cause any problems? if we do .pop() we remove the frames from the 
        latest_frame_id = self.frameid_buffer[-1] 

        # Store as last frame from buffer for fallback scenarios
        self.lastFrameFromBuffer = latest_frame
        self.lastFrameId = latest_frame_id

        if returnFrameNumber:
            return latest_frame, latest_frame_id
        return latest_frame

    def setFrameTap(self, tap):
        """Hand every frame to ``tap(frame, frame_number, timestamp)``; None ends it.

        Runs on the SDK's delivery thread with an array of its own: queue it and
        return. Call while not grabbing: the next start_live sizes the SDK queue.
        """
        self.frame_tap = tap

    def _burstNodes(self, budget_bytes: int = 256 * 2**20) -> int:
        """SDK image nodes for a lossless burst: about 256 MB of frames, 4 to 400."""
        payload = self._read_int_safe("PayloadSize") or self.SensorWidth * self.SensorHeight * 2
        return int(min(400, max(4, budget_bytes // max(1, payload))))

    def flushBuffer(self):
        # Clear BOTH the SDK's internal frame queue AND our Python ring buffer.
        # The SDK grabs OneByOne (FIFO): if our callback can't keep up — e.g. a
        # busy autofocus/calibration loop holds the GIL during heavy compute —
        # frames pile up in the SDK queue and getLast() then returns ever more
        # STALE frames (the build-up that only a stream stop/start used to reset).
        # MV_CC_ClearImageBuffer discards that backlog in place. We also drop the
        # last-frame fallback so the next grab waits for a genuinely new frame.
        try:
            # During a burst the SDK queue holds frames the tap still has to get.
            if self.camera is not None and self.frame_tap is None \
                    and hasattr(self.camera, "MV_CC_ClearImageBuffer"):
                self.camera.MV_CC_ClearImageBuffer()
        except Exception as e:
            self.__logger.debug(f"MV_CC_ClearImageBuffer failed: {e}")
        # Never call into the SDK while holding _bufferLock: the SDK holds its
        # own handle lock while it runs our callback, which takes _bufferLock.
        with self._bufferLock:
            self.frameid_buffer.clear()
            self.frame_buffer.clear()
            self.triggerindex_buffer.clear()
            self.arrival_buffer.clear()
        self.lastFrameFromBuffer = None
        self.lastFrameId = -1

    def getLastChunk(self):
        """Return *and clear* the entire ring‑buffer as a numpy stack."""
        frames = list(self.frame_buffer)
        ids    = list(self.frameid_buffer)
        self.flushBuffer()

        self.lastFrameFromBuffer = frames[-1] if frames else None
        return np.array(frames), np.array(ids)

    def getLastChunkWithTriggerIndex(self):
        """Return *and clear* the ring-buffer as (frames, frame_ids, trigger_indices, arrivals).

        Like getLastChunk, but with the camera's ``nTriggerIndex`` of every
        frame, so a caller that counts the trigger pulses it sent can tell
        which pulse produced which frame even when frames were lost — and the
        host arrival time (seconds, time.time()) of each frame, which tells
        the same thing from the spacing of frames when the camera reports no
        trigger index.

        The three buffers are read and cleared in one step under the buffer
        lock, so they stay paired even while the SDK delivers frames. Unlike
        getLastChunk this leaves the SDK's own queue alone: it is meant to be
        polled every few milliseconds while triggers arrive, and clearing
        that queue would discard frames that are already on their way.
        """
        with self._bufferLock:
            frames = list(self.frame_buffer)
            ids = list(self.frameid_buffer)
            trigs = list(self.triggerindex_buffer)
            arrivals = list(self.arrival_buffer)
            self.frame_buffer.clear()
            self.frameid_buffer.clear()
            self.triggerindex_buffer.clear()
            self.arrival_buffer.clear()
        # Same fallback bookkeeping as getLastChunk (via flushBuffer).
        self.lastFrameFromBuffer = frames[-1] if frames else None
        self.lastFrameId = -1
        return (np.array(frames), np.array(ids), np.array(trigs, dtype=np.int64),
                np.array(arrivals, dtype=np.float64))

    def getResultingFrameRate(self):
        """Frames per second the camera says it can deliver right now, or None.

        ResultingFrameRate folds in the exposure and the sensor readout (a
        rolling shutter cannot start an exposure before the last row of the
        previous one is read out) and the frame-rate cap, so 1 / this is the
        shortest trigger period the camera honours at the current exposure;
        a trigger that comes sooner is ignored.
        """
        if self.camera is None:
            return None
        try:
            stFps = MVCC_FLOATVALUE()
            for node in ("ResultingFrameRate", "AcquisitionResultingFrameRate"):
                if self.camera.MV_CC_GetFloatValue(node, stFps) == 0 and stFps.fCurValue > 0:
                    return float(stFps.fCurValue)
        except Exception as e:
            self.__logger.debug(f"ResultingFrameRate read failed: {e}")
        return None

    def setROI(self, hpos=None, vpos=None, hsize=None, vsize=None):
        """Set sensor ROI; arguments left as None are unchanged.

        The camera rejects a width/height that does not fit the *current*
        offset, so offsets are zeroed before resizing and applied afterwards.
        The SDK reports failures as return codes, not exceptions: a rejected
        value is logged as an error and not recorded as applied.
        """
        def _set(node, value, attr):
            ret = self.camera.MV_CC_SetIntValue(node, int(value))
            if ret != 0:
                self.__logger.error(f"setROI: {node}={value} rejected ret[0x{ret:x}]")
                return
            setattr(self, attr, value)

        if hsize is not None or vsize is not None:
            _set("OffsetX", 0, "ROI_hpos")
            _set("OffsetY", 0, "ROI_vpos")
        if hsize is not None:
            _set("Width", hsize, "ROI_width")
        if vsize is not None:
            _set("Height", vsize, "ROI_height")
        if hpos is not None:
            _set("OffsetX", hpos, "ROI_hpos")
        if vpos is not None:
            _set("OffsetY", vpos, "ROI_vpos")
        return hpos, vpos, hsize, vsize

    def setPropertyValue(self, property_name, property_value):
        if property_name == "gain":
            self.set_gain(property_value)
        elif property_name == "exposure" or property_name == "exposureTime":
            self.set_exposure_time(property_value)
        elif property_name == "exposure_mode":
            self.set_exposure_mode(property_value)
        elif property_name == "blacklevel":
            self.set_blacklevel(property_value)
        elif property_name == "roi_size":
            self.roi_size = property_value
        elif property_name == "frame_rate":
            self._autoRate = self._hostRate = None
            self.set_frame_rate(property_value)
        elif property_name == "trigger_source":
            self.setTriggerSource(property_value)
        elif property_name == 'mode':
            self.set_camera_mode(isAutomatic=property_value)
        elif property_name == "awb_mode":
            return self.set_white_balance_mode(property_value)
        elif property_name in ("red_gain", "blue_gain"):
            return self.set_balance_ratio(property_name.split("_")[0], property_value)
        else:
            self.__logger.warning(f'Property {property_name} does not exist')
            return False
        return property_value

    def getPropertyValue(self, property_name):
        if property_name == "gain":
            result = self.get_gain()
            return result[0] if result and result[0] is not None else None
        elif property_name == "exposure":
            result = self.get_exposuretime()
            # SDK returns µs, UI/manager expects ms
            return result[0] / 1000.0 if result and result[0] is not None else None
        elif property_name == "exposure_mode":
            stValue = MVCC_ENUMVALUE()
            ret = self.camera.MV_CC_GetEnumValue("ExposureAuto", stValue)
            if ret == 0:
                # 0 = Off (manual), 1 = Once (treated as a transient action in the UI), 2 = Continuous (auto)
                mode_map = {0: 'manual', 1: 'manual', 2: 'auto'}
                return mode_map.get(stValue.nCurValue, 'manual')
            return 'manual'
        elif property_name == "blacklevel":
            return self.get_blacklevel()
        elif property_name == "awb_mode":
            return self.get_white_balance_mode()
        elif property_name in ("red_gain", "blue_gain"):
            return self.get_balance_ratio(property_name.split("_")[0])
        elif property_name in ("image_width", "Width"):
            stWidth = MVCC_INTVALUE()
            self.camera.MV_CC_GetIntValue("Width", stWidth)
            return stWidth.nCurValue
        elif property_name in ("image_height", "Height"):
            stHeight = MVCC_INTVALUE()
            self.camera.MV_CC_GetIntValue("Height", stHeight)
            return stHeight.nCurValue
        elif property_name == "frame_number":
            stValue = MVCC_ENUMVALUE()
            self.camera.MV_CC_GetEnumValue("FrameNum", stValue)
            return stValue.nCurValue
        elif property_name == "roi_size":
            return self.roi_size
        elif property_name == "frame_rate":
            # Report what the camera holds, not what was last requested: a
            # rejected or clamped write must be visible in the UI.
            stEnable = c_bool(False)
            if self.camera.MV_CC_GetBoolValue("AcquisitionFrameRateEnable", stEnable) == 0 \
                    and not stEnable.value:
                return -1
            stRate = MVCC_FLOATVALUE()
            if self.camera.MV_CC_GetFloatValue("AcquisitionFrameRate", stRate) == 0:
                return float(stRate.fCurValue)
            return self.frame_rate
        elif property_name == "trigger_source":
            return self.trigger_source
        else:
            self.__logger.warning(f'Property {property_name} does not exist')
            return None

    def setTriggerSource(self, trigger_source):
        """
        Continous          → free-run
        Internal trigger   → software (SDK) trigger
        External trigger   → hardware trigger on LINE0
        """
        was_streaming = self.is_streaming
        if was_streaming:
            self.suspend_live()                     # safe action (stop grabbing)

        tlow = str(trigger_source).lower()
        try:
            if tlow.find("cont")>=0:
                self.camera.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
                self.__logger.info("Trigger source set to continuous (free run)")
            elif tlow.find("soft")>=0 or tlow in ("internal trigger", "software", "software trigger"):
                ret = self.camera.MV_CC_SetEnumValue("TriggerMode",  MV_TRIGGER_MODE_ON)
                if ret != 0:
                    self.__logger.error(f"Set TriggerMode failed! ret [0x{ret:x}]")
                    return False
                ret = self.camera.MV_CC_SetEnumValue("TriggerSource", MV_TRIGGER_SOURCE_SOFTWARE)
                if ret != 0:
                    self.__logger.error(f"Set TriggerSource failed! ret [0x{ret:x}]")
                    return False
                self.__logger.info("Trigger source set to software trigger")
            elif tlow.find("ext")>=0 or tlow in ("external trigger", "hardware", "line0"):
                self.camera.MV_CC_SetEnumValue("TriggerMode",  MV_TRIGGER_MODE_ON)
                self.camera.MV_CC_SetEnumValue("TriggerSource", MV_TRIGGER_SOURCE_LINE0)
                # TriggerActivation is left as the camera has it (existing
                # setups may rely on a saved edge); the strobed prescan sets
                # and restores it explicitly.
                self.__logger.info("Trigger source set to external trigger (LINE0)")

            else:
                self.__logger.warning(f"Unknown trigger source: {trigger_source}")
                return False

            self.trigger_source = trigger_source      # remember selection
            if "cont" not in tlow and self._autoRate is not None:
                self._applyAutoRate(None)              # the trigger sets the pace now (start_live caps again)
            return True

        finally:
            if was_streaming:                         # resume if we had been running
                self.start_live()

    def send_trigger(self):
        """Fire one software trigger pulse when trigger source is set to software."""
        ret = self.camera.MV_CC_SetCommandValue("TriggerSoftware")
        if ret != 0:
            self.__logger.error(f"Software trigger failed! ret [0x{ret:x}]")
            return False
        return True

    # GenICam enum entries used when the binding cannot set enums by string.
    _TRIGGER_ACTIVATION_VALUES = {"RisingEdge": 0, "FallingEdge": 1,
                                  "LevelHigh": 2, "LevelLow": 3}

    def _setEnumByString(self, node, value, numeric=None):
        """Set an enum node by its entry name; returns the SDK code (0 = ok).

        Falls back to the numeric value when the binding has no
        MV_CC_SetEnumValueByString. Never raises: a model without the node
        answers with an error code, and an exception becomes -1.
        """
        try:
            if hasattr(self.camera, "MV_CC_SetEnumValueByString"):
                ret = self.camera.MV_CC_SetEnumValueByString(node, value)
                if ret == 0 or numeric is None:
                    return ret
            if numeric is not None:
                return self.camera.MV_CC_SetEnumValue(node, numeric)
            return -1
        except Exception as e:
            self.__logger.debug(f"{node}={value} raised {e}")
            return -1

    def setTriggerActivation(self, edge: str = "RisingEdge") -> bool:
        """Which edge (or level) of the trigger line starts an exposure.

        ``edge`` is a GenICam TriggerActivation entry: RisingEdge,
        FallingEdge, LevelHigh or LevelLow. Returns False (and logs) when the
        camera refuses; nothing raises.
        """
        ret = self._setEnumByString("TriggerActivation", str(edge),
                                    self._TRIGGER_ACTIVATION_VALUES.get(str(edge)))
        if ret != 0:
            self.__logger.warning(
                f"Set TriggerActivation={edge} failed ret[0x{ret & 0xffffffff:x}]")
            return False
        return True

    def getTriggerActivation(self):
        """Current TriggerActivation entry name (e.g. "RisingEdge"), or None if unreadable."""
        try:
            st = MVCC_ENUMVALUE()
            ret = self.camera.MV_CC_GetEnumValue("TriggerActivation", st)
            if ret != 0:
                return None
            names = {v: k for k, v in self._TRIGGER_ACTIVATION_VALUES.items()}
            return names.get(int(st.nCurValue))
        except Exception as e:
            self.__logger.debug(f"Get TriggerActivation raised {e}")
            return None

    def setTriggerDelayUs(self, us: float) -> bool:
        """Delay between the trigger edge and the start of exposure, in µs.

        Returns False (and logs) when the camera has no TriggerDelay node or
        rejects the value.
        """
        try:
            ret = self.camera.MV_CC_SetFloatValue("TriggerDelay", float(us))
        except Exception as e:
            self.__logger.warning(f"Set TriggerDelay={us} us raised {e}")
            return False
        if ret != 0:
            self.__logger.warning(f"Set TriggerDelay={us} us failed ret[0x{ret & 0xffffffff:x}]")
            return False
        return True

    # Feature names under which cameras expose the shutter mode.
    _SHUTTER_MODE_NODES = ("SensorShutterMode", "ShutterMode")

    def setShutterMode(self, mode: str) -> bool:
        """Select the sensor shutter mode, e.g. "Rolling" or "GlobalReset".

        Global reset release opens every row at once, so a short flash
        needs only a short exposure window. Many models have no such node;
        then this returns False and the camera is unchanged.
        """
        for node in self._SHUTTER_MODE_NODES:
            if self._setEnumByString(node, str(mode)) == 0:
                self.__logger.info(f"{node} set to {mode}")
                return True
        self.__logger.warning(f"Shutter mode {mode} not supported by this camera")
        return False

    def setTriggerIndexEmbedding(self, enable: bool = True) -> bool:
        """Ask the camera to report its trigger counter with every frame.

        Some HIK models fill ``nTriggerIndex`` only when the embedded frame
        info for the external trigger count is switched on. That info
        overwrites the first bytes of each image, which is why it is only
        switched on while it is needed. Returns False when unsupported.
        """
        was_streaming = self.is_streaming
        if was_streaming:
            self.suspend_live()
        try:
            ret = self._setEnumByString("FrameSpecInfoSelector", "ExtTriggerCount")
            if ret == 0:
                ret = self.camera.MV_CC_SetBoolValue("FrameSpecInfo", bool(enable))
        except Exception as e:
            self.__logger.warning(f"Trigger index embedding raised {e}")
            ret = -1
        finally:
            if was_streaming:
                self.start_live()
        if ret != 0:
            self.__logger.warning(
                f"Trigger index embedding {'on' if enable else 'off'} failed "
                f"ret[0x{ret & 0xffffffff:x}]; nTriggerIndex may not be reported")
            return False
        return True

    def snapSoftwareTrigger(self, timeout: float = 2.0):
        """Fire one software trigger and return the frame it produces.

        Requires the camera to already be in software-trigger mode
        (``setTriggerSource('software')``). Because the frame is exposed *in
        response to* the trigger, the returned image is guaranteed to be acquired
        AFTER this call — i.e. after the stage move/settle — which eliminates the
        free-run buffer lag that otherwise desyncs grabs from the stage. We flush
        first so no pre-trigger frame can be mistaken for the triggered one.

        A picture that comes sooner than its exposure takes was begun before the trigger, and
        is dropped: the one that was running when free running ended (the camera still sends
        it), or one that came too late for its own call. The camera keeps our trigger until
        that exposure is through, so once such a picture was returned, every later one of the
        series was the previous call's, exposed while the stage moved (FRAME 2026-12-23, seen
        with exposures longer than the time between two pictures).
        """
        exposure_s = (self.get_exposuretime()[0] or 0) / 1e6
        self.flushBuffer()
        prev_id = self.frameNumber
        t0 = time.monotonic()
        if not self.send_trigger():
            return self.getLast()
        while time.monotonic() - t0 < timeout:
            fid = self.frameid_buffer[-1] if self.frameid_buffer else prev_id
            if fid != prev_id:
                if time.monotonic() - t0 >= exposure_s:
                    return self.frame_buffer[-1]
                prev_id = fid
            time.sleep(0.003)
        self.__logger.warning("snapSoftwareTrigger: timed out waiting for triggered frame")
        return self.frame_buffer[-1] if self.frame_buffer else None

    def openPropertiesGUI(self):
        pass

    def getFrameNumber(self):
        return self.frameNumber

    # ── live-stream latency instrumentation ──────────────────────────────────
    def _newStreamStats(self):
        """Fresh per-session counters; reset on every start_live()."""
        return {
            "frames": 0,
            "fps_callback": 0.0,       # rate at which the SDK delivers to Python
            "callback_ms_avg": 0.0,    # Python conversion+push cost per frame
            "callback_ms_max": 0.0,
            "sdk_lag_ms_now": None,    # t_callback - nHostTimeStamp of the frame
            "sdk_lag_ms_avg": None,    # GROWING avg => backlog upstream of Python
            "sdk_lag_ms_max": None,
            "frame_gaps": 0,           # frames the SDK dropped (nFrameNum jumps)
            "lost_packets": 0,         # GigE packet loss reported by the driver
            # Camera-side latency: (host receive time - device exposure time),
            # relative to the first frame of the session. GROWING => frames are
            # being held BEFORE the host driver sees them, i.e. in the camera's
            # on-board frame memory (sensor faster than the link/host drains).
            # sdk_lag_ms_* cannot see this: nHostTimeStamp is stamped on arrival.
            "cam_lag_ms_now": None,
            "cam_lag_ms_max": None,
            "dev_tick_hz": None,       # device timestamp tick rate (estimated, snapped)
            "resulting_fps": None,     # camera's own ResultingFrameRate node at start
            "_dev_ts0": None,
            "_host_ts0": None,
            "_cam_lag0": None,
            "_last_frame_num": None,
            "_last_entry_t": None,
            "_started": time.time(),
        }

    _DEV_TICK_CANDIDATES_HZ = (1e9, 5e8, 2.5e8, 1.25e8, 1e8, 6.25e7, 1e7, 1e6, 1e5, 1e3)

    def _updateStreamStats(self, t_entry, host_ts_ms, frame_num, lost_packets, dev_ts=0):
        """Update EMA latency stats; runs on the SDK callback thread (keep cheap)."""
        s = self._streamStats
        a = 0.05  # EMA weight
        s["frames"] += 1
        # Camera-side buffering: compare the device (exposure) clock against the
        # host receive clock. The tick rate of the device clock is not exposed
        # by this binding, so estimate it from the first ~2 s and snap it to the
        # nearest conventional rate; the drift we look for is seconds, not
        # the few percent that snapping tolerates.
        if dev_ts and host_ts_ms:
            if s["_dev_ts0"] is None:
                s["_dev_ts0"], s["_host_ts0"] = dev_ts, float(host_ts_ms)
            elif s["dev_tick_hz"] is None:
                d_host = (float(host_ts_ms) - s["_host_ts0"]) / 1000.0
                d_dev = dev_ts - s["_dev_ts0"]
                if d_host >= 2.0 and d_dev > 0:
                    raw = d_dev / d_host
                    s["dev_tick_hz"] = min(self._DEV_TICK_CANDIDATES_HZ,
                                           key=lambda c: abs(np.log(c) - np.log(raw)))
                    self.__logger.info(
                        f"HIK device clock: ~{raw:.3g} ticks/s, using {s['dev_tick_hz']:.3g} Hz")
            else:
                dev_ms = (dev_ts - s["_dev_ts0"]) * 1000.0 / s["dev_tick_hz"]
                lag = (float(host_ts_ms) - s["_host_ts0"]) - dev_ms
                if s["_cam_lag0"] is None:
                    s["_cam_lag0"] = lag
                lag -= s["_cam_lag0"]
                s["cam_lag_ms_now"] = lag
                s["cam_lag_ms_max"] = lag if s["cam_lag_ms_max"] is None else max(s["cam_lag_ms_max"], lag)
        cb_ms = (time.time() - t_entry) * 1000.0
        s["callback_ms_avg"] = cb_ms if s["frames"] == 1 else (1 - a) * s["callback_ms_avg"] + a * cb_ms
        if cb_ms > s["callback_ms_max"]:
            s["callback_ms_max"] = cb_ms
        if s["_last_entry_t"] is not None:
            dt = t_entry - s["_last_entry_t"]
            if dt > 0:
                inst = 1.0 / dt
                s["fps_callback"] = inst if s["fps_callback"] == 0.0 else (1 - a) * s["fps_callback"] + a * inst
        s["_last_entry_t"] = t_entry
        if host_ts_ms:
            lag = t_entry * 1000.0 - float(host_ts_ms)
            s["sdk_lag_ms_now"] = lag
            s["sdk_lag_ms_avg"] = lag if s["sdk_lag_ms_avg"] is None else (1 - a) * s["sdk_lag_ms_avg"] + a * lag
            s["sdk_lag_ms_max"] = lag if s["sdk_lag_ms_max"] is None else max(s["sdk_lag_ms_max"], lag)
        if s["_last_frame_num"] is not None and frame_num > s["_last_frame_num"] + 1:
            s["frame_gaps"] += frame_num - s["_last_frame_num"] - 1
        s["_last_frame_num"] = frame_num
        if lost_packets:
            s["lost_packets"] += int(lost_packets)
        if s["frames"] % self.KEEP_UP_EVERY == 0:
            self._keepUp(s)
        # Periodic compact report so the buildup is visible in plain logs.
        if s["frames"] % 200 == 0:
            fmt = lambda v: "n/a" if v is None else f"{v:.0f}"
            line = (
                f"HIK stream: n={s['frames']} fps={s['fps_callback']:.1f} "
                f"cb={s['callback_ms_avg']:.1f}/{s['callback_ms_max']:.0f}ms "
                f"sdk_lag(now/avg/max)={fmt(s['sdk_lag_ms_now'])}/{fmt(s['sdk_lag_ms_avg'])}/{fmt(s['sdk_lag_ms_max'])}ms "
                f"cam_lag(now/max)={fmt(s['cam_lag_ms_now'])}/{fmt(s['cam_lag_ms_max'])}ms "
                f"cam_fps={fmt(s['resulting_fps'])} "
                f"gaps={s['frame_gaps']} lost_pkts={s['lost_packets']}"
            )
            if s["cam_lag_ms_now"] is not None and s["cam_lag_ms_now"] > 300:
                self.__logger.warning(line + "  <-- frames held in the CAMERA before the host sees them "
                                      "(sensor outruns the link/host; cap AcquisitionFrameRate below cam_fps)")
            elif s["sdk_lag_ms_avg"] is not None and s["sdk_lag_ms_avg"] > 300:
                self.__logger.warning(line + "  <-- frame backlog building upstream of Python (SDK/driver queue)")
            else:
                self.__logger.info(line)

    KEEP_UP_EVERY = 40      # frames between two looks at whether the host keeps up
    LATE_MS = 100.0         # pictures this late (the camera's clock against the host's) mean a queue

    def _keepUp(self, s):
        """Free-running camera faster than the callback: cap it below what gets through.

        The surplus waits in the camera's memory, and every picture comes late: 0.6 s at
        60 fps against 14 (FRAME, 2026-12-17), which put a prescan's frames 15 mm off. On
        frames dropped, or pictures more than LATE_MS late and getting later (a camera only a little faster than
        the host fills its memory slowly, without dropping any), the cap goes to 70 % of what got through (a queue drains only as fast
        as the cap is below that), later up to 85 % of it; what got through is remembered,
        so the next start begins capped (start_live). A trigger takes the cap off
        (setTriggerSource), and so does setting the frame rate. ``frame_rate`` keeps what the
        user asked for. The camera is set from a thread of its own: this runs in the SDK's
        callback."""
        missed = s["frame_gaps"] - s.get("_gaps_before", 0)
        s["_gaps_before"] = s["frame_gaps"]
        if "cont" not in str(getattr(self, "trigger_source", "Continuous")).lower():
            return
        if s["frames"] <= self.KEEP_UP_EVERY or s["callback_ms_avg"] <= 0:
            return                                  # the first frames are slower
        through = s["fps_callback"] or 1000.0 / s["callback_ms_avg"]
        late, before = s.get("cam_lag_ms_now"), s.get("_late_before")
        s["_late_before"] = late
        growing = late is not None and before is not None and late > self.LATE_MS and late > before + 20
        if missed > 0.1 * self.KEEP_UP_EVERY or growing:
            limit = self._autoRate or float(s.get("resulting_fps") or through)
            self._hostRate = min(through, limit) if self._hostRate is None else min(self._hostRate, through, limit)
            rate = max(2.0, 0.7 * self._hostRate)
        elif self._autoRate is not None and self._hostRate and self._autoRate < 0.8 * self._hostRate \
                and (late is None or late < 0.5 * self.LATE_MS):
            rate = 0.85 * self._hostRate
        else:
            return
        self._autoRate = rate
        threading.Thread(target=self._applyAutoRate, args=(rate,), daemon=True).start()

    def _applyAutoRate(self, rate):
        """Cap the camera at ``rate`` fps, or (None) give back what the user asked for."""
        asked = self.frame_rate
        try:
            if rate is None:
                self.set_frame_rate(asked)
            else:
                self.set_frame_rate(rate)
                self.__logger.info(f"Camera capped at {rate:.1f} fps: the host does not keep up with more, "
                                   "and pictures would come late")
        except Exception as e:
            self.__logger.warning(f"Could not set the camera's frame rate: {e}")
        finally:
            self.frame_rate = asked
            self._autoRate = rate

    def getStreamDiagnostics(self) -> dict:
        """Snapshot of the streaming pipeline health (poll while live view runs).

        How to read it:
        * ``cam_lag_ms_*`` growing over time  -> frames are held INSIDE the camera
          (on-board memory) because the sensor runs faster than the USB/GigE
          link or host drains it; ``fps_callback`` < ``resulting_fps`` says the
          same thing. Only a stream stop/start empties that memory. Fix: cap
          AcquisitionFrameRate below the sustained callback rate.
        * ``sdk_lag_ms_*`` growing over time  -> backlog in the SDK/driver queue
          (before Python). Flat & small -> SDK side is real-time.
        * ``latest_frame_age_ms`` small       -> Python has a fresh frame; if the
          browser still lags, the buildup is in encode/socket/frontend.
        * ``frame_gaps`` growing              -> SDK drops frames when its queue is
          full (bounded latency); zero gaps despite slow consumer -> unbounded FIFO.
        """
        s = {k: v for k, v in self._streamStats.items() if not k.startswith("_")}
        last_entry = self._streamStats.get("_last_entry_t")
        s["latest_frame_age_ms"] = None if last_entry is None else (time.time() - last_entry) * 1000.0
        s["uptime_s"] = time.time() - self._streamStats.get("_started", time.time())
        s["is_streaming"] = self.is_streaming
        s["buffered_frames"] = len(self.frame_buffer)
        s["set_image_node_num_ret"] = self._nodeNumRet
        s["set_grab_strategy_ret"] = self._grabStrategyRet
        return s

    def getDiagnostics(self) -> dict:
        """Call this from the REST API or a notebook to see camera state."""
        stFormat = MVCC_ENUMVALUE()
        self.camera.MV_CC_GetEnumValue("PixelFormat", stFormat)
        
        frame = self.getLast()
        frame_info = {}
        if frame is not None:
            frame_info = {
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "min": int(frame.min()),
                "max": int(frame.max()),
                "mean_per_channel": (
                    [float(frame[:,:,c].mean()) for c in range(frame.shape[2])]
                    if frame.ndim == 3 else [float(frame.mean())]
                ),
            }
        
        return {
            "active_pixel_format_hex": f"0x{self._activePixelFormat:x}",
            "actual_pixel_format_hex": f"0x{stFormat.nCurValue:x}",
            "isRGB": self.isRGB,
            "is_streaming": self.is_streaming,
            "frame": frame_info,
            "stream": self.getStreamDiagnostics(),
        }

    # ── helper ---------------------------------------------------------------
    def _hw_timestamp(self, info):
        """Return 64-bit device time-stamp from MV_FRAME_OUT_INFO_EX."""
        try:                     # new SDK (≥2019)
            hi = info.nDevTimeStampHigh
            lo = info.nDevTimeStampLow
            return (hi << 32) | lo
        except AttributeError:   # very old SDK
            return getattr(info, "nHostTimeStamp", 0)
# ----------------------------------------------------------------------------
# Convenience: context‑manager support
# ----------------------------------------------------------------------------
    def __enter__(self):
        self.start_live()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
