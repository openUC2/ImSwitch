import collections
import time
import numpy as np
from typing import List, Optional
from ctypes import *
from enum import Enum
import sys

from imswitch.imcommon.model import initLogger

# Platform-specific imports
if sys.platform.startswith('linux'):
    try:
        from imswitch.imcontrol.model.interfaces.tucam.TUCam import *
        TUCSEN_SDK_AVAILABLE = True
        TUCSEN_PLATFORM = "linux"
    except Exception as e:
        print(f"Could not import Tucsen camera libraries for Linux: {e}")
        TUCSEN_SDK_AVAILABLE = False
        TUCSEN_PLATFORM = None
elif sys.platform.startswith('win'):
    try:
        from imswitch.imcontrol.model.interfaces.tucam_win.TUCam import *
        TUCSEN_SDK_AVAILABLE = True
        TUCSEN_PLATFORM = "windows"
    except Exception as e:
        print(f"Could not import Tucsen camera libraries for Windows: {e}")
        TUCSEN_SDK_AVAILABLE = False
        TUCSEN_PLATFORM = None
else:
    print(f"Tucsen camera interface not supported on {sys.platform}")
    TUCSEN_SDK_AVAILABLE = False
    TUCSEN_PLATFORM = None

class TucsenMode(Enum):
    HDR = 0
    CMS = 1
    HIGH_SPEED = 2


class CallBack():
    def __init__(self, TUCAMOPEN_PARA):
        self.TUCAMOPEN = TUCAMOPEN_PARA
    def OnCallbackBuffer(self):
        m_rawHeader = TUCAM_RAWIMG_HEADER()
        print('TUCAM_Buf_GetData')
        try:
            # ch:回调获取数据流 | en:Callback get stream
            Result = TUCAM_Buf_GetData(self.TUCAMOPEN.hIdxTUCam, pointer(m_rawHeader))
            print('TUCAM_Buf_GetData = ', Result)
            # buf = create_string_buffer(m_rawHeader.uiImgSize)
            # pointer_data = c_void_p(m_rawHeader.pImgData)
            # memmove(buf, pointer_data, m_rawHeader.uiImgSize)
            #
            # test_path = "result.raw"
            # with open(test_path, 'wb') as f:
            #     f.write(bytes(buf))
            #     f.close()
            # print(m_rawHeader.uiIndex)
            # print(m_rawHeader.uiImgSize)
            # print(m_rawHeader.usWidth)
            # print(m_rawHeader.usHeight)
        except Exception:
            print('except')

# ----------------------------------------------------------------------------
#  Callback signature for Tucsen
# ----------------------------------------------------------------------------
TUCSEN_CALLBACK_SIG = CFUNCTYPE(
    None,
    c_void_p  # user data pointer
)


class CameraTucsen:
    """Callback-based Tucsen wrapper compatible with ImSwitch - no threading needed."""

    @staticmethod
    def force_cleanup():
        """Emergency cleanup that can be called even without a proper instance"""
        print("Performing emergency cleanup...")
        try:
            # Try to uninit any existing API session
            TUCAM_Api_Uninit()
            time.sleep(0.5)
        except Exception:
            pass

        try:
            # Try to init and immediately uninit to reset state
            dummy_init = TUCAM_INIT(0, b'./')
            TUCAM_Api_Init(pointer(dummy_init), 1000)
            time.sleep(0.1)
            TUCAM_Api_Uninit()
            time.sleep(0.5)
        except Exception:
            pass

        print("Emergency cleanup completed")

    @staticmethod
    def _rc(ret) -> int:
        try:
            return int(ret.value) if hasattr(ret, "value") else int(ret)
        except Exception:
            return 0

    @staticmethod
    def _ok(ret) -> bool:
        try:
            success = TUCAMRET.TUCAMRET_SUCCESS.value
        except Exception:
            success = 0
        return CameraTucsen._rc(ret) == success

    # tap(frame, frame_number, timestamp): gets every frame (see setFrameTap)
    frame_tap = None
    _last_index = None   # the camera's own counter of the last frame

    def __init__(self, cameraNo=None, exposure_time=10, gain=0, frame_rate=-1, blacklevel=100, isRGB=False, binning=1, flipImage=(False, False)):
        super().__init__()
        self.__logger = initLogger(self, tryInheritParent=False)

        self.model = "CameraTucsen"
        self.shape = (0, 0)
        self.is_connected = False
        self.is_streaming = False

        self.blacklevel = blacklevel
        self.exposure_time = exposure_time
        self.gain = gain
        self.frame_rate = frame_rate
        self.cameraNo = cameraNo if cameraNo is not None else 0
        self.isRGB = bool(isRGB)
        self.binning = binning
        self.flipImage = flipImage  # (flipY, flipX)

        self.NBuffer = 5
        self.frame_buffer = collections.deque(maxlen=self.NBuffer)
        self.frameid_buffer = collections.deque(maxlen=self.NBuffer)
        self.global_frameid = 0

        self.SensorHeight = 0
        self.SensorWidth = 0

        self.lastFrameFromBuffer = None
        self.lastFrameId = -1

        # Callback-based approach - no threading
        self._current_frame: Optional[np.ndarray] = None
        self.camera_handle = None

        if not TUCSEN_SDK_AVAILABLE:
            raise Exception("Tucsen SDK not available")

        if TUCSEN_PLATFORM == "windows":
            # Use the tucam_win directory as config path to avoid conflicts with other camera SDKs
            import os
            tucam_dir = os.path.dirname(os.path.abspath(__file__))
            tucam_win_dir = os.path.join(tucam_dir, 'tucam_win')
            self.Path = tucam_win_dir
            self.TUCAMINIT = None
            self.TUCAMOPEN = None

        if sys.platform.startswith('win'):
            self.force_cleanup()

        self._open_camera(self.cameraNo)
        self.trigger_source = "Continuous"

        # The camera powers on in whichever RESOLUTION/SENSITIVE mode it was
        # last left in; force it to match the requested binning explicitly
        # so SensorWidth/SensorHeight (and thus fullShape) are correct before
        # any frame is ever grabbed.
        self.setBinning(self.binning)

        # Setup callback like HIK camera
        self._setup_callback()

    def _setup_callback(self):
        """Setup callback function for frame capture like HIK camera"""
        if False and sys.platform.startswith('linux'):
            m_callback = CallBack(self.camera_handle)
            CALL_BACK_FUN = BUFFER_CALLBACK(m_callback.OnCallbackBuffer)
            CALL_BACK_USER = CONTEXT_CALLBACK(m_callback.__class__)
            TUCAM_Buf_DataCallBack(self.camera_handle, CALL_BACK_FUN, CALL_BACK_USER)




        self._sdk_cb = self._wrap_callback(self._on_frame_callback)
        try:
            ret = TUCAM_Buf_DataCallBack(self.camera_handle, self._sdk_cb, None)
            if ret != TUCAMRET.TUCAMRET_SUCCESS:
                self.__logger.warning(f"Callback registration returned: {ret}")
            else:
                self.__logger.info("Callback registered successfully")
        except Exception as e:
            self.__logger.error(f"Failed to register callback: {e}")

    def _wrap_callback(self, user_cb):
        """Wrap user callback for SDK"""
        def _callback():
            try:
                # Get frame data using TUCAM_Buf_GetData like the example
                m_rawHeader = TUCAM_RAWIMG_HEADER()
                result = TUCAM_Buf_GetData(self.camera_handle, pointer(m_rawHeader))

                if result == TUCAMRET.TUCAMRET_SUCCESS:
                    # Convert to numpy array
                    frame = self._convert_raw_to_numpy(m_rawHeader)
                    if frame is not None:
                        user_cb(frame, m_rawHeader.uiIndex, m_rawHeader.dblTimeStamp)
                else:
                    pass  # No frame available

            except Exception as e:
                self.__logger.error(f"Callback error: {e}")

        return BUFFER_CALLBACK(_callback)

    def _convert_raw_to_numpy(self, rawHeader):
        """Convert TUCAM_RAWIMG_HEADER to numpy array"""
        try:
            width = rawHeader.usWidth
            height = rawHeader.usHeight
            channels = rawHeader.ucChannels
            elem_bytes = rawHeader.ucElemBytes
            img_size = rawHeader.uiImgSize

            if rawHeader.pImgData == 0 or img_size == 0:
                return None

            # Create buffer from raw data
            if elem_bytes == 1:
                dtype = np.uint8
            elif elem_bytes == 2:
                dtype = np.uint16
            else:
                dtype = np.uint8

            # Extract data from pointer
            data_ptr = cast(rawHeader.pImgData, POINTER(c_ubyte * img_size))
            buf = np.frombuffer(data_ptr.contents, dtype=dtype)

            # Reshape based on channels
            if channels == 1:
                frame = buf.reshape(height, width)
            elif channels == 3:
                frame = buf.reshape(height, width, 3)
            else:
                frame = buf.reshape(height, width)

            # Apply flip if needed (zero-CPU operation using numpy)
            if self.flipImage[0]:  # flipY
                frame = np.flip(frame, axis=0)
            if self.flipImage[1]:  # flipX
                frame = np.flip(frame, axis=1)

            return frame.copy()  # Make a copy to avoid memory issues

        except Exception as e:
            self.__logger.error(f"Frame conversion error: {e}")
            return None

    def _on_frame_callback(self, frame: np.ndarray, frame_id: int, timestamp: float):
        """Handle new frame from callback - similar to HIK camera"""
        try:
            # On the first frame, reconcile SensorWidth/SensorHeight with the
            # actual delivered frame dimensions.  The camera may apply internal
            # binning that TUIDI_CURRENT_WIDTH/HEIGHT does not account for.
            if frame is not None and (self.SensorHeight != frame.shape[0] or self.SensorWidth != frame.shape[1]):
                self.__logger.info(
                    f"Actual frame size {frame.shape[1]}x{frame.shape[0]} differs from "
                    f"reported sensor size {self.SensorWidth}x{self.SensorHeight}; "
                    "updating to match delivered frames."
                )
                self.SensorWidth = frame.shape[1]
                self.SensorHeight = frame.shape[0]
                self.shape = (self.SensorHeight, self.SensorWidth)

            # The camera's index rolls over after 255: unwrap it, so that a lost
            # frame leaves a gap in the frame number. A constant index counts by one.
            step = 1 if self._last_index is None else frame_id - self._last_index
            self._last_index = frame_id
            self.global_frameid += step if step > 0 else (step & 0xFF) or 1
            self.frame_buffer.append(frame)
            self.frameid_buffer.append(self.global_frameid)
            self._current_frame = frame
            tap = self.frame_tap
            if tap is not None:
                tap(frame, self.global_frameid, timestamp)

        except Exception as e:
            self.__logger.error(f"Frame handling error: {e}")

    # -------- Open/close ----------------------------------------------------
    def _open_camera(self, camera_index: int):
        try:
            if TUCSEN_PLATFORM == "linux":
                self._open_camera_linux(camera_index)
            elif TUCSEN_PLATFORM == "windows":
                self._open_camera_windows(camera_index)
            else:
                raise Exception("Unsupported platform for Tucsen camera")
        except Exception as e:
            self.__logger.error(f"Failed to open Tucsen camera: {e}")
            self.is_connected = False
            raise

    def _open_camera_linux(self, camera_index: int):
        self.Path = '/home/uc2/ImSwitch' #'./' # TODO:
        self.TUCAMINIT = TUCAM_INIT(0, self.Path.encode('utf-8'))
        TUCAM_Api_Init(pointer(self.TUCAMINIT), 5000)
        print(self.TUCAMINIT.uiCamCount)
        print(self.TUCAMINIT.pstrConfigPath)

        self.TUCAMOPEN = TUCAM_OPEN(0, 0)
        # ch:初始化相机枚举相机个数 | en:Initializing Cameras Enumerates the number of cameras
        if self.TUCAMINIT.uiCamCount == 0:
            TUCAM_Api_Uninit()
            raise Exception("No Tucsen camera found")
        print('Connect %d camera' % self.TUCAMINIT.uiCamCount)
        TUCAM_Dev_Open(pointer(self.TUCAMOPEN))  # TODO need camera connected


        #ret = TUCAM_Api_Init()
        # Do not hard-fail on non-zero here; Linux bindings may return 0/None
        #opCam = TUCAM_OPEN(0, 0)
        #opCam.uiIdxOpen = camera_index
        #ret = TUCAM_Dev_Open(byref(opCam))
        #if not self._ok(ret):
        #    raise Exception(f"Failed to open Tucsen camera {camera_index}: {ret}")
        self.camera_handle = self.TUCAMOPEN.hIdxTUCam
        self._get_sensor_info()
        self.is_connected = True
        self.__logger.info(f"Opened Tucsen camera {camera_index} (Linux)")

    def _open_camera_windows(self, camera_index: int):
        """Windows-specific camera initialization following working pattern exactly."""
        # Cleanup any existing session before opening (like working code)
        self.__logger.info("Cleaning up any existing camera session...")
        try:
            self._shutdown_capture()
        except:
            pass  # May not have camera_handle yet

        # Try to close any existing handle
        if hasattr(self, 'TUCAMOPEN') and getattr(self.TUCAMOPEN, 'hIdxTUCam', 0) != 0:
            try:
                TUCAM_Dev_Close(self.TUCAMOPEN.hIdxTUCam)
                self.__logger.info("Closed existing camera handle")
            except Exception as e:
                self.__logger.info(f"Error closing existing handle: {e}")

        # Initialize exactly like working code
        self.TUCAMINIT = TUCAM_INIT(0, self.Path.encode('utf-8'))
        self.TUCAMOPEN = TUCAM_OPEN(0, 0)
        ret = TUCAM_Api_Init(pointer(self.TUCAMINIT), 2000)  # Match working code timeout
        self.__logger.info(f"API Init result: {ret}")
        self.__logger.info(f"Camera count: {self.TUCAMINIT.uiCamCount}")

        if self.TUCAMINIT.uiCamCount == 0:
            raise Exception("No Tucsen cameras found")
        if camera_index >= self.TUCAMINIT.uiCamCount:
            raise Exception(f"Camera index {camera_index} not available. Found {self.TUCAMINIT.uiCamCount} cameras")

        # Open camera exactly like working code
        self.TUCAMOPEN = TUCAM_OPEN(camera_index, 0)
        self.__logger.info(f"Opening camera index {camera_index}")
        TUCAM_Dev_Open(pointer(self.TUCAMOPEN))

        if self.TUCAMOPEN.hIdxTUCam == 0:
            raise Exception(f"Failed to open Tucsen camera {camera_index}")
        else:
            self.__logger.info("Open the camera success!")

        self.camera_handle = self.TUCAMOPEN.hIdxTUCam
        self.__logger.info(f"Camera handle set to: {self.camera_handle}")

        # Skip immediate test - it interferes with threaded capture
        # The camera is working (was verified), go straight to normal operation

        self._get_sensor_info()
        self.is_connected = True
        self.__logger.info(f"Opened Tucsen camera {camera_index} (Windows)")

    def _test_immediate_capture(self):
        """Test capture immediately after camera opens to verify handle works."""
        self.__logger.info("Testing immediate capture to verify camera handle...")

        try:
            # Check current trigger mode first
            m_tgr = TUCAM_TRIGGER_ATTR()
            try:
                ret = TUCAM_Cap_GetTrigger(self.camera_handle, pointer(m_tgr))
                self.__logger.info(f"Current trigger mode: {m_tgr.nTgrMode}")
                self.__logger.info(f"Trigger buffer frames: {m_tgr.nBufFrames}")
            except Exception as e:
                self.__logger.error(f"Failed to get trigger mode: {e}")

            # Force set to continuous sequence mode like working example
            m_tgr.nTgrMode = TUCAM_CAPTURE_MODES.TUCCM_SEQUENCE.value
            m_tgr.nBufFrames = 10  # Like working examples
            try:
                ret = TUCAM_Cap_SetTrigger(self.camera_handle, m_tgr)
                self.__logger.info(f"Set trigger mode result: {ret}")
            except Exception as e:
                self.__logger.error(f"Failed to set trigger mode: {e}")

            # Follow exact working pattern from the standalone code
            m_frame = TUCAM_FRAME()
            m_frformat = TUFRM_FORMATS
            m_capmode = TUCAM_CAPTURE_MODES

            m_frame.pBuffer = 0
            m_frame.ucFormatGet = m_frformat.TUFRM_FMT_USUAl.value
            m_frame.uiRsdSize = 1

            # Allocate buffer using the handle we just got
            self.__logger.info(f"Allocating buffer with handle: {self.camera_handle}")
            ret = TUCAM_Buf_Alloc(self.camera_handle, pointer(m_frame))
            self.__logger.info(f"Immediate test - Buffer allocation result: {ret}")

            # Start capture
            self.__logger.info("Starting capture for immediate test...")
            ret = TUCAM_Cap_Start(self.camera_handle, m_tgr.nTgrMode)
            self.__logger.info(f"Immediate test - Capture start result: {ret}")

            # Try to get one frame
            self.__logger.info("Waiting for one frame in immediate test...")
            try:
                result = TUCAM_Buf_WaitForFrame(self.camera_handle, pointer(m_frame), 2000)
                self.__logger.info(f"IMMEDIATE TEST SUCCESS! Frame captured: {result}")
                self.__logger.info(
                    f"Frame: width:{m_frame.usWidth}, height:{m_frame.usHeight}, "
                    f"channels:{m_frame.ucChannels}, elembytes:{m_frame.ucElemBytes}, "
                    f"image size:{m_frame.uiImgSize}"
                )
            except Exception as frame_error:
                self.__logger.error(f"IMMEDIATE TEST FAILED - Frame wait error: {frame_error}")

            # Cleanup immediately
            self.__logger.info("Cleaning up immediate test...")
            try:
                TUCAM_Buf_AbortWait(self.camera_handle)
            except:
                pass
            try:
                TUCAM_Cap_Stop(self.camera_handle)
            except:
                pass
            try:
                TUCAM_Buf_Release(self.camera_handle)
            except:
                pass

            self.__logger.info("Immediate test completed")

        except Exception as e:
            self.__logger.error(f"Immediate test failed: {e}")
            import traceback
            traceback.print_exc()

    def _get_sensor_info(self):
        """Get sensor info without allocating buffers (follow working code pattern)."""
        # get the real sensor info from the camera properties, so that we can update the dimensions in case of binning or cropping
        try:
            m_infoid = TUCAM_IDINFO
            TUCAMVALUEINFO = TUCAM_VALUE_INFO(m_infoid.TUIDI_CAMERA_MODEL.value, 0, 0, 0)
            TUCAM_Dev_GetInfo(self.TUCAMOPEN.hIdxTUCam, pointer(TUCAMVALUEINFO))
            self.__logger.info('Camera Name:%#s' % TUCAMVALUEINFO.pText)
            CameraName = TUCAMVALUEINFO.pText.decode('utf-8') if TUCAMVALUEINFO.pText else "Unknown"
            # Query the width using TUIDI_CURRENT_WIDTH (reports physical sensor pixels)
            TUCAMVALUE_WIDTH = TUCAM_VALUE_INFO(m_infoid.TUIDI_CURRENT_WIDTH.value, 0, 0, 0)
            TUCAM_Dev_GetInfo(self.TUCAMOPEN.hIdxTUCam, pointer(TUCAMVALUE_WIDTH))
            self.SensorWidth = TUCAMVALUE_WIDTH.nValue
            self.__logger.info(f"Sensor width (physical): {self.SensorWidth}")
            # Query the height using TUIDI_CURRENT_HEIGHT (reports physical sensor pixels)
            TUCAMVALUE_HEIGHT = TUCAM_VALUE_INFO(m_infoid.TUIDI_CURRENT_HEIGHT.value, 0, 0, 0)
            TUCAM_Dev_GetInfo(self.TUCAMOPEN.hIdxTUCam, pointer(TUCAMVALUE_HEIGHT))
            self.SensorHeight = TUCAMVALUE_HEIGHT.nValue
            self.__logger.info(f"Sensor height (physical): {self.SensorHeight}")

            # TUIDI_CURRENT_WIDTH/HEIGHT report the physical sensor size, not the
            # output frame size.  If the camera has hardware binning active the
            # delivered frames will be smaller.  Query the BIN attribute to get
            # the actual output dimensions and correct the reported shape.
            try:
                bin_attr = TUCAM_BIN_ATTR()
                ret = TUCAM_Cap_GetBIN(self.camera_handle, pointer(bin_attr))
                self.__logger.info(
                    f"BIN attr: enable={bin_attr.bEnable}, mode={bin_attr.nMode}, "
                    f"w={bin_attr.nWidth}, h={bin_attr.nHeight} (ret={ret})"
                )
                if self._ok(ret) and bin_attr.bEnable and bin_attr.nWidth > 0 and bin_attr.nHeight > 0:
                    self.SensorWidth = bin_attr.nWidth
                    self.SensorHeight = bin_attr.nHeight
                    self.__logger.info(
                        f"Sensor dimensions adjusted for active binning (mode={bin_attr.nMode}): "
                        f"{self.SensorWidth}x{self.SensorHeight}"
                    )
            except Exception as be:
                self.__logger.debug(f"Could not query BIN attr: {be}")

        except Exception as e:
            self.__logger.warning(f"Sensor info fallback: {e}")
            self.SensorWidth = 1500
            self.SensorHeight = 1500
        if False and CameraName == "Libra 16":
            self.SensorWidth = 1500
            self.SensorHeight = 1500
            self.__logger.debug("Libra 16 detected, overriding sensor dimensions to 1500x1500")
        self.shape = (self.SensorHeight, self.SensorWidth)

    def openPropertiesGUI(self):
        """Open camera properties GUI (placeholder)."""
        self.__logger.info("Properties GUI not implemented for Tucsen camera")

    def setPropertyValue(self, property_name, property_value):
        """Unified setter used by TucsenCamManager."""
        try:
            key = str(property_name).strip().lower().replace(" ", "_")
            if key in ("exposure", "exposure_time"):
                self.set_exposure_time(float(property_value))
                return self.exposure_time
            elif key == "gain":
                self.set_gain(float(property_value))
                return self.gain
            elif key == "blacklevel":
                self.set_blacklevel(float(property_value))
                return self.blacklevel
            elif key == "binning":
                self.setBinning(int(property_value))
                return self.binning
            elif key == "frame_rate":
                self.frame_rate = float(property_value)
                return self.frame_rate
            elif key in ("trigger_source", "trigger"):
                self.setTriggerSource(str(property_value))
                return self.trigger_source
            elif key in ("image_width", "width"):
                # read-only; return current
                return int(self.SensorWidth)
            elif key in ("image_height", "height"):
                # read-only; return current
                return int(self.SensorHeight)
            else:
                self.__logger.warning(f"Unknown property '{property_name}'")
                return self.getPropertyValue(property_name)
        except Exception as e:
            self.__logger.error(f"setPropertyValue('{property_name}', {property_value}) failed: {e}")
            return None


    def getPropertyValue(self, property_name):
        """Unified getter used by TucsenCamManager."""
        try:
            key = str(property_name).strip().lower().replace(" ", "_")
            if key in ("exposure", "exposure_time"):
                return self.exposure_time
            elif key == "gain":
                return self.gain
            elif key == "blacklevel":
                return self.blacklevel
            elif key == "binning":
                return self.binning
            elif key == "frame_rate":
                return self.frame_rate
            elif key in ("trigger_source", "trigger"):
                return self.trigger_source
            elif key in ("image_width", "width"):
                return int(self.SensorWidth)
            elif key in ("image_height", "height"):
                return int(self.SensorHeight)
            elif key == "model":
                return self.model
            elif key in ("isrgb",):
                return bool(self.isRGB)
            else:
                self.__logger.warning(f"Unknown property '{property_name}'")
                return None
        except Exception as e:
            self.__logger.error(f"getPropertyValue('{property_name}') failed: {e}")
            return None

    # -------- Live control (callback-based) ---------------------------------------
    def start_live(self):
        """Start streaming using callback approach - no threading needed"""
        if self.is_streaming:
            return

        self.__logger.info("Starting Tucsen callback-based streaming...")
        self.flushBuffer()
        self._last_index = None   # the camera counts from the start of the stream

        try:
            # Configure trigger mode for continuous capture
            m_tgr = TUCAM_TRIGGER_ATTR()
            try:
                TUCAM_Cap_GetTrigger(self.camera_handle, pointer(m_tgr))
                m_tgr.nTgrMode = TUCAM_CAPTURE_MODES.TUCCM_SEQUENCE.value
                frame_bytes = max(1, self.SensorWidth * self.SensorHeight * 2)
                m_tgr.nBufFrames = 10 if self.frame_tap is None \
                    else int(min(1000, max(10, 256 * 2**20 // frame_bytes)))
                TUCAM_Cap_SetTrigger(self.camera_handle, m_tgr)
            except Exception as e:
                self.__logger.warning(f"Could not set trigger mode: {e}")

            # Allocate buffer
            m_frame = TUCAM_FRAME()
            m_frformat = TUFRM_FORMATS
            m_capmode = TUCAM_CAPTURE_MODES

            m_frame.pBuffer = 0
            m_frame.ucFormatGet = m_frformat.TUFRM_FMT_USUAl.value
            m_frame.uiRsdSize = 1

            ret = TUCAM_Buf_Alloc(self.camera_handle, pointer(m_frame))
            if ret != TUCAMRET.TUCAMRET_SUCCESS:
                raise Exception(f"Buffer allocation failed: {ret}")

            self.__logger.info("Buffer allocated successfully")

            # After allocation the SDK fills in the true output dimensions.
            # Use them to correct SensorWidth/SensorHeight which may have been
            # read from TUIDI_CURRENT_WIDTH/HEIGHT (physical sensor pixels) and
            # therefore don't account for any internal scaling/binning.
            if m_frame.usWidth > 0 and m_frame.usHeight > 0:
                if self.SensorWidth != m_frame.usWidth or self.SensorHeight != m_frame.usHeight:
                    self.__logger.info(
                        f"Correcting sensor dimensions from allocated frame: "
                        f"{m_frame.usWidth}x{m_frame.usHeight} "
                        f"(was {self.SensorWidth}x{self.SensorHeight})"
                    )
                    self.SensorWidth = int(m_frame.usWidth)
                    self.SensorHeight = int(m_frame.usHeight)
                    self.shape = (self.SensorHeight, self.SensorWidth)

            # Start capture
            ret = TUCAM_Cap_Start(self.camera_handle, m_capmode.TUCCM_SEQUENCE.value)
            if ret != TUCAMRET.TUCAMRET_SUCCESS:
                raise Exception(f"Capture start failed: {ret}")

            self.__logger.info("Capture started successfully")
            self.is_streaming = True
            self.__logger.info("Tucsen callback-based streaming started")

        except Exception as e:
            self.__logger.error(f"Failed to start streaming: {e}")
            self.is_streaming = False
            raise

    def stop_live(self):
        """Stop streaming"""
        if not self.is_streaming:
            return

        self.__logger.info("Stopping Tucsen streaming...")

        try:
            # Stop capture and release buffer
            try:
                TUCAM_Buf_AbortWait(self.camera_handle)
            except Exception:
                pass
            try:
                TUCAM_Cap_Stop(self.camera_handle)
            except Exception:
                pass
            try:
                TUCAM_Buf_Release(self.camera_handle)
            except Exception:
                pass

            self.is_streaming = False
            self.__logger.info("Tucsen streaming stopped")

        except Exception as e:
            self.__logger.error(f"Error stopping streaming: {e}")

    suspend_live = stop_live

    def prepare_live(self):
        """Prepare for streaming (no-op for callback approach)"""
        pass



    # -------- Frame conversion ----------------------------------------------
    def _convert_frame_to_numpy(self, frame: "TUCAM_FRAME") -> Optional[np.ndarray]:
        try:
            if frame.uiImgSize == 0 or frame.pBuffer == 0:
                return None
            buf = create_string_buffer(frame.uiImgSize)
            pointer_data = c_void_p(frame.pBuffer + frame.usHeader)
            memmove(buf, pointer_data, frame.uiImgSize)
            data = bytes(buf)
            if frame.ucElemBytes == 1:
                dtype = np.uint8
            elif frame.ucElemBytes == 2:
                dtype = np.uint16
            else:
                self.__logger.warning(f"Unsupported elem size: {frame.ucElemBytes}")
                return None
            arr = np.frombuffer(data, dtype=dtype)
            if frame.ucChannels == 1:
                arr = arr.reshape((int(frame.usHeight), int(frame.usWidth)))
            elif frame.ucChannels == 3:
                arr = arr.reshape((int(frame.usHeight), int(frame.usWidth), 3))
            else:
                self.__logger.warning(f"Unsupported channels: {frame.ucChannels}")
                return None
            return arr
        except Exception as e:
            self.__logger.error(f"Convert frame failed: {e}")
            return None

    # -------- Parameters & properties ---------------------------------------
    def get_camera_parameters(self):
        return {
            "model": self.model,
            "isRGB": self.isRGB,
            "width": self.SensorWidth,
            "height": self.SensorHeight,
            "exposure_time": self.exposure_time,
            "gain": self.gain,
            "blacklevel": self.blacklevel,
            "binning": self.binning,
        }

    def _property_limits(self, prop):
        """(min, max) the camera accepts for a TUCAM_IDPROP, (None, None) when it does not say."""
        try:
            attr = TUCAM_PROP_ATTR()
            attr.idProp = prop.value
            attr.nIdxChn = 0
            ret = TUCAM_Prop_GetAttr(self.camera_handle, pointer(attr))
            if self._ok(ret) and attr.dbValMax > attr.dbValMin:
                return float(attr.dbValMin), float(attr.dbValMax)
        except Exception as e:
            self.__logger.debug(f"No limits for {prop}: {e}")
        return None, None

    def _clamp(self, value, prop):
        """The SDK clamps silently; do it here so that the reported value is the real one."""
        low, high = self._property_limits(prop)
        return value if low is None else min(max(float(value), low), high)

    def get_gain(self):
        """(gain, min, max). The gain is a mode number, 0 to 3 on the Libra 16, not a factor."""
        return (self.gain, *self._property_limits(TUCAM_IDPROP.TUIDP_GLOBALGAIN))

    def get_blacklevel(self):
        """(black level, min, max); one step adds about 50 counts on the Libra 16."""
        return (self.blacklevel, *self._property_limits(TUCAM_IDPROP.TUIDP_BLACKLEVEL))

    def get_exposuretime(self):
        try:
            return (self.exposure_time, 0.1, 10000.0)
        except Exception as e:
            self.__logger.error(f"Failed to get exposure time: {e}")
            return (None, None, None)

    def set_exposure_time(self, exposure_time):
        try:
            self.exposure_time = exposure_time
            exposure_ms = float(exposure_time)
            ret = TUCAM_Prop_SetValue(self.camera_handle, TUCAM_IDPROP.TUIDP_EXPOSURETM.value, c_double(exposure_ms), 0)
            if not self._ok(ret):
                self.__logger.warning(f"Set exposure returned {ret}")
        except Exception as e:
            self.__logger.error(f"Failed to set exposure time: {e}")

    def set_gain(self, gain):
        try:
            gain = self._clamp(gain, TUCAM_IDPROP.TUIDP_GLOBALGAIN)
            self.gain = gain
            ret = TUCAM_Prop_SetValue(self.camera_handle, TUCAM_IDPROP.TUIDP_GLOBALGAIN.value, c_double(float(gain)), 0)
            if not self._ok(ret):
                self.__logger.warning(f"Set gain returned {ret}")
        except Exception as e:
            self.__logger.error(f"Failed to set gain: {e}")

    def set_blacklevel(self, blacklevel):
        try:
            blacklevel = self._clamp(blacklevel, TUCAM_IDPROP.TUIDP_BLACKLEVEL)
            self.blacklevel = blacklevel
            ret = TUCAM_Prop_SetValue(self.camera_handle, TUCAM_IDPROP.TUIDP_BLACKLEVEL.value, c_double(float(blacklevel)), 0)
            if not self._ok(ret):
                self.__logger.warning(f"Set blacklevel returned {ret}")
        except Exception as e:
            self.__logger.error(f"Failed to set blacklevel: {e}")

    def setBinning(self, binning=1):
        """Toggle the Libra between its 'RESOLUTION' (full pixel count) and
        'SENSITIVE' (hardware 2x2-combined pixels, half width/height) readout
        modes via the TUIDC_RESOLUTION capability.

        TUIDC_RESOLUTION == 0 -> RESOLUTION mode (full sensor pixels)
        TUIDC_RESOLUTION == 1 -> SENSITIVE mode (binned, half width/height)
        """
        try:
            self.binning = binning
            resolution_value = 0 if binning <= 1 else 1

            capa = TUCAM_CAPA_ATTR()
            capa.idCapa = TUCAM_IDCAPA.TUIDC_RESOLUTION.value
            TUCAM_Capa_GetAttr(self.camera_handle, pointer(capa))
            ret = TUCAM_Capa_SetValue(self.camera_handle, capa.idCapa, resolution_value)
            if not self._ok(ret):
                self.__logger.warning(
                    f"TUCAM_Capa_SetValue(TUIDC_RESOLUTION, {resolution_value}) returned {ret} for binning={binning}"
                )
            else:
                mode_name = "SENSITIVE (binned)" if resolution_value else "RESOLUTION (full)"
                self.__logger.info(f"Resolution mode set to {mode_name} for binning={binning}")
                # Re-query sensor dimensions to reflect the new output size
                self._get_sensor_info()
                self._read_frame_size()

        except Exception as e:
            self.__logger.error(f"Failed to set binning: {e}")

    def _read_frame_size(self):
        """Take the frame size from a buffer the SDK allocates (call while not streaming):
        TUIDI_CURRENT_WIDTH still reports the size before the readout mode changed."""
        frame = TUCAM_FRAME()
        frame.pBuffer = 0
        frame.ucFormatGet = TUFRM_FORMATS.TUFRM_FMT_USUAl.value
        frame.uiRsdSize = 1
        if not self._ok(TUCAM_Buf_Alloc(self.camera_handle, pointer(frame))):
            return
        if frame.usWidth > 0 and frame.usHeight > 0:
            self.SensorWidth, self.SensorHeight = int(frame.usWidth), int(frame.usHeight)
            self.shape = (self.SensorHeight, self.SensorWidth)
        TUCAM_Buf_Release(self.camera_handle)

    def setROI(self, hpos, vpos, hsize, vsize, enable=True):
        """Read out only this part of the sensor (px); fewer rows read out faster.

        Call while not streaming. Sizes and offsets are rounded down to multiples
        of 8. ``enable=False`` switches the ROI off (the size is then the full
        sensor's). Returns (hpos, vpos, hsize, vsize) as the camera reports them.
        Tried on a Libra 16: 512 x 512 runs at 94 fps (10 ms exposure), 3000 x 3000 at 11.
        """
        if enable:
            hpos, vpos, hsize, vsize = (int(v) // 8 * 8 for v in (hpos, vpos, hsize, vsize))
        roi = TUCAM_ROI_ATTR()
        roi.bEnable = int(enable)
        roi.nHOffset, roi.nVOffset, roi.nWidth, roi.nHeight = hpos, vpos, hsize, vsize
        ret = TUCAM_Cap_SetROI(self.camera_handle, roi)
        if not self._ok(ret):
            raise RuntimeError(f"TUCAM_Cap_SetROI({hpos}, {vpos}, {hsize}, {vsize}) failed: {ret}")
        TUCAM_Cap_GetROI(self.camera_handle, pointer(roi))
        if roi.bEnable:
            hpos, vpos, hsize, vsize = roi.nHOffset, roi.nVOffset, roi.nWidth, roi.nHeight
        self.SensorWidth, self.SensorHeight = int(hsize), int(vsize)
        self.shape = (self.SensorHeight, self.SensorWidth)
        return hpos, vpos, hsize, vsize

    # -------- Buffer & retrieval --------------------------------------------
    def setFrameTap(self, tap):
        """Hand every frame to ``tap(frame, frame_number, timestamp)``; None ends it.

        Runs on the SDK's delivery thread with an array of its own: queue it and
        return. Call while not streaming: start_live sizes the SDK queue.
        """
        self.frame_tap = tap

    def getLast(self, returnFrameNumber: bool = False, timeout: float = 1.0, auto_trigger: bool = True):
        t0 = time.time()
        while not self.frame_buffer:
            if time.time() - t0 > timeout:
                return (None, None) if returnFrameNumber else None
            time.sleep(0.001)
        frame = self.frame_buffer[-1] if self.frame_buffer else None
        frame_id = self.frameid_buffer[-1] if self.frameid_buffer else -1
        return (frame, frame_id) if returnFrameNumber else frame

    def flushBuffer(self):
        self.frameid_buffer.clear()
        self.frame_buffer.clear()

    def getLastChunk(self):
        frames = list(self.frame_buffer)
        ids = list(self.frameid_buffer)
        self.flushBuffer()
        self.lastFrameFromBuffer = frames[-1] if frames else None
        return frames, ids

    # -------- Triggering -----------------------------------------------------
    def getTriggerTypes(self) -> List[str]:
        return ["Continuous", "Software Trigger", "External Trigger"]

    def getTriggerSource(self) -> str:
        return self.trigger_source

    def setTriggerSource(self, trigger_source):
        try:
            self.trigger_source = trigger_source
            ts = trigger_source.strip().lower()
            if ts in ("continuous", "continous", "free run"):
                val = 0
            elif ts in ("software", "software trigger"):
                val = 1
            elif ts in ("external", "external trigger"):
                val = 2
            else:
                val = 0
            try:
                TUCAM_Capa_SetValue(self.camera_handle, TUCAM_IDCAPA.TUIDC_TRIGGERMODES.value, val)
            except Exception:
                pass
        except Exception as e:
            self.__logger.error(f"Failed to set trigger source: {e}")

    def send_trigger(self):
        try:
            ret = TUCAM_Cap_DoSoftwareTrigger(self.camera_handle)
            return self._ok(ret)
        except Exception as e:
            self.__logger.error(f"Failed to send trigger: {e}")
            return False

    # -------- Close ----------------------------------------------------------
    def close(self):
        try:
            if self.is_streaming:
                self.stop_live()
            if TUCSEN_PLATFORM == "linux":
                self._close_camera_linux()
            elif TUCSEN_PLATFORM == "windows":
                self._close_camera_windows()
        except Exception as e:
            self.__logger.error(f"Failed to close camera: {e}")

    def _close_camera_linux(self):
        if self.camera_handle:
            ret = TUCAM_Dev_Close(self.camera_handle)
            if not self._ok(ret):
                self.__logger.warning(f"Dev_Close returned {ret}")
        try:
            TUCAM_Api_Uninit()
        except Exception:
            pass
        self.is_connected = False
        self.__logger.info("Camera closed (Linux)")

    def _close_camera_windows(self):
        try:
            try:
                TUCAM_Buf_AbortWait(self.camera_handle)
            except Exception:
                pass
            try:
                TUCAM_Cap_Stop(self.camera_handle)
            except Exception:
                pass
            try:
                if self._m_frame is not None:
                    TUCAM_Buf_Release(self.camera_handle)
            except Exception:
                pass
            if self.camera_handle and self.camera_handle != 0:
                try:
                    ret = TUCAM_Dev_Close(self.camera_handle)
                    if not self._ok(ret):
                        self.__logger.warning(f"Dev_Close returned {ret}")
                except Exception as e:
                    self.__logger.warning(f"Error closing device: {e}")
            time.sleep(0.1)
            try:
                TUCAM_Api_Uninit()
            except Exception:
                pass
        finally:
            self.camera_handle = None
            self.is_connected = False
            self.__logger.info("Camera closed (Windows)")

    # Context manager
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

