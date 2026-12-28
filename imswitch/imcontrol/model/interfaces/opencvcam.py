# image processing libraries
import os
import numpy as np
import time
import cv2
from imswitch.imcommon.model import initLogger
from threading import Thread

import collections

# picture settings sent to the camera when set and again at every (re)open, in this order
_SETTINGS = ("exposure_mode", "exposure", "gain", "awb_mode", "white_balance_temperature")


class CameraOpenCV:
    def __init__(self, cameraindex=0, isRGB=False, isAutoParameters=True, flipImage=(False, False),
                 devicePath=None, captureSize=None, fourcc="MJPG", controls=None):
        """``devicePath`` (e.g. /dev/v4l/by-id/usb-...-video-index0) names the camera for
        good: only that one is opened, never another in its place. Without it
        ``cameraindex`` counts the /dev/video* nodes, which shift when other video devices
        come and go. ``captureSize`` (width, height) is asked for after the ``fourcc``.
        ``controls``: V4L2 controls by the names v4l2-ctl prints (power_line_frequency,
        sharpness, ...), set at every open after the picture settings."""
        super().__init__()
        # we are aiming to interface with webcams or arducams
        self.__logger = initLogger(self, tryInheritParent=False)

        # many to be purged
        self.model = "CameraOpenCV"

        # flip control: (flipY, flipX)
        self.flipImage = flipImage

        self.frame = None

        # which camera, in which format
        self.devicePath = devicePath or None
        self.captureSize = (int(captureSize[0]), int(captureSize[1])) if captureSize else None
        self.fourcc = str(fourcc or "MJPG").upper()
        self.device = None          # the node that is open (Linux)
        self._v4l2 = None
        self.controls = dict(controls or {})
        self._sent = []             # settings set so far: sent again at a reopen

        # camera parameters
        self.blacklevel = 0
        self.exposure_time = 10
        self.analog_gain = 0
        self.awb_auto = True
        self.wb_temperature = 4600
        self.pixel_format = "Mono8"

        self.frame_id_last = 0

        self.PreviewWidthRatio = 4
        self.PreviewHeightRatio = 4

        self.SensorWidth = 1000
        self.SensorHeight = 1000

        # reserve some space for the framebuffer
        self.NBuffer = 1
        self.frame_buffer = collections.deque(maxlen=self.NBuffer)

        #%% starting the camera => self.camera  will be created
        self.cameraindex = cameraindex
        self.camera = None
        self.isRGB = isRGB
        self.isAutoParameters = isAutoParameters
        self.openCamera(self.cameraindex, self.SensorWidth, self.SensorHeight, self.isRGB)


    def start_live(self):
        # check if camera is open
        if not self.camera_is_open:
            self.camera_is_open = True
            self.openCamera(self.cameraindex, self.SensorWidth, self.SensorHeight, self.isRGB)

    def stop_live(self):
        pass
        #self.camera.release()
        #self.camera_is_open = False

    def suspend_live(self):
        pass
        #self.camera.release()
        #self.camera_is_open = False

    def prepare_live(self):
        pass

    def close(self):
        """Close camera and cleanup resources properly."""
        self.__logger.info("Closing camera...")
        self.camera_is_open = False

        # Wait for frame grabber thread to finish
        if hasattr(self, 'frameGrabberThread') and self.frameGrabberThread is not None:
            if self.frameGrabberThread.is_alive():
                self.__logger.debug("Waiting for frame grabber thread to exit...")
                self.frameGrabberThread.join(timeout=2.0)
                if self.frameGrabberThread.is_alive():
                    self.__logger.warning("Frame grabber thread did not exit cleanly")

        # Release camera
        if self.camera is not None:
            try:
                self.camera.release()
                self.__logger.debug("Camera released")
            except Exception as e:
                self.__logger.error(f"Error releasing camera: {e}")
            finally:
                self.camera = None

        self.__logger.info("Camera closed")

    def _isV4L2(self):
        try:
            return self.camera is not None and self.camera.getBackendName() == "V4L2"
        except Exception:
            return False

    def _v4l2Controls(self):
        """The V4L2 controls of the open node (Linux), else None."""
        if self.device is None:
            return None
        if self._v4l2 is None or self._v4l2.device != self.device:
            from .v4l2_controls import V4L2Controls
            self._v4l2 = V4L2Controls(self.device)
        return self._v4l2 if self._v4l2.controls() else None

    def controlInfo(self, name):
        """{min, max, step, default, value, ...} of a V4L2 control, or None."""
        v4l2 = self._v4l2Controls()
        return None if v4l2 is None else v4l2.controls().get(name)

    def _setControl(self, name, value):
        """One V4L2 control: True when the camera took it. A camera without the control,
        or not on V4L2, gives False; a refusal is logged."""
        v4l2 = self._v4l2Controls()
        if v4l2 is None or not v4l2.has(name):
            return False
        try:
            v4l2.set(name, value)
            return True
        except (OSError, KeyError) as e:
            self.__logger.warning(f"Could not set {name} = {value}: {e}")
            return False

    def _put(self, control, value, prop, propValue=None):
        """The V4L2 control where the node can be reached (Linux; a camera without the
        control keeps its own setting), else OpenCV's property ``prop``."""
        if self._v4l2Controls() is not None:
            if self._v4l2.has(control):
                self._setControl(control, value)
        else:
            self.camera.set(prop, value if propValue is None else propValue)

    def _send(self, name):
        """Send one picture setting to the camera (and remember it for a reopen)."""
        if name not in self._sent:
            self._sent.append(name)
        if self.camera is None:
            return
        try:
            if name == "exposure_mode":
                # V4L2 auto_exposure: 3 = aperture priority (auto), 1 = manual; other backends
                # have no common switch
                if self._v4l2Controls() is not None or self._isV4L2():
                    self._put("auto_exposure", 3 if self.isAutoParameters else 1, cv2.CAP_PROP_AUTO_EXPOSURE)
            elif name == "exposure" and not self.isAutoParameters:
                # ms; V4L2 counts exposure_time_absolute in 100 µs
                self._put("exposure_time_absolute", self.exposure_time * 10, cv2.CAP_PROP_EXPOSURE,
                          self.exposure_time * 10 if self._isV4L2() else self.exposure_time)
            elif name == "gain" and not self.isAutoParameters:
                self._put("gain", self.analog_gain, cv2.CAP_PROP_GAIN)
            elif name == "awb_mode":
                self._put("white_balance_automatic", int(self.awb_auto), cv2.CAP_PROP_AUTO_WB)
            elif name == "white_balance_temperature" and not self.awb_auto:
                self._put("white_balance_temperature", self.wb_temperature, cv2.CAP_PROP_WB_TEMPERATURE)
        except Exception as e:
            self.__logger.error(f"Could not set {name}: {e}")

    def _sendAll(self):
        """At every open: the picture settings set so far, then the V4L2 controls."""
        for name in _SETTINGS:
            if name in self._sent:
                self._send(name)
        for name, value in self.controls.items():
            if not self._setControl(name, value):
                self.__logger.warning(f"V4L2 control {name} = {value} not applied")

    def set_exposure_mode(self, mode):
        """'auto' or 'manual'; manual applies the stored exposure and gain."""
        self.isAutoParameters = str(mode).lower() != "manual"
        self._send("exposure_mode")
        if not self.isAutoParameters:
            self._send("exposure")
            if "gain" in self._sent:
                self._send("gain")

    def set_exposure_time(self, exposure_time):
        self.exposure_time = float(exposure_time)      # kept in auto mode, applied when switched to manual
        self._send("exposure")

    def set_analog_gain(self, analog_gain):
        self.analog_gain = float(analog_gain)          # kept in auto mode, applied when switched to manual
        self._send("gain")

    def set_awb_mode(self, mode):
        """White balance 'auto' or 'manual' (manual: the stored colour temperature)."""
        self.awb_auto = str(mode).lower() != "manual"
        self._send("awb_mode")
        if not self.awb_auto:
            self._send("white_balance_temperature")

    def set_wb_temperature(self, kelvin):
        self.wb_temperature = int(round(float(kelvin)))  # kept in auto mode, applied when switched to manual
        self._send("white_balance_temperature")

    def set_blacklevel(self,blacklevel):
        self.blacklevel = blacklevel
        self.__logger.debug("Black level is not supported by the opencv backend")

    def set_pixel_format(self,format):
        self.pixel_format = format
        self.__logger.debug("Pixel format is not supported by the opencv backend")

    def setFlipImage(self, flipY: bool, flipX: bool):
        """Set flip settings applied to every captured frame."""
        self.flipImage = (flipY, flipX)

    def getLast(self, is_resize=True, returnFrameNumber=False):
        # get frame and save
        #TODO: Napari only displays 8Bit?
        if returnFrameNumber:
            return self.frame, self.frame_id_last
        return self.frame

    def getLastChunk(self):
        chunk = np.array(self.frame_buffer)
        #frameids = self.frame_buffer[1]
        self.__logger.debug("Buffer: "+str(len(self.frame_buffer))+"  "+str(chunk.shape))
        self.frame_buffer.clear()
        return chunk

    def setROI(self, hpos, vpos, hsize, vsize):
        pass

    def setPropertyValue(self, property_name, property_value):
        # Check if the property exists.
        if property_name == "gain":
            self.set_analog_gain(property_value)
        elif property_name == "exposure":
            self.set_exposure_time(property_value)
        elif property_name == "exposure_mode":
            self.set_exposure_mode(property_value)
        elif property_name == "awb_mode":
            self.set_awb_mode(property_value)
        elif property_name == "white_balance_temperature":
            self.set_wb_temperature(property_value)
        elif property_name == "blacklevel":
            self.set_blacklevel(property_value)
        elif property_name == "pixel_format":
            self.stop_live()
            self.set_pixel_format(property_value)
            self.start_live()
        else:
            self.__logger.warning(f'Property {property_name} does not exist')
            return False
        return property_value

    def getPropertyValue(self, property_name):
        # Check if the property exists. The attribute names have to match the
        # ones set in __init__/the setters, otherwise every read raises.
        if property_name == "gain":
            property_value = self.analog_gain
        elif property_name == "exposure":
            property_value = self.exposure_time
        elif property_name == "exposure_mode":
            property_value = "auto" if self.isAutoParameters else "manual"
        elif property_name == "awb_mode":
            property_value = "auto" if self.awb_auto else "manual"
        elif property_name == "white_balance_temperature":
            property_value = self.wb_temperature
        elif property_name == "blacklevel":
            property_value = self.blacklevel
        elif property_name == "image_width":
            property_value = self.SensorWidth
        elif property_name == "image_height":
            property_value = self.SensorHeight
        elif property_name == "pixel_format":
            property_value = self.pixel_format
        else:
            self.__logger.warning(f'Property {property_name} does not exist')
            return False
        return property_value

    def openPropertiesGUI(self):
        pass

    def isCameraHealthy(self):
        """
        Check if camera is healthy and responding.
        
        Returns:
            bool: True if camera is open and frame grabber is running
        """
        if not self.camera_is_open:
            return False

        if self.camera is None or not self.camera.isOpened():
            return False

        if not hasattr(self, 'frameGrabberThread') or self.frameGrabberThread is None:
            return False

        if not self.frameGrabberThread.is_alive():
            self.__logger.warning("Frame grabber thread is not alive")
            return False

        return True

    def listAvailableUSBCameras(self):
        '''list available cameras that can be used through openCVs VideoCapture'''
        # list available cameras
        from sys import platform
        if platform == "linux" or platform == "linux2":
            import glob
            cameras = glob.glob('/dev/video*')
            cameras = [int(c.split('/')[-1].replace('video', '')) for c in cameras]
            self.__logger.debug("Available cameras: "+str(cameras))
        else:
            cameras = []
            for i in range(10):
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    cameras.append(i)
                    cap.release()

        return cameras
        # check if camera is open


    def openCamera(self, cameraindex, width, height, isRGB):
        """
        Automatically match the user-chosen 'cameraindex' to the discovered /dev/video entries on Linux.
        On other platforms, just use cameraindex as provided.
        Implements robust opening with retries and proper V4L2 buffer configuration.
        """
        from sys import platform
        if self.camera is not None:
            self.camera.release()
            time.sleep(0.5)  # Allow time for release

        max_retries = 3
        retry_delay = 1.0

        for attempt in range(max_retries):
            try:
                if platform == "linux" or platform == "linux2":
                    if self.devicePath:
                        # the camera's own name: if it is missing, open no other camera instead
                        if not os.path.exists(self.devicePath):
                            raise RuntimeError(f"No camera at {self.devicePath}")
                        dev_path = self.devicePath
                    else:
                        # Map the requested cameraindex to an actual /dev/video device
                        available_cameras = sorted(self.listAvailableUSBCameras())
                        if isinstance(cameraindex, int):
                            # If out of range, fallback to the last device or device 0
                            if 0 <= cameraindex < len(available_cameras):
                                dev_path = f"/dev/video{available_cameras[cameraindex]}"
                            else:
                                dev_path = f"/dev/video{available_cameras[-1]}" if available_cameras else "/dev/video0"
                        else:
                            # Assume the user gave a direct string path like "/dev/video2"
                            dev_path = str(cameraindex)

                    self.__logger.debug(f"Attempt {attempt + 1}/{max_retries}: Opening Linux device: {dev_path}")

                    # Try multiple capture methods for UVC cameras: V4L2 with the configured
                    # format (MJPG by default), then the other one of MJPG and YUYV
                    camera_opened = False
                    for fourcc in dict.fromkeys((self.fourcc, "MJPG", "YUYV")):
                        try:
                            self.camera = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
                            if self.camera.isOpened():
                                self._setFormat(fourcc)
                                # Test if we can actually read a frame
                                ret, test_frame = self.camera.read()
                                if ret and test_frame is not None:
                                    self.__logger.debug(f"Successfully opened with V4L2+{fourcc}")
                                    camera_opened = True
                                    break
                                self.__logger.warning(f"V4L2+{fourcc} opened but cannot read frames")
                                self.camera.release()
                        except Exception as e:
                            self.__logger.debug(f"V4L2+{fourcc} failed: {e}")
                            if self.camera is not None:
                                self.camera.release()

                    # Method 3: Default OpenCV (no specific backend)
                    if not camera_opened:
                        try:
                            self.camera = cv2.VideoCapture(dev_path if self.devicePath else cameraindex)
                            if self.camera.isOpened():
                                ret, test_frame = self.camera.read()
                                if ret and test_frame is not None:
                                    self.__logger.debug("Successfully opened with default backend")
                                    camera_opened = True
                                else:
                                    self.__logger.warning("Default backend opened but cannot read frames")
                                    self.camera.release()
                        except Exception as e:
                            self.__logger.debug(f"Default backend failed: {e}")
                            if self.camera is not None:
                                self.camera.release()

                    if not camera_opened:
                        raise RuntimeError(f"Failed to open camera at {dev_path} - tried V4L2+MJPG, V4L2+YUYV, and default backend")

                    # Configure V4L2 buffer to reduce timeout issues
                    # Set buffer size to minimum to reduce latency and timeout issues
                    self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                    # Set timeout for V4L2 (in milliseconds) - not all backends support this
                    try:
                        self.camera.set(cv2.CAP_PROP_TIMEOUT, 5000)  # 5 second timeout
                    except:
                        pass  # Some OpenCV versions don't support this

                    self.device = os.path.realpath(dev_path)

                elif platform == "darwin":
                    # macOS: just use cameraindex directly
                    self.__logger.debug(f"Attempt {attempt + 1}/{max_retries}: Opening macOS camera: {cameraindex}")
                    self.camera = cv2.VideoCapture(cameraindex)
                    self._setFormat(None)
                else:
                    # Windows: use CAP_DSHOW when opening
                    self.__logger.debug(f"Attempt {attempt + 1}/{max_retries}: Opening Windows camera: {cameraindex}")
                    self.camera = cv2.VideoCapture(cameraindex, cv2.CAP_DSHOW)
                    self._setFormat(None)

                if not self.camera.isOpened():
                    raise RuntimeError(f"Camera not opened on attempt {attempt + 1}")

                self.__logger.debug("Camera opened successfully")

                # the picture settings: set before the warm-up frames, so these flush the old ones
                self._v4l2 = None
                self._sendAll()

                # Flush initial frames and verify camera is working
                successful_reads = 0
                max_warmup_attempts = 10

                for i in range(max_warmup_attempts):
                    ret, img = self.camera.read()
                    if ret and img is not None:
                        successful_reads += 1
                        if successful_reads >= 3:  # Need at least 3 successful reads
                            break
                    else:
                        self.__logger.warning(f"Warmup frame {i + 1} failed to read")
                    time.sleep(0.1)  # Small delay between reads

                if successful_reads < 3:
                    raise RuntimeError(f"Camera warmup failed - only {successful_reads} successful reads")

                # Get actual resolution
                actual_height = self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
                actual_width = self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)
                self.__logger.debug(f"Camera resolution: {actual_width}x{actual_height}")

                self.SensorHeight = img.shape[0]
                self.SensorWidth = img.shape[1]
                self.shape = (self.SensorWidth, self.SensorHeight)
                self.frame = self._toFrame(img, isRGB)
                self.camera_is_open = True

                where = f"{self.devicePath} ({self.device})" if self.devicePath else (self.device or cameraindex)
                self.__logger.info(f"Camera opened successfully: {where}, {self.SensorWidth}x{self.SensorHeight} "
                                   f"{self.fourccInUse()}")
                if self.captureSize and self.captureSize != (self.SensorWidth, self.SensorHeight):
                    self.__logger.warning(f"Asked for {self.captureSize[0]}x{self.captureSize[1]}, the camera gives "
                                          f"{self.SensorWidth}x{self.SensorHeight}")

                # Start a thread to continuously grab frames
                self.frameGrabberThread = Thread(target=self.setFrameBuffer, args=(isRGB,))
                self.frameGrabberThread.daemon = True  # Make thread daemon so it exits with main program
                self.frameGrabberThread.start()

                return  # Success - exit retry loop

            except Exception as e:
                self.__logger.error(f"Attempt {attempt + 1}/{max_retries} failed: {e}")

                # Clean up failed attempt
                if self.camera is not None:
                    try:
                        self.camera.release()
                    except:
                        pass
                    self.camera = None

                # If this wasn't the last attempt, wait before retrying
                if attempt < max_retries - 1:
                    self.__logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    # Last attempt failed
                    self.__logger.error(f"Failed to open camera after {max_retries} attempts")
                    self.camera_is_open = False
                    raise RuntimeError(f"Could not open camera after {max_retries} attempts: {e}")

    def _setFormat(self, fourcc):
        """The pixel format first, then the size: a UVC camera offers its sizes per format."""
        if fourcc:
            self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4].ljust(4)))
        if self.captureSize:
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.captureSize[0]))
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.captureSize[1]))

    def fourccInUse(self):
        try:
            code = int(self.camera.get(cv2.CAP_PROP_FOURCC))
            return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or None
        except Exception:
            return None

    def deviceInfo(self):
        """What identifies the camera and its picture, for a calibration to check against:
        device path and node, size, pixel format, the V4L2 controls' values."""
        v4l2 = self._v4l2Controls()
        return {"devicePath": self.devicePath, "device": self.device,
                "size": [self.SensorWidth, self.SensorHeight], "fourcc": self.fourccInUse(),
                "controls": {} if v4l2 is None else
                {k: v["value"] for k, v in v4l2.controls(refresh=True).items()}}

    def _toFrame(self, frame, isRGB):
        """A captured frame as ImSwitch carries it: RGB like the other cameras (OpenCV
        delivers BGR), grey when not ``isRGB``, flipped as calibrated."""
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if isRGB else np.uint8(np.mean(frame, -1))
        if self.flipImage[0]:
            frame = np.flipud(frame)
        if self.flipImage[1]:
            frame = np.fliplr(frame)
        return frame

    def setFrameBuffer(self, isRGB=True):
        """
        Continuously grab frames from camera in background thread.
        Implements robust error handling and recovery for V4L2 timeout issues.
        """
        consecutive_failures = 0
        max_consecutive_failures = 10

        # Give camera time to initialize
        time.sleep(0.5)

        while self.camera_is_open:
            try:
                # For problematic UVC cameras, use read() directly instead of grab()+retrieve()
                # This can help with cameras that report True but return None frames
                ret, frame = self.camera.read()

                if not ret:
                    consecutive_failures += 1
                    self.__logger.warning(f"Failed to read frame - ret=False (attempt {consecutive_failures}/{max_consecutive_failures})")

                    if consecutive_failures >= max_consecutive_failures:
                        self.__logger.error("Too many consecutive frame read failures - stopping capture")
                        self.camera_is_open = False
                        break

                    time.sleep(0.1)  # Brief pause before retry
                    continue

                if frame is None:
                    consecutive_failures += 1
                    self.__logger.warning(f"Failed to read frame - frame is None (attempt {consecutive_failures}/{max_consecutive_failures})")

                    if consecutive_failures >= max_consecutive_failures:
                        self.__logger.error("Too many consecutive None frames - stopping capture")
                        self.camera_is_open = False
                        break

                    time.sleep(0.1)  # Brief pause before retry
                    continue

                # Validate frame has proper dimensions
                if frame.size == 0 or len(frame.shape) < 2:
                    consecutive_failures += 1
                    self.__logger.warning(f"Invalid frame dimensions: {frame.shape} (attempt {consecutive_failures}/{max_consecutive_failures})")

                    if consecutive_failures >= max_consecutive_failures:
                        self.__logger.error("Too many consecutive invalid frames - stopping capture")
                        self.camera_is_open = False
                        break

                    time.sleep(0.1)
                    continue

                # Success - reset failure counter
                consecutive_failures = 0

                # Process frame
                self.frame_id_last += 1
                self.frame = self._toFrame(frame, isRGB)
                self.frame_buffer.append(self.frame)

            except Exception as e:
                consecutive_failures += 1
                self.__logger.error(f"Frame capture exception (attempt {consecutive_failures}/{max_consecutive_failures}): {e}")

                if consecutive_failures >= max_consecutive_failures:
                    self.__logger.error("Too many consecutive exceptions - stopping capture")
                    self.camera_is_open = False
                    break

                time.sleep(0.1)  # Brief pause before retry

        self.__logger.info("Frame grabber thread exiting")
