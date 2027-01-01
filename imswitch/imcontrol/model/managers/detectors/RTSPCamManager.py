import re
import threading

import cv2
import numpy as np

from imswitch.imcommon.model import initLogger
from .DetectorManager import DetectorManager, DetectorNumberParameter


class RTSPCamManager(DetectorManager):
    """ DetectorManager for a network video stream: an IP camera or a smart telescope
    over RTSP, an HTTP MJPEG stream, or anything else OpenCV's FFmpeg backend opens
    (a video file too, which the tests use).

    The stream is read on a thread of its own, so that a frame is the newest one and
    not one from FFmpeg's buffer. A stream that is not there, or that ends, is opened
    again every ``reconnectS``; meanwhile the last frame stays (black before the first
    one) with its frame number, so the live view reports the camera as stalled.

    Manager properties:

    - ``url`` -- e.g. ``rtsp://192.168.1.50:554/ch0/stream0``
    - ``isRGB`` -- colour frames (default true); false gives grey ones
    - ``width``, ``height`` -- the picture size reported until the first frame
      arrives (default 1920 x 1080); after that the stream's own size counts
    - ``cameraEffPixelsize`` -- µm per pixel (default 1)
    - ``timeoutS`` -- give up opening or reading after this time (default 5)
    - ``reconnectS`` -- pause before the stream is opened again (default 2)

    RTSP runs over TCP, OpenCV's default. For UDP or a shorter delay set the
    environment variable ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` before ImSwitch starts,
    e.g. ``rtsp_transport;udp`` or ``fflags;nobuffer|flags;low_delay``.

    Exposure and gain belong to the device behind the stream and cannot be set here.
    """

    def __init__(self, detectorInfo, name, **_lowLevelManagers):
        self.__logger = initLogger(self, instanceName=name)
        props = detectorInfo.managerProperties
        self._url = props['url']
        self._shownUrl = re.sub(r'//[^/@]*@', '//', self._url)   # no password in the log
        self._colour = bool(props.setdefault('isRGB', True))     # the base class reads it too
        self._timeoutMs = int(1000 * props.get('timeoutS', 5))
        self._reconnectS = float(props.get('reconnectS', 2))
        size = (int(props.get('width', 1920)), int(props.get('height', 1080)))

        self._lock = threading.Lock()
        self._frame = np.zeros((size[1], size[0], 3) if self._colour else size[::-1], np.uint8)
        self._frameNumber = 0
        self._connected = False
        self._running = True   # LiveViewController reads it; the reader runs from the start
        self._stop = threading.Event()

        parameters = {
            'image_width': DetectorNumberParameter(group='Misc', value=size[0],
                                                   valueUnits='px', editable=False),
            'image_height': DetectorNumberParameter(group='Misc', value=size[1],
                                                    valueUnits='px', editable=False),
            'Camera pixel size': DetectorNumberParameter(
                group='Miscellaneous', value=props.get('cameraEffPixelsize', 1),
                valueUnits='µm', editable=True),
        }
        super().__init__(detectorInfo, name, fullShape=size, supportedBinnings=[1],
                         model='RTSP', parameters=parameters, croppable=False)

        # ponytail: decodes all the time, also when nobody looks. Read only between
        # startAcquisition and stopAcquisition if a Pi needs that CPU; a snap then has to
        # start the stream first.
        self._thread = threading.Thread(target=self._read, daemon=True, name=f'RTSP-{name}')
        self._thread.start()

    def _read(self):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._timeoutMs,
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._timeoutMs]
        failed = False
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, params)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                self.__logger.info(f'Stream {self._shownUrl} is running')
                failed = False
            elif not failed:   # once per outage, not every reconnectS
                self.__logger.warning(f'No stream at {self._shownUrl}; trying again '
                                      f'every {self._reconnectS:g} s')
                failed = True
            self._connected = ok
            while ok and not self._stop.is_set():
                self._store(frame)
                ok, frame = cap.read()
            cap.release()
            self._connected = False
            self._stop.wait(self._reconnectS)

    def _store(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB if self._colour else cv2.COLOR_BGR2GRAY)
        size = (frame.shape[1], frame.shape[0])
        with self._lock:
            self._frame = frame
            self._frameNumber += 1
        if size != self._shape:
            self._shape = size
            self._setFullShape(size)
            self.parameters['image_width'].value, self.parameters['image_height'].value = size

    def getLatestFrame(self, is_save=False, returnFrameNumber=False):
        with self._lock:   # the reader replaces the array, it never writes into it
            return (self._frame, self._frameNumber) if returnFrameNumber else self._frame

    def getChunk(self):
        return np.expand_dims(self.getLatestFrame(), 0)

    @property
    def pixelSizeUm(self):
        umxpx = self.parameters['Camera pixel size'].value
        return [1, umxpx, umxpx]

    def setPixelSizeUm(self, pixelSizeUm):
        self.parameters['Camera pixel size'].value = pixelSizeUm

    def getCameraStatus(self):
        status = super().getCameraStatus()
        status['cameraType'] = 'RTSP'
        status['isConnected'] = self._connected
        return status

    def getCurrentTriggerType(self):
        return "Continuous"   # the live view then reports a stream that stops as stalled

    def getTriggerTypes(self):
        return ["Continuous"]

    def crop(self, hpos, vpos, hsize, vsize):
        pass   # a stream has one size

    def flushBuffers(self):
        pass

    def startAcquisition(self, *args, **kwargs):
        pass   # the reader thread runs from the start

    def stopAcquisition(self):
        pass

    def finalize(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._timeoutMs / 1000 + 1)
