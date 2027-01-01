try:
    from importlib.metadata import entry_points
except ImportError:
    entry_points = None
from imswitch.imcommon.controller import MainController
from imswitch.imcommon.model import initLogger, generateAPI, generateUI
from .server import ImSwitchServer

# from . import controllers
from .CommunicationChannel import CommunicationChannel
from .MasterController import MasterController
from .basecontrollers import ImConWidgetControllerFactory
import threading
import importlib


class ImConMainController(MainController):
    def __init__(self, options, setupInfo, mainView, moduleCommChannel):
        self.__logger = initLogger(self)
        self.__logger.debug("Initializing")

        self.__options = options
        self.__setupInfo = setupInfo
        self.__mainView = mainView
        self._moduleCommChannel = moduleCommChannel

        # Init communication channel and master controller
        self.__commChannel = CommunicationChannel(self, self.__setupInfo)
        self.__masterController = MasterController(
            self.__setupInfo, self.__commChannel, self._moduleCommChannel
        )

        # List of Controllers for the GUI Widgets
        self.__factory = ImConWidgetControllerFactory(
            self.__setupInfo,
            self.__masterController,
            self.__commChannel,
            self._moduleCommChannel,
        )

        self.controllers = {}
        # if not present, add FrameCalibration and AcceptanceTestController
        if "FrameCalibration" not in self.__mainView.widgets:
            self.__mainView.widgets["FrameCalibration"] = 'FrameCalibration'
        if "AcceptanceTest" not in self.__mainView.widgets:
            self.__mainView.widgets["AcceptanceTest"] = 'AcceptanceTest'
        # SiLA settings and status on every setup; its server starts only when the setup
        # lists "SiLa2" and enables the sila2 block (SiLa2Manager.is_enabled)
        if "SiLa2" not in self.__mainView.widgets:
            self.__mainView.widgets["SiLa2"] = 'SiLa2'
        # The LED panel display follows what runs; a ledPanel block in the setup is enough
        if getattr(self.__setupInfo, "ledPanel", None) is not None \
                and "LedPanel" not in self.__mainView.widgets:
            self.__mainView.widgets["LedPanel"] = 'LedPanel'
        # The same for a telescope mount: a telescope block loads TelescopeController
        if getattr(self.__setupInfo, "telescope", None) is not None \
                and "Telescope" not in self.__mainView.widgets:
            self.__mainView.widgets["Telescope"] = 'Telescope'

        for widgetKey, widget in self.__mainView.widgets.items():
            self.__logger.info(f"Creating controller for widget {widgetKey}")
            # TODO: Hacky workaround
            if widgetKey == "FrameCalibration":
                widget = ("FrameCalibration",None,None)
            if widgetKey == "AcceptanceTest":
                widget = ("AcceptanceTest",None,None)
            if widgetKey == "SiLa2" and isinstance(widget, str):    # added above, not listed
                widget = ("SiLa2",None,None)
            if widgetKey == "LedPanel" and isinstance(widget, str):  # added above, not listed
                widget = ("LedPanel", None, None)
            if widgetKey == "Telescope" and isinstance(widget, str):  # added above, not listed
                widget = ("Telescope", None, None)
                
            controller_name = f"{widgetKey}Controller"
            if widgetKey == "Scan":
                controller_name = (
                    f"{widgetKey}Controller{self.__setupInfo.scan.scanWidgetType}"
                )
            if widgetKey == "ImSwitchServer":
                continue
            # ensure that PixelCalibrationController is always created last, as it is required for the 
            # correct functioning of other controllers => sort list of widgets so that PixelCalibration is last
            if widgetKey == "PixelCalibration" or widgetKey == "LiveView":
                # delay creation of PixelCalibrationController until the end, as it is required for the correct functioning of other controllers
                continue
            if widgetKey == "Arkitekt" and not hasattr(
                self.__masterController, "arkitektManager"
            ):
                self.__logger.warning(
                    "ArkitektManager unavailable; skipping ArkitektController."
                )
                continue
            if widgetKey == "SiLa2" and not hasattr(
                self.__masterController, "sila2Manager"
            ):
                self.__logger.warning(
                    "SiLa2Manager unavailable; skipping SiLA2Controller."
                )
                continue

            controller_class = None
            # Try to get controller from controllers module (static import)
            # if hasattr(controllers, controller_name):
            #    controller_class = getattr(controllers, controller_name)
            try:
                module = importlib.import_module(
                    f"imswitch.imcontrol.controller.controllers.{controller_name}"
                )
                controller_class = getattr(module, controller_name)
                # module = importlib.import_module(f'.{controller_name}', package='imswitch.imcontrol.controller.controllers')
            except Exception as e:
                self.__logger.warning(
                    f"Could not dynamically import (1) {controller_name}: {e}"
                )
                continue
            if controller_class is not None:
                try:
                    self.controllers[widgetKey] = self.__factory.createController(
                        controller_class, widget
                    )
                    # Register controller in MasterController for inter-controller communication
                    self.__masterController.registerController(
                        widgetKey, self.controllers[widgetKey]
                    )
                except Exception as e:
                    self.__logger.error(
                        f"Could not create controller for {controller_name}: {e}"
                    )
            else:
                try:
                    mPlugin = self.loadPlugin(widgetKey)
                    if mPlugin is None:
                        raise ValueError(f"No controller found for widget {widgetKey}")
                    self.controllers[widgetKey] = self.__factory.createController(
                        mPlugin, widget
                    )
                    # Register controller in MasterController
                    self.__masterController.registerController(
                        widgetKey, self.controllers[widgetKey]
                    )
                except Exception as e:
                    self.__logger.debug(e)

           
        # Add PixelCalibrationController for pixel calibration management 
        try:
            self.__logger.info("Creating controller for PixelCalibration ")
            controller_name = "PixelCalibrationController"
            module = importlib.import_module(
                "imswitch.imcontrol.controller.controllers.PixelCalibrationController"
            )
            controller_class = getattr(module, controller_name)
            if controller_class is not None:
                self.controllers["PixelCalibration"] = self.__factory.createController(
                    controller_class, self.__mainView.widgets["PixelCalibration"]
                )
                # Register PixelCalibrationController
                self.__masterController.registerController(
                    "PixelCalibration", self.controllers["PixelCalibration"]
                )
        except Exception as e:
            self.__logger.warning(
                f"Could not dynamically import {controller_name}: {e}"
            )
        # Add LiveViewController for live streaming (if LiveView widget is present)
        try:
            self.__logger.info("Creating controller for LiveView ")
            controller_name = "LiveViewController"
            module = importlib.import_module(
                "imswitch.imcontrol.controller.controllers.LiveViewController"
            )
            controller_class = getattr(module, controller_name)
            if controller_class is not None:
                self.controllers["LiveView"] = self.__factory.createController(
                    controller_class, widget
                )
                # Register LiveViewController
                self.__masterController.registerController(
                    "LiveView", self.controllers["LiveView"]
                )
        except Exception as e:
            self.__logger.warning(
                f"Could not dynamically import {controller_name}: {e}"
            )

        # Add StorageController for file storage management (no widget required)
        try:
            self.__logger.info("Creating StorageController for storage management")
            from .controllers.StorageController import StorageController
            self.controllers["Storage"] = self.__factory.createController(
                StorageController, None
            )
            # Register StorageController
            self.__masterController.registerController(
                "Storage", self.controllers["Storage"]
            )
        except Exception as e:
            self.__logger.warning(
                f"Could not create StorageController: {e}"
            )

        # Add MetadataController for metadata hub API access (no widget required)
        try:
            self.__logger.info("Creating MetadataController for metadata API")
            from .controllers.MetadataController import MetadataController
            self.controllers["Metadata"] = self.__factory.createController(
                MetadataController, None
            )
            # Register MetadataController
            self.__masterController.registerController(
                "Metadata", self.controllers["Metadata"]
            )
        except Exception as e:
            self.__logger.warning(
                f"Could not create MetadataController: {e}"
            )

        # Add ReadNoiseCalibrationController for camera read-noise/gain calibration (no widget required)
        try:
            self.__logger.info("Creating ReadNoiseCalibrationController for read-noise calibration")
            from .controllers.ReadNoiseCalibrationController import ReadNoiseCalibrationController
            self.controllers["ReadNoiseCalibration"] = self.__factory.createController(
                ReadNoiseCalibrationController, None
            )
            # Register ReadNoiseCalibrationController
            self.__masterController.registerController(
                "ReadNoiseCalibration", self.controllers["ReadNoiseCalibration"]
            )
        except Exception as e:
            self.__logger.warning(
                f"Could not create ReadNoiseCalibrationController: {e}"
            )

        # Add StageMapController for MicroMagellan-style live stage mapping (no widget required)
        try:
            self.__logger.info("Creating StageMapController for stage mapping")
            from .controllers.StageMapController import StageMapController
            self.controllers["StageMap"] = self.__factory.createController(
                StageMapController, None
            )
            # Register StageMapController
            self.__masterController.registerController(
                "StageMap", self.controllers["StageMap"]
            )
        except Exception as e:
            self.__logger.warning(
                f"Could not create StageMapController: {e}"
            )

        # Generate API
        self.__api = None
        apiObjs = list(self.controllers.values()) + [self.__commChannel]
        self.__api = generateAPI(
            apiObjs,
            missingAttributeErrorMsg=lambda attr: f"The imcontrol API does either not have any"
            f" method {attr}, or the widget that defines it"
            f" is not included in your currently active"
            f" hardware setup file.",
        )
        self.__apiui = None
        uiObjs = mainView.widgets
        self.__apiui = generateUI(
            uiObjs,
            missingAttributeErrorMsg=lambda attr: f"The imcontrol API does either not have any"
            f" method {attr}, or the widget that defines it"
            f" is not included in your currently active"
            f" hardware setup file.",
        )

        # Connect LiveViewController stream signal to noqt signal handler in headless mode
        if "LiveView" in self.controllers:
            try:
                liveViewController = self.controllers["LiveView"]
                # The sigStreamFrame from LiveViewController emits pre-formatted messages
                # These are automatically handled by noqt's SignalInstance._handle_stream_frame
                self.__logger.debug(
                    "Connected LiveViewController.sigStreamFrame for streaming"
                )
            except Exception as e:
                self.__logger.warning(
                    f"Could not connect LiveViewController streaming signal: {e}"
                )


        self.__logger.debug("Start ImSwitch Server")
        self._serverWorker = ImSwitchServer(self.__api, self.__apiui, setupInfo)
        self._thread = threading.Thread(target=self._serverWorker.run)
        self._thread.start()

    def loadPlugin(self, widgetKey):
        # try to get it from the plugins
        foundPluginController = False
        try:
            eps = entry_points(group="imswitch.implugins")
        except Exception:
            eps = []
        for entry_point in eps:
            if entry_point.name == f"{widgetKey}_controller":
                packageController = entry_point.load()
                return packageController
        self.__logger.error(f"No controller found for widget {widgetKey}")
        return None

    @property
    def api(self):
        return self.__api

    def closeEvent(self):
        self.__logger.debug("Shutting down")
        self.__factory.closeAllCreatedControllers()
        self.__masterController.closeEvent()

        # seems like the imswitchserver is not closing from the closing event, need to hard kill it
        self._serverWorker.stop()
        self._thread.join()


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
