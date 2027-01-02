/* global __webpack_init_sharing__, __webpack_share_scopes__ */
import { lazy, Suspense, useEffect, useRef, useState } from "react";

// ImSwitch Themes
import { darkTheme } from "./themes";
import { makeAppTheme } from "./themes/appTheme";
import useDeviceProfile from "./hooks/useDeviceProfile";
import { getUIPreferences } from "./state/slices/UIPreferencesSlice";
import TouchKeypadHost from "./components/touch/TouchKeypadHost.jsx";

import LiveView from "./components/LiveView.js";

import SystemPage, { SYSTEM_PAGE_KEYS } from "./components/SystemPage.jsx";
import RunNotifier from "./components/RunNotifier.jsx";
import { JupyterProvider } from "./context/JupyterContext.js";
import { PWAProvider } from "./context/PWAContext.js";

// ImSwitch Navigation Drawer
import { NavigationDrawer, TopBar } from "./components/navigation";

// Kiosk/touchscreen UI (#/mobile)
import { useMobileRoute } from "./mobile/mobileRoutes";
import AppManagerPage from "./components/AppManagerPage.jsx";
import OnboardingTour from "./components/OnboardingTour.jsx";
import HomingPrompt, { homingNeeded } from "./components/HomingPrompt.jsx";
import FirmwareUpdatePrompt from "./components/FirmwareUpdatePrompt";
import { getFirmwareUpdateState } from "./state/slices/FirmwareUpdateSlice";
import EmergencyStopBar from "./components/EmergencyStopBar.jsx";

//axon
import WebSocketHandler from "./middleware/WebSocketHandler.js";

//redux
import { useDispatch, useSelector } from "react-redux";
import * as connectionSettingsSlice from "./state/slices/ConnectionSettingsSlice.js";
import * as vizarrViewerSlice from "./state/slices/VizarrViewerSlice.js";
import { OPEN_FILE_MANAGER_EVENT, openInFileManager } from "./utils/openInFileManager.js";
import { useT } from "./i18n";
import lazyPage from "./utils/lazyPage";
import { OPEN_MOTOR_SETTINGS_EVENT, openMotorSettings } from "./utils/openMotorSettings.js";
import { OPEN_APP_EVENT, openApp } from "./utils/openApp.js";
import { APP_REGISTRY } from "./constants/appRegistry.js";
import {
  clearNotification,
  getNotificationState,
  setNotification,
} from "./state/slices/NotificationSlice.js";
import { getThemeState } from "./state/slices/ThemeSlice.js";
import { enableApp } from "./state/slices/appManagerSlice.js";
import { getDeepLinkApp } from "./utils/appDeepLink.js";
import { SnackbarProvider, useSnackbar, enqueueSnackbar } from "notistack";
import useBackendControllerCapabilities from "./hooks/useBackendControllerCapabilities";
import apiPositionerControllerGetHomingStatus from "./backendapi/apiPositionerControllerGetHomingStatus";
import apiPositionerControllerDismissHomingRecommendation from "./backendapi/apiPositionerControllerDismissHomingRecommendation";

// Filemanager
import { api } from "./FileManager/api/api.js";
import { createFolderAPI } from "./FileManager/api/createFolderAPI.js";
import { deleteAPI } from "./FileManager/api/deleteAPI.js";
import { downloadFile } from "./FileManager/api/downloadFileAPI.js";
import { copyItemAPI, moveItemAPI } from "./FileManager/api/fileTransferAPI.js";
import { getAllFilesAPI } from "./FileManager/api/getAllFilesAPI.js";
import { renameAPI } from "./FileManager/api/renameAPI.js";

import {
  Box,
  Button,
  CircularProgress,
  CssBaseline,
  GlobalStyles,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  TextField,
} from "@mui/material";
import IconButton from "@mui/material/IconButton";
import CloseIcon from "@mui/icons-material/Close";
import { ThemeProvider } from "@mui/material/styles";

// Loaded when they are first opened, see lazyPage
const AboutPage = lazyPage(() => import("./components/AboutPage.js"));
const DesktopAppSettings = lazyPage(() => import("./components/DesktopAppSettings.jsx"));
const DetectorTriggerController = lazyPage(() => import("./components/DetectorTriggerController.js"));
const ExtendedLEDMatrixController = lazyPage(() => import("./components/ExtendedLEDMatrixController.jsx"));
const FlowStopController = lazyPage(() => import("./components/FlowStopController.js"));
const FocusLockController = lazyPage(() => import("./components/FocusLockController.js"));
const I2CSensorController = lazyPage(() => import("./components/I2CSensorController.jsx"));
const HoloController = lazyPage(() => import("./components/HoloController.js"));
const OffAxisHoloController = lazyPage(() => import("./components/OffAxisHoloController.js"));
const DPCController = lazyPage(() => import("./components/DPCController.js"));
const GoniometerController = lazyPage(() => import("./components/GoniometerController.js"));
const ImJoyView = lazyPage(() => import("./components/ImJoyView.js"));
const JupyterExecutor = lazyPage(() => import("./components/JupyterExecutor.js"));
const LepMonController = lazyPage(() => import("./components/LepmonController.js"));
const LightsheetController = lazyPage(() => import("./components/LightsheetController.jsx"));
const MazeGameController = lazyPage(() => import("./components/MazeGameController.js"));
const MotorSettingsController = lazyPage(() => import("./components/MotorSettingsController.jsx"));
const LaserSettingsController = lazyPage(() => import("./components/LaserSettingsController.jsx"));
const ObjectiveController = lazyPage(() => import("./components/ObjectiveController.js"));
const SocketView = lazyPage(() => import("./components/SocketView.js"));
const MMCoreController = lazyPage(() => import("./components/MMCoreController.jsx"));
const FRAMESettingsController = lazyPage(() => import("./components/FRAMESettingsController.js"));
const FrameCalibrationApp = lazyPage(() => import("./components/FrameCalibrationApp.jsx"));
const STORMController = lazyPage(() => import("./components/storm/STORMController.jsx"));
const StresstestController = lazyPage(() => import("./components/StresstestController.js"));
const SerialDebugController = lazyPage(() => import("./components/SerialDebugController.jsx"));
const VizarrViewer = lazyPage(() => import("./components/VizarrViewer.jsx"));
const DemoController = lazyPage(() => import("./components/DemoController.js"));
const StageMapController = lazyPage(() => import("./components/StageMapController.jsx"));
const SlideScanner = lazyPage(() => import("./components/slidescanner/SlideScanner.jsx"));
const OPMController = lazyPage(() => import("./components/OPMController.jsx"));
const SpectrometerController = lazyPage(() => import("./components/spectrometer/SpectrometerController.jsx"));
const AufgabenController = lazyPage(() => import("./components/aufgaben/AufgabenController.jsx"));
const ArkitektController = lazyPage(() => import("./components/ArkitektController.jsx"));
const AcceptanceTestComponent = lazyPage(() => import("./components/AcceptanceTestComponent.jsx"));
const GalvoScannerController = lazyPage(() => import("./components/GalvoScannerController.jsx"));
const SLMController = lazyPage(() => import("./components/SLMController.jsx"));
const DMDPrintController = lazyPage(() => import("./components/dmdprint/DMDPrintController.jsx"));
const ShitScopeComponent = lazyPage(() => import("./components/ShitScopeComponent.js"));
const MobileApp = lazyPage(() => import("./mobile/MobileApp"));
const AxonTabComponent = lazyPage(() => import("./axon/AxonTabComponent.js"));
const CompositeAcquisitionComponent = lazyPage(() => import("./axon/CompositeAcquisitionComponent.js"));
const CompositeStreamViewer = lazyPage(() => import("./axon/CompositeStreamViewer.js"));
const CompositeComponent = lazyPage(() => import("./axon/CompositeComponent"));
const FileManager = lazyPage(() => import("./FileManager/FileManager/FileManager.jsx"));

/** offerSettings: toasts of refused moves lead to the limit (there is no settings page in the kiosk). */
function ReduxNotificationBridge({ offerSettings = false }) {
  const t = useT();
  const notification = useSelector(getNotificationState);
  const dispatch = useDispatch();
  const { enqueueSnackbar, closeSnackbar } = useSnackbar();
  const enqueuedIdsRef = useRef(new Set());
  const keysByIdRef = useRef(new Map());

  useEffect(() => {
    const notifications = notification.notifications || [];

    notifications.forEach((item) => {
      if (enqueuedIdsRef.current.has(item.id)) {
        return;
      }

      const key = `notification-${item.id}`;
      enqueuedIdsRef.current.add(item.id);
      keysByIdRef.current.set(item.id, key);

      enqueueSnackbar(item.message, {
        key,
        variant: item.type || "info",
        autoHideDuration:
          item.autoHideDuration ?? (item.type === "error" ? 10000 : 6000),
        persist: item.persist,
        anchorOrigin: { vertical: "top", horizontal: "center" },
        action: (snackbarKey) => (
          <>
            {offerSettings && ["objectiveGuard", "travelLimit"].includes(item.limitReason) && (
              <Button
                size="small"
                color="inherit"
                onClick={() => {
                  if (item.limitReason === "objectiveGuard") openApp("objective");
                  else openMotorSettings(item.limitAxis);
                  closeSnackbar(snackbarKey);
                }}
              >
                {item.limitReason === "objectiveGuard" ? t("Objective page") : t("Travel range")}
              </Button>
            )}
            {item.image && (
              <Button
                size="small"
                color="inherit"
                variant="outlined"
                onClick={() => {
                  dispatch(vizarrViewerSlice.openViewer(item.image));
                  closeSnackbar(snackbarKey);
                }}
              >
                {t("See the result")}
              </Button>
            )}
            {item.folder && (
              <Button
                size="small"
                color="inherit"
                variant="outlined"
                onClick={() => {
                  openInFileManager(item.folder);
                  closeSnackbar(snackbarKey);
                }}
              >
                {t("Show the files")}
              </Button>
            )}
            <IconButton
              size="small"
              aria-label={t("Close")}
              color="inherit"
              onClick={() => closeSnackbar(snackbarKey)}
            >
              <CloseIcon fontSize="small" />
            </IconButton>
          </>
        ),
        onExited: () => {
          enqueuedIdsRef.current.delete(item.id);
          keysByIdRef.current.delete(item.id);
          dispatch(clearNotification(item.id));
        },
      });
    });
  }, [notification.notifications, enqueueSnackbar, closeSnackbar, dispatch, offerSettings, t]);

  useEffect(() => {
    const activeIds = new Set(
      (notification.notifications || []).map((n) => n.id),
    );

    for (const [id, key] of keysByIdRef.current.entries()) {
      if (!activeIds.has(id)) {
        closeSnackbar(key);
        keysByIdRef.current.delete(id);
        enqueuedIdsRef.current.delete(id);
      }
    }
  }, [notification.notifications, closeSnackbar]);

  return null;
}

function App() {
  // Notification state
  const dispatch = useDispatch();

  // Access global Redux state
  const connectionSettingsState = useSelector(
    connectionSettingsSlice.getConnectionSettingsState,
  );
  const { isDarkMode } = useSelector(getThemeState);

  // Kiosk/touchscreen UI: #/mobile renders the reduced MobileApp shell
  // instead of the full desktop layout (see mobile/mobileRoutes.js).
  const { page: mobileKioskPage } = useMobileRoute();

  // Touchscreen / small-screen profile (see hooks/useDeviceProfile.js). The
  // touch UI swaps in larger hit targets; the compact layout gives the
  // content the space (dense top bar, collapsed drawer).
  const deviceProfile = useDeviceProfile();
  const { touchUI, compactLayout } = deviceProfile;
  // UI size (Settings menu): the app's own fixed sizes follow it as well.
  const uiScale = useSelector(getUIPreferences).uiScale || 1;
  const topBarHeight = Math.round((compactLayout ? 48 : 64) * uiScale);

  // Hook to detect mobile screens
  const [isMobile, setIsMobile] = useState(window.innerWidth <= 768);
  // Expanded drawer only where it does not eat the screen: on a 800 px Pi
  // display the 240 px drawer left barely half the width for the stream.
  const [sidebarVisible, setSidebarVisible] = useState(
    window.innerWidth > 1100 && window.innerHeight >= 560,
  );
  const [prevIsMobile, setPrevIsMobile] = useState(window.innerWidth <= 768);

  useEffect(() => {
    const handleResize = () => {
      const width = window.innerWidth;
      const newIsMobile = width <= 768;
      setIsMobile(newIsMobile);

      // Only close sidebar if switching from desktop to mobile
      if (!prevIsMobile && newIsMobile) {
        setSidebarVisible(false);
      }
      setPrevIsMobile(newIsMobile);
    };

    window.addEventListener("resize", handleResize);
    // Set initial state
    handleResize();
    return () => window.removeEventListener("resize", handleResize);
  }, [prevIsMobile]);

  // Compact layouts (phones, the 800x480 Pi touchscreen, narrow windows) get
  // an overlay drawer opened from the top bar instead of the permanent 90 px
  // rail, so the stream and controls can use the full width.
  const navOverlay = isMobile || compactLayout;
  useEffect(() => {
    if (navOverlay) setSidebarVisible(false);
  }, [navOverlay]);

  const drawerWidth = sidebarVisible
    ? isMobile
      ? "100%"
      : navOverlay
        ? Math.round(280 * uiScale)
        : Math.round(240 * uiScale)
    : navOverlay
      ? 0
      : Math.round(90 * uiScale); // Collapsed sidebar width on desktop
  // An overlay drawer floats above the content instead of pushing it.
  const contentOffset = navOverlay ? 0 : drawerWidth;

  const hostIP = connectionSettingsState.ip;
  const apiPort = connectionSettingsState.apiPort;

  const [selectedPlugin, setSelectedPlugin] = useState("LiveView"); // Control which plugin to show
  const [sharedImage, setSharedImage] = useState(null);
  const [fileManagerInitialPath, setFileManagerInitialPath] = useState("/");
  const [storageRefreshKey, setStorageRefreshKey] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [files, setFiles] = useState([]);
  const [motorLimitsAxis, setMotorLimitsAxis] = useState(null); // Motor Settings opens at its limits
  const [homingDialogOpen, setHomingDialogOpen] = useState(false);
  const [homingAsked, setHomingAsked] = useState(false); // whether to ask is known
  const noBoard = Boolean(useSelector(getFirmwareUpdateState).prompt?.problem); // FirmwareUpdatePrompt says why
  const [homingDialogBusy, setHomingDialogBusy] = useState(false);
  const [napariCommandDialog, setNapariCommandDialog] = useState({ open: false, command: "" });

  useBackendControllerCapabilities({
    hostIP,
    apiPort,
    selectedPlugin,
    setSelectedPlugin,
  });

  // Whatever way an app was opened (App Manager, a link, a button in another app): it stays
  // in the side menu until it is taken out in the App Manager. The list is persisted.
  useEffect(() => {
    const app = Object.values(APP_REGISTRY).find((a) => a.pluginId === selectedPlugin);
    if (app) dispatch(enableApp(app.id));
  }, [selectedPlugin, dispatch]);

  // QR-code deep link: "?app=holo" opens that app. Runs once on mount — after that the user
  // is in charge of navigation.
  useEffect(() => {
    const app = getDeepLinkApp();
    if (app) setSelectedPlugin(app.pluginId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    let cancelled = false;

    const checkHomingStatus = async () => {
      try {
        const homingStatus = await apiPositionerControllerGetHomingStatus();
        if (!cancelled && homingNeeded(homingStatus)) setHomingDialogOpen(true);
      } catch (error) {
        console.warn("Failed to fetch homing status on connect", error);
      }
      if (!cancelled) setHomingAsked(true);
    };

    checkHomingStatus();

    return () => {
      cancelled = true;
    };
  }, [hostIP, apiPort]);

  const handleDismissHomingDialog = async () => {
    if (homingDialogBusy) {
      return;
    }

    setHomingDialogBusy(true);
    try {
      await apiPositionerControllerDismissHomingRecommendation();
      setHomingDialogOpen(false);
    } catch (error) {
      dispatch(
        setNotification({
          message:
            "Could not store homing prompt decision. The prompt may appear again after reload.",
          type: "error",
        }),
      );
    } finally {
      setHomingDialogBusy(false);
    }
  };

  // "Details" of the homing prompt: FRAME Settings → "Frame Homing & Transport".
  // FRAMESettingsController consumes the localStorage key on mount to pre-select that tab.
  const handleOpenFrameHoming = () => {
    localStorage.setItem("frameSettings.initialTab", "frameHoming");
    setSelectedPlugin("FRAMESettings");
    setHomingDialogOpen(false);
  };

  /*
  FileManager
  */
  // Update fileUploadConfig to use hostIP (with protocol)
  const fileUploadConfig = {
    url: `${hostIP}:${apiPort}/imswitch/api/FileManager/upload`,
  };

  // Fetch Files
  const getFiles = async () => {
    setIsLoading(true);
    const response = await getAllFilesAPI();
    setFiles(response.data);
    setIsLoading(false);
  };

  const handleCreateFolder = async (name, parentFolder) => {
    setIsLoading(true);
    const response = await createFolderAPI(name, parentFolder?._id);
    if (response.status === 200 || response.status === 201) {
      setFiles((prev) => [...prev, response.data]);
    }
    setIsLoading(false);
  };

  const handleFileUploading = (file, parentFolder) => ({
    parentId: parentFolder?._id,
  });

  const handleFileUploaded = (response) => {
    const uploadedFile = JSON.parse(response);
    setFiles((prev) => [...prev, uploadedFile]);
  };

  const handleRename = async (file, newName) => {
    setIsLoading(true);
    await renameAPI(file._id, newName);
    getFiles();
    setIsLoading(false);
  };

  const handleDelete = async (files) => {
    setIsLoading(true);
    const idsToDelete = files.map((file) => file._id);
    await deleteAPI(idsToDelete);
    getFiles();
    setIsLoading(false);
  };

  const handlePaste = async (copiedItems, destinationFolder, operationType) => {
    setIsLoading(true);
    try {
      const copiedItemIds = copiedItems.map((item) => item._id);
      if (operationType === "copy") {
        await copyItemAPI(copiedItemIds, destinationFolder?._id);
      } else {
        await moveItemAPI(copiedItemIds, destinationFolder?._id);
      }
      getFiles();
    } catch (error) {
      const detail = error?.response?.data?.detail;
      const message =
        detail || "Copy/move failed. Please refresh and try again.";
      dispatch(setNotification({ message, type: "error" }));
    } finally {
      setIsLoading(false);
    }
  };

  const handleDownload = async (files) => {
    await downloadFile(files);
  };

  const handleRefresh = () => getFiles();

  const handleStorageChange = (newPath) => {
    console.log("App: Storage changed to:", newPath);
    console.log("App: Previous initialPath was:", fileManagerInitialPath);
    // Always use "/" as initialPath - let the backend handle the actual storage location
    setFileManagerInitialPath("/");
    // Increment key to force FileManager remount
    setStorageRefreshKey((prev) => prev + 1);
    // Refresh files after small delay to ensure backend is ready
    setTimeout(() => {
      console.log("App: Refreshing FileManager with new path");
      handleRefresh();
    }, 200);
  };

  const handleOpenWithImJoy = (file) => {
    const fileUrl = `${hostIP}:${apiPort}/imswitch/api/FileManager/download/${file.path}`;
    setSharedImage({
      url: fileUrl,
      name: file.name,
    });
    // Switch to ImJoy tab
    setSelectedPlugin("ImJoy");
  };

  // Copy a `napari --plugin openuc2-processor <url>` command to the clipboard so
  // the user can download/process this dataset in the napari plugin.
  const handleOpenInNapari = (file) => {
    const cleanPath = file.path?.startsWith("/")
      ? file.path.slice(1)
      : file.path;
    const url = `${hostIP}:${apiPort}/imswitch/api/FileManager/download/${cleanPath}`;
    const command = `napari --plugin openuc2-processor "${url}"`;
    const notify = (variant, message) => {
      try {
        enqueueSnackbar(message, { variant });
      } catch (e) {
        /* SnackbarProvider not mounted */
      }
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard
        .writeText(command)
        .then(() => notify("success", "Copied napari command to clipboard"))
        .catch(() => {
          console.log(command);
          setNapariCommandDialog({ open: true, command });
        });
    } else {
      console.log(command);
      setNapariCommandDialog({ open: true, command });
    }
  };

  // Handler to open OME-Zarr files with the integrated Vizarr viewer
  const handleOpenWithVizarr = (file) => {
    console.log("[App] Opening file with Vizarr:", file);
    // Construct the relative path for the Zarr file
    // The path from FileManager is like "/recordings/experiment.ome.zarr"
    const zarrPath = file.path || `/${file.name}`;

    // Open the Vizarr viewer through Redux
    dispatch(
      vizarrViewerSlice.openViewer({
        url: zarrPath,
        fileName: file.name,
      }),
    );
  };

  // Get Vizarr viewer state
  const vizarrViewerState = useSelector(vizarrViewerSlice.getVizarrViewerState);

  // Any openViewer dispatch (e.g. "See the result" after a scan) shows the viewer.
  const lastViewerOpen = vizarrViewerState.recentFiles[0]?.timestamp;
  const viewerOpenedFrom = useRef("FileManager");
  useEffect(() => {
    if (!lastViewerOpen) return;
    setSelectedPlugin((app) => {
      if (app !== "VizarrViewer") viewerOpenedFrom.current = app;
      return "VizarrViewer";
    });
  }, [lastViewerOpen]);

  // Closing the viewer leads back to the app it was opened from
  const handleCloseVizarr = () => {
    dispatch(vizarrViewerSlice.closeViewer());
    setSelectedPlugin(viewerOpenedFrom.current);
  };

  // change API url/port and update filelist
  useEffect(() => {
    api.defaults.baseURL = `${hostIP}:${apiPort}/imswitch/api/FileManager`;
    handleRefresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hostIP, apiPort]);

  // handle default filemanager path change
  const handleFileManagerInitialPathChange = (event) => {
    // English comment: store the desired path
    const path = event;
    setFileManagerInitialPath(path);
    setSelectedPlugin("FileManager");
    // Refresh immediately since FileNavigationProvider now handles path changes properly
    handleRefresh();
  };

  // Any component can ask for the File Manager at a folder (openInFileManager),
  // e.g. the WellPlate's "Show in File Manager" for the last scan.
  useEffect(() => {
    const onOpen = (e) => handleFileManagerInitialPathChange(e.detail?.path || "/");
    window.addEventListener(OPEN_FILE_MANAGER_EVENT, onOpen);
    return () => window.removeEventListener(OPEN_FILE_MANAGER_EVENT, onOpen);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Any component can open another app (openApp)
  useEffect(() => {
    const onOpen = (e) => {
      const app = APP_REGISTRY[e.detail?.id];
      if (app) setSelectedPlugin(app.pluginId);
    };
    window.addEventListener(OPEN_APP_EVENT, onOpen);
    return () => window.removeEventListener(OPEN_APP_EVENT, onOpen);
  }, []);

  // "Travel range" in the toast of a refused move
  useEffect(() => {
    const onOpen = (e) => {
      setMotorLimitsAxis(e.detail?.axis || null);
      setSelectedPlugin("MotorSettings");
    };
    window.addEventListener(OPEN_MOTOR_SETTINGS_EVENT, onOpen);
    return () => window.removeEventListener(OPEN_MOTOR_SETTINGS_EVENT, onOpen);
  }, []);

  // Helper: handle menu click, close drawer on mobile
  const handlePluginChange = (plugin) => {
    setMotorLimitsAxis(null);
    setSelectedPlugin(plugin);
    if (navOverlay) setSidebarVisible(false);
  };

  const mainRef = useRef(null);
  // Every app opens at its top, not where the one before was scrolled to
  useEffect(() => {
    if (mainRef.current) mainRef.current.scrollTop = 0;
  }, [selectedPlugin]);

  // Refresh files whenever the FileManager view is opened
  useEffect(() => {
    if (selectedPlugin === "FileManager") {
      handleRefresh();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPlugin]);

  /*
  PLUGIN LOADING from ImSwitch
  */
  function loadRemote({ remote, scope, exposed }) {
    const url = `${hostIP}:${apiPort}/imswitch/api${remote}`;

    return new Promise((resolve, reject) => {
      if (!document.querySelector(`script[data-mf="${scope}"]`)) {
        const el = document.createElement("script");
        el.src = url;
        el.dataset.mf = scope;
        el.onload = init;
        el.onerror = reject;
        document.head.appendChild(el);
      } else {
        init();
      }

      async function init() {
        try {
          await __webpack_init_sharing__("default");

          // Check if the scope is loaded
          if (!window[scope]) {
            console.error(
              `Scope '${scope}' not found on window. Make sure the script is loaded correctly.`,
            );
            return;
          }
          const container = window[scope];
          await container.init(__webpack_share_scopes__.default);

          const factory = await container.get(
            exposed.startsWith("./") ? exposed : `./${exposed}`,
          );
          const module = factory();
          resolve({ default: module.default || module }); // <-- important
        } catch (e) {
          reject(e);
        }
      }
    });
  }

  function usePluginWidgets() {
    const [widgets, setWidgets] = useState([]);

    useEffect(() => {
      const fetchPlugins = async () => {
        try {
          // Construct the API URL dynamically using hostIP and apiPort
          const apiUrl = `${hostIP}:${apiPort}/imswitch/api/plugins`;

          // Fetch the plugin data
          const response = await fetch(apiUrl);
          if (!response.ok) {
            throw new Error(`Failed to fetch plugins: ${response.statusText}`);
          }

          // Access the plugins array from the data object
          const data = await response.json();
          const plugins = data.plugins;

          // Map the plugin data to widgets
          const widgetsData = await Promise.all(
            plugins.map(async (m) => ({
              name: m.name,
              Component: lazy(() => loadRemote(m)), // Wrap loadRemote with lazy
            })),
          );

          // Update the widgets state
          setWidgets(widgetsData);
        } catch (error) {
          console.error("Error loading plugins:", error);
        }
      };

      fetchPlugins();
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [hostIP, apiPort]); // Re-run if hostIP or apiPort changes

    return widgets;
  }
  const plugins = usePluginWidgets();

  // Kiosk branch: mount only the cross-cutting providers (single
  // WebSocketHandler!) and the touch shell — no drawer/topbar/file manager.
  if (mobileKioskPage !== null) {
    return (
      <PWAProvider>
        <ThemeProvider theme={darkTheme}>
          <SnackbarProvider maxSnack={6} dense>
            <ReduxNotificationBridge />
            <WebSocketHandler />
            <TouchKeypadHost />
            <Suspense fallback={null}>
              <MobileApp />
            </Suspense>
            <EmergencyStopBar />
          </SnackbarProvider>
        </ThemeProvider>
      </PWAProvider>
    );
  }

  const appTheme = makeAppTheme({ dark: isDarkMode, uiScale, touch: touchUI });

  return (
    <PWAProvider>
      <ThemeProvider theme={appTheme}>
        <SnackbarProvider maxSnack={6} dense>
          <ReduxNotificationBridge offerSettings />
          <WebSocketHandler />
          <RunNotifier quiet={selectedPlugin === "SlideScanner"} />
          <TouchKeypadHost />
          {/* one thing at a time: the guide waits for the homing prompt, and while there is no board */}
          <OnboardingTour selectedPlugin={selectedPlugin} hold={!homingAsked || homingDialogOpen || noBoard} />
          <FirmwareUpdatePrompt />
          <EmergencyStopBar />
          <CssBaseline />
          {uiScale !== 1 && (
            // Everything given in rem (all text and icons) follows the root font size.
            <GlobalStyles styles={{ html: { fontSize: `${uiScale * 100}%` } }} />
          )}
          {touchUI && (
            <GlobalStyles
              styles={{
                body: {
                  WebkitTapHighlightColor: "transparent",
                  overscrollBehavior: "none",
                },
              }}
            />
          )}

          <Dialog
            open={napariCommandDialog.open}
            onClose={() => setNapariCommandDialog({ open: false, command: "" })}
            fullWidth
            maxWidth="sm"
          >
            <DialogTitle>Napari Command</DialogTitle>
            <DialogContent>
              <DialogContentText sx={{ mb: 2 }}>
                Install the napari plugin using: "pip install openuc2-processor"
                Clipboard is not available in this context. Copy the command below manually:
              </DialogContentText>
              <TextField
                fullWidth
                multiline
                value={napariCommandDialog.command}
                onChange={(e) =>
                  setNapariCommandDialog((prev) => ({ ...prev, command: e.target.value }))
                }
                inputProps={{ spellCheck: false }}
                variant="outlined"
                size="small"
              />
            </DialogContent>
            <DialogActions>
              <Button onClick={() => setNapariCommandDialog({ open: false, command: "" })}>
                Close
              </Button>
            </DialogActions>
          </Dialog>

          <HomingPrompt
            open={homingDialogOpen}
            busy={homingDialogBusy}
            onDismiss={handleDismissHomingDialog}
            onClose={() => setHomingDialogOpen(false)}
            onDetails={handleOpenFrameHoming}
          />

          <Box sx={{ display: "flex" }}>
            <NavigationDrawer
              sidebarVisible={sidebarVisible}
              setSidebarVisible={setSidebarVisible}
              isMobile={navOverlay}
              drawerWidth={drawerWidth}
              selectedPlugin={selectedPlugin}
              handlePluginChange={handlePluginChange}
              plugins={plugins}
            />

            <TopBar
              isMobile={navOverlay}
              sidebarVisible={sidebarVisible}
              setSidebarVisible={setSidebarVisible}
              selectedPlugin={selectedPlugin}
              onSettingsNavigate={handlePluginChange} // Pass existing navigation handler
              onStorageChange={handleStorageChange}
              dense={compactLayout}
              height={topBarHeight}
            />

            <Box
              component="main"
              ref={mainRef}
              sx={{
                top: topBarHeight,
                flexGrow: 1,
                display: "flex",
                position: "absolute",
                p:
                  selectedPlugin === "JupyterNotebook" ||
                  selectedPlugin === "ImJoy" ||
                  selectedPlugin === "SlideScanner"
                    ? 0
                    : isMobile || compactLayout
                      ? 1
                      : 3,
                left: contentOffset,
                width: "calc(100% - " + contentOffset + "px)",
                height: `calc(100vh - ${topBarHeight}px)`,
                marginLeft: !isMobile && sidebarVisible ? 0 : 0,
                transition: (theme) =>
                  theme.transitions.create(["margin", "padding"], {
                    easing: theme.transitions.easing.sharp,
                    duration: theme.transitions.duration.leavingScreen,
                  }),
                minHeight: `calc(100vh - ${topBarHeight}px)`,
                overflow:
                  selectedPlugin === "JupyterNotebook" ||
                  selectedPlugin === "ImJoy" ||
                  selectedPlugin === "SlideScanner"
                    ? "hidden"
                    : "auto",
              }}
            >
              <Suspense fallback={<CircularProgress sx={{ m: "auto" }} />}>
              {selectedPlugin === "LiveView" && (
                <LiveView
                  // pass down a setter or context for the image if needed
                  setFileManagerInitialPath={handleFileManagerInitialPathChange} // pass function
                />
              )}

              {selectedPlugin === "WellPlate" && <AxonTabComponent />}
              {selectedPlugin === "GalvoScannerController" && (
                <GalvoScannerController />
              )}
              {selectedPlugin === "SLM" && <SLMController />}
              {selectedPlugin === "DMDPrint" && <DMDPrintController />}
              {selectedPlugin === "ShitScope" && (
                <ShitScopeComponent
                  onOpenFileManager={handleFileManagerInitialPathChange}
                />
              )}
              {selectedPlugin === "ImJoy" && (
                <ImJoyView sharedImage={sharedImage} />
              )}
              {selectedPlugin === "STORMLocal" && <STORMController />}
              {selectedPlugin === "FRAMESettings" && (
                <FRAMESettingsController />
              )}
              {selectedPlugin === "Stresstest" && <StresstestController />}
              {selectedPlugin === "FocusLock" && <FocusLockController />}
              {selectedPlugin === "I2CSensor" && <I2CSensorController />}
              {selectedPlugin === "AcceptanceTest" && (
                <AcceptanceTestComponent />
              )}
              {selectedPlugin === "HoloController" && <HoloController />}
              {selectedPlugin === "OffAxisHoloController" && (
                <OffAxisHoloController />
              )}
              {selectedPlugin === "DPCController" && <DPCController />}
              {selectedPlugin === "JupyterNotebook" && (
                <Box sx={{ width: "100%", height: "100%", minHeight: 0 }}>
                  <JupyterProvider>
                    <JupyterExecutor />
                  </JupyterProvider>
                </Box>
              )}
              {selectedPlugin === "GoniometerController" && (
                <GoniometerController />
              )}
              {selectedPlugin === "Objective" && <ObjectiveController />}
              {selectedPlugin === "About" && <AboutPage />}
              {SYSTEM_PAGE_KEYS.includes(selectedPlugin) && (
                <SystemPage page={selectedPlugin} onNavigate={handlePluginChange} />
              )}
              {selectedPlugin === "MotorSettings" && (
                <MotorSettingsController key={motorLimitsAxis} limitsAxis={motorLimitsAxis} />
              )}
              {selectedPlugin === "LaserSettings" && (
                <LaserSettingsController />
              )}
              {selectedPlugin === "FileManager" && (
                // Fills the content area (its default size is 100 % of it)
                <FileManager
                  key={`fm-${storageRefreshKey}`} // Force remount on storage change
                  baseUrl={`${hostIP}:${apiPort}/imswitch/api`}
                  files={files}
                  fileUploadConfig={fileUploadConfig}
                  isLoading={isLoading}
                  onCreateFolder={handleCreateFolder}
                  onFileUploading={handleFileUploading}
                  onFileUploaded={handleFileUploaded}
                  onPaste={handlePaste}
                  onRename={handleRename}
                  onDownload={handleDownload}
                  onFileOpen={handleOpenWithImJoy}
                  onOpenWithVizarr={handleOpenWithVizarr}
                  onOpenInNapari={handleOpenInNapari}
                  onDelete={handleDelete}
                  onRefresh={handleRefresh}
                  layout="list"
                  enableFilePreview
                  maxFileSize={10485760}
                  filePreviewPath={`${hostIP}:${apiPort}/imswitch/api`}
                  acceptedFileTypes=".txt, .png, .jpg, .jpeg, .pdf, .doc, .docx, .exe, .js, .csv"
                  initialPath={fileManagerInitialPath}
                />
              )}
              {selectedPlugin === "VizarrViewer" && (
                <Box sx={{ width: "100%", height: "100%", minHeight: 0 }}>
                  <VizarrViewer
                    zarrUrl={vizarrViewerState.currentUrl}
                    onClose={handleCloseVizarr}
                    height="100%"
                    width="100%"
                  />
                </Box>
              )}
              {selectedPlugin === "AppManager" && (
                <AppManagerPage onNavigateToApp={handlePluginChange} />
              )}
              {selectedPlugin === "LightSheet" && <LightsheetController />}
              {selectedPlugin === "MMCore" && <MMCoreController />}

              {plugins.map(
                (p) =>
                  selectedPlugin === p.name && (
                    <Suspense fallback={<div>loading…</div>} key={p.name}>
                      <p.Component hostIP={hostIP} hostPort={apiPort} />
                    </Suspense>
                  ),
              )}
              {selectedPlugin === "DemoController" && <DemoController />}
              {selectedPlugin === "StageMap" && <StageMapController />}
              {selectedPlugin === "SlideScanner" && <SlideScanner />}
              {selectedPlugin === "OPM" && <OPMController />}
              {selectedPlugin === "Spectrometer" && <SpectrometerController />}
              {selectedPlugin === "Aufgaben" && <AufgabenController />}
              {selectedPlugin === "FrameCalibration" && <FrameCalibrationApp />}
              {selectedPlugin === "Arkitekt" && <ArkitektController />}
              {selectedPlugin === "CompositeAcquisition" && (
                <CompositeAcquisitionComponent />
              )}
              {selectedPlugin === "CompositeStreamViewer" && (
                <CompositeStreamViewer />
              )}
              {selectedPlugin === "CompositeComponent" && (
                <CompositeComponent />
              )}
              {selectedPlugin === "FlowStop" && <FlowStopController />}
              {selectedPlugin === "SerialDebug" && <SerialDebugController />}
              {selectedPlugin === "DetectorTrigger" && (
                <DetectorTriggerController />
              )}
              {selectedPlugin === "ExtendedLEDMatrix" && (
                <ExtendedLEDMatrixController />
              )}
              {selectedPlugin === "Lepmon" && <LepMonController />}
              {selectedPlugin === "MazeGame" && <MazeGameController />}
              {selectedPlugin === "SocketView" && <SocketView />}
              {selectedPlugin === "DesktopApp" && <DesktopAppSettings />}
              </Suspense>
            </Box>
          </Box>
        </SnackbarProvider>
      </ThemeProvider>
    </PWAProvider>
  );
}

export default App;
