import { useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  IconButton,
  Menu,
  MenuItem,
  ListItemIcon,
  ListItemText,
  Divider,
  Badge,
  Tooltip,
  Typography,
  Box,
  Switch,
  Chip,
  ToggleButton,
  ToggleButtonGroup,
  Snackbar,
} from "@mui/material";
import {
  Settings,
  DarkMode,
  LightMode,
  Info,
  Cable,
  Tune,
  Storage,
  Build,
  School,
  DesktopWindows,
  Language as LanguageIcon,
  TouchApp,
  Dialpad,
  PowerSettingsNew,
  RestartAlt,
  FormatSize,
} from "@mui/icons-material";
import { useDeveloperMode } from "../../utils/useDeveloperMode";

// Redux state management following Copilot Instructions
import { toggleTheme, getThemeState } from "../../state/slices/ThemeSlice.js";
import * as connectionSettingsSlice from "../../state/slices/ConnectionSettingsSlice.js";
import * as uc2Slice from "../../state/slices/UC2Slice.js";
import { getStorageState } from "../../state/slices/StorageSlice";
import { startTour } from "../../state/slices/OnboardingSlice.js";
import { setLanguage, getLanguage } from "../../state/slices/LanguageSlice.js";
import { LANGUAGES, useT } from "../../i18n";
import {
  getUIPreferences,
  setTouchMode,
  setOnScreenKeypad,
  setUiScale,
  TRI_STATE,
} from "../../state/slices/UIPreferencesSlice.js";
import { UI_SCALES } from "../../themes/appTheme";
import useDeviceProfile from "../../hooks/useDeviceProfile";
import ConfirmDialog from "../../mobile/components/ConfirmDialog.jsx";
import apiUC2ConfigControllerPowerOffHost from "../../backendapi/apiUC2ConfigControllerPowerOffHost";
import apiUC2ConfigControllerRestartImSwitch from "../../backendapi/apiUC2ConfigControllerRestartImSwitch";

// Power actions in the main menu, each behind a confirm dialog.
const POWER_ACTIONS = {
  restartImSwitch: {
    label: "Restart ImSwitch",
    secondary: "Restart the software only",
    title: "Restart ImSwitch?",
    text: "The software restarts; running scans and recordings stop. The page reconnects after about a minute.",
    run: () => apiUC2ConfigControllerRestartImSwitch(),
  },
  reboot: {
    label: "Restart computer",
    secondary: "Reboot the microscope's computer",
    title: "Restart the computer?",
    text: "Motors stop and lights go off, then the computer reboots. Everyone connected loses the microscope for a few minutes.",
    run: () => apiUC2ConfigControllerPowerOffHost(true),
  },
  shutdown: {
    label: "Shut down",
    secondary: "Power off safely before unplugging",
    title: "Shut down the microscope's computer?",
    text: "Motors stop and lights go off, then the computer powers off. Wait until its light stops blinking before you unplug it. To start it again, power-cycle it.",
    run: () => apiUC2ConfigControllerPowerOffHost(false),
  },
};

// Auto / On / Off selector used by the touch-related preferences.
const TriStateToggle = ({ value, onChange }) => {
  const t = useT();
  return (
    <ToggleButtonGroup
      size="small"
      exclusive
      value={value}
      onChange={(e, next) => next && onChange(next)}
    >
      {TRI_STATE.map((option) => (
        <ToggleButton
          key={option}
          value={option}
          sx={{ px: 1, py: 0.25, fontSize: "0.7rem", textTransform: "capitalize" }}
        >
          {t(option)}
        </ToggleButton>
      ))}
    </ToggleButtonGroup>
  );
};

/**
 * ImSwitch Settings Menu Component
 * Following Copilot Instructions for API communication patterns
 * All backend-dependent features disabled when connection unavailable
 */
const SettingsMenu = ({ onNavigate }) => {
  const dispatch = useDispatch();
  const [anchorEl, setAnchorEl] = useState(null);
  const open = Boolean(anchorEl);

  // Developer Mode Hook - enables backdoor access when backend is offline
  const { isDeveloperMode, deactivateDeveloperMode } = useDeveloperMode();

  const { isDarkMode } = useSelector(getThemeState);
  const language = useSelector(getLanguage);
  const uiPreferences = useSelector(getUIPreferences);
  const deviceProfile = useDeviceProfile();
  const t = useT();
  const connectionSettings = useSelector(
    connectionSettingsSlice.getConnectionSettingsState,
  );

  // Get actual backend connection status from UC2 slice - following Copilot Instructions
  const uc2State = useSelector(uc2Slice.getUc2State);
  const storageState = useSelector(getStorageState);
  const isBackendConnected = uc2State.backendConnected; // API reachable (enables UI)
  const isHardwareConnected = uc2State.uc2Connected; // Hardware connected

  const activeUsage = storageState.status.active_device?.usage || null;
  const diskUsagePercent =
    typeof activeUsage?.percent_used === "number"
      ? activeUsage.percent_used
      : null;
  const diskUsage =
    typeof diskUsagePercent === "number"
      ? `${diskUsagePercent.toFixed(1)}%`
      : null;

  // Developer Override: Allow access to all features when developer mode is active
  const allowAccess = isBackendConnected || isDeveloperMode;

  const handleClick = (event) => {
    setAnchorEl(event.currentTarget);
  };

  const handleClose = () => {
    setAnchorEl(null);
  };

  const [powerAction, setPowerAction] = useState(null); // key of POWER_ACTIONS
  const [powerMessage, setPowerMessage] = useState("");
  const runPowerAction = async () => {
    const action = POWER_ACTIONS[powerAction];
    setPowerAction(null);
    try {
      const result = await action.run();
      setPowerMessage(
        result?.status === "error"
          ? t("Not possible here: {message}", { message: result.message })
          : `${t(action.label)}: ${result?.status || result?.message || t("started")}`,
      );
    } catch (e) {
      // The connection drops while the host goes down; that is expected.
      setPowerMessage(`${t(action.label)}: ${t("request sent")} (${e.message})`);
    }
  };

  // Handle navigation items (close menu)
  const handleNavigationClick = (pluginName) => {
    handleClose();
    if (onNavigate) {
      onNavigate(pluginName);
    }
  };

  // Handle theme toggle (keep menu open)
  const handleThemeToggle = (event) => {
    event.stopPropagation(); // Prevent menu close
    dispatch(toggleTheme());
  };

  // Replay the first-run guided tour. The tour lives on the Live View, so we
  // navigate there first and then signal the OnboardingTour component to start.
  const handleStartTour = () => {
    handleClose();
    if (onNavigate) {
      onNavigate("LiveView");
    }
    dispatch(startTour());
  };

  // Check if connection settings are configured
  const hasConnectionSettings =
    connectionSettings.ip && connectionSettings.apiPort;

  // Helper function to get disk usage color based on percentage
  const getDiskUsageColor = (usage) => {
    if (!usage || usage === "Loading..." || usage.includes("Error"))
      return "default";
    const percentage = parseFloat(usage.replace("%", ""));
    if (percentage > 90) return "error";
    if (percentage > 75) return "warning";
    return "success";
  };

  return (
    <>
      <Tooltip
        title={
          isDeveloperMode
            ? t("Settings & Configuration (🔧 Developer Mode)")
            : t("Settings & Configuration")
        }
      >
        <IconButton
          color="inherit"
          onClick={handleClick}
          data-tour="settings-menu"
          sx={{
            ml: 1,
            // Developer mode glow effect
            ...(isDeveloperMode && {
              boxShadow: "0 0 8px rgba(255, 152, 0, 0.5)",
              backgroundColor: "rgba(255, 152, 0, 0.1)",
            }),
          }}
          aria-label={t("settings menu")}
        >
          <Badge
            color={
              isDeveloperMode
                ? "warning" // 🔧 Developer mode overrides status
                : isBackendConnected
                  ? "success"
                  : hasConnectionSettings
                    ? "error"
                    : "warning"
            }
            variant="dot"
            sx={{
              "& .MuiBadge-badge": {
                right: 2,
                top: 2,
                width: 8,
                height: 8,
              },
            }}
          >
            <Settings />
          </Badge>
        </IconButton>
      </Tooltip>

      <Menu
        anchorEl={anchorEl}
        open={open}
        onClose={handleClose}
        PaperProps={{
          elevation: 3,
          sx: {
            mt: 1.5,
            minWidth: 280, // Slightly wider to accommodate disk usage
            "& .MuiMenuItem-root": {
              px: 2,
              py: 1,
            },
          },
        }}
        transformOrigin={{ horizontal: "right", vertical: "top" }}
        anchorOrigin={{ horizontal: "right", vertical: "bottom" }}
      >
        {/* Enhanced Connection Status Header */}
        <Box sx={{ px: 2, py: 1.5, borderBottom: 1, borderColor: "divider" }}>
          <Typography variant="body2" color="text.secondary" gutterBottom>
            {t("ImSwitch Backend")}
          </Typography>

          {/* Connection Status */}
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
            <Chip
              label={
                isBackendConnected
                  ? isHardwareConnected
                    ? t("Connected")
                    : t("API Connected")
                  : hasConnectionSettings
                    ? t("Connection Failed")
                    : t("Not Configured")
              }
              color={
                isBackendConnected
                  ? isHardwareConnected
                    ? "success" // ✅ Full connection
                    : "warning" // 🟡 API only, no hardware
                  : hasConnectionSettings
                    ? "error" // ❌ Connection failed
                    : "warning" // ⚠️ Not configured
              }
              size="small"
              variant="outlined"
              sx={{
                height: 20,
                fontSize: "0.75rem",
                "& .MuiChip-label": { px: 1 },
              }}
            />
          </Box>

          {/* Connection Details */}
          {hasConnectionSettings && (
            <Typography
              variant="caption"
              color="text.secondary"
              sx={{ display: "block", mb: 1 }}
            >
              {connectionSettings.ip}:{connectionSettings.apiPort}/imswitch
            </Typography>
          )}
          {!hasConnectionSettings && (
            <Typography
              variant="caption"
              color="text.secondary"
              sx={{ display: "block", mb: 1 }}
            >
              {t("Click \"Backend Connection\" to configure")}
            </Typography>
          )}

          <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
            <Storage fontSize="inherit" color="action" />
            <Chip
              size="small"
              variant="outlined"
              label={
                isBackendConnected
                  ? storageState.hasReceivedSnapshot
                    ? (diskUsage ?? t("Disk usage unavailable"))
                    : t("Disk usage loading...")
                  : t("Disk usage unavailable")
              }
              color={getDiskUsageColor(diskUsage)}
              sx={{
                height: 20,
                fontSize: "0.75rem",
                "& .MuiChip-label": { px: 1 },
              }}
            />
          </Box>
        </Box>

        {/* Theme Toggle - Always available (local frontend state) */}
        <MenuItem onClick={handleThemeToggle}>
          <ListItemIcon>
            {isDarkMode ? (
              <LightMode fontSize="small" />
            ) : (
              <DarkMode fontSize="small" />
            )}
          </ListItemIcon>
          <ListItemText primary={t("Dark Mode")} />
          <Switch
            checked={isDarkMode}
            onChange={handleThemeToggle}
            size="small"
            onClick={(e) => e.stopPropagation()}
          />
        </MenuItem>

        {/* Language - frontend-only, persisted with the other UI preferences */}
        <MenuItem disableRipple onClick={(e) => e.stopPropagation()}>
          <ListItemIcon>
            <LanguageIcon fontSize="small" />
          </ListItemIcon>
          <ListItemText
            primary={t("Language")}
            secondary={language === "en" ? null : t("Pages not translated yet stay in English")}
          />
          <ToggleButtonGroup
            size="small"
            exclusive
            value={language}
            onChange={(e, value) => value && dispatch(setLanguage(value))}
          >
            {LANGUAGES.map((l) => (
              <ToggleButton
                key={l.code}
                value={l.code}
                sx={{ px: 1, py: 0.25, fontSize: "0.7rem" }}
              >
                {l.code.toUpperCase()}
              </ToggleButton>
            ))}
          </ToggleButtonGroup>
        </MenuItem>

        {/* UI size - frontend-only, kept per browser. Like the browser's zoom,
            but canvases are not zoomed, so clicks on the maps stay where they are. */}
        <MenuItem disableRipple onClick={(e) => e.stopPropagation()} sx={{ flexWrap: "wrap" }}>
          <ListItemIcon>
            <FormatSize fontSize="small" />
          </ListItemIcon>
          <ListItemText primary={`${t("UI size")} (%)`} />
          {/* eight sizes: a line of their own under the label */}
          <ToggleButtonGroup
            size="small"
            exclusive
            value={uiPreferences.uiScale || 1}
            onChange={(e, value) => value && dispatch(setUiScale(value))}
            aria-label={t("UI size")}
            sx={{ width: "100%", mt: 0.5 }}
          >
            {UI_SCALES.map((scale) => (
              <ToggleButton
                key={scale}
                value={scale}
                aria-label={`${Math.round(scale * 100)} %`}
                sx={{ flex: 1, px: 0.25, py: 0.25, fontSize: "0.7rem", minWidth: 0 }}
              >
                {Math.round(scale * 100)}
              </ToggleButton>
            ))}
          </ToggleButtonGroup>
        </MenuItem>

        {/* Touch UI - larger targets + stream-first layouts. "Auto" follows the
            device; force it on a kiosk that also has a mouse attached. */}
        <MenuItem disableRipple onClick={(e) => e.stopPropagation()}>
          <ListItemIcon>
            <TouchApp fontSize="small" />
          </ListItemIcon>
          <ListItemText
            primary={t("Touch UI")}
            secondary={
              uiPreferences.touchMode === "auto"
                ? deviceProfile.touchUI
                  ? t("Touchscreen detected")
                  : t("No touchscreen detected")
                : null
            }
            secondaryTypographyProps={{ fontSize: "0.7rem" }}
          />
          <TriStateToggle
            value={uiPreferences.touchMode}
            onChange={(v) => dispatch(setTouchMode(v))}
          />
        </MenuItem>

        {/* On-screen number pad for numeric fields (no OS keyboard on a Pi). */}
        <MenuItem disableRipple onClick={(e) => e.stopPropagation()}>
          <ListItemIcon>
            <Dialpad fontSize="small" />
          </ListItemIcon>
          <ListItemText primary={t("Number pad")} />
          <TriStateToggle
            value={uiPreferences.onScreenKeypad}
            onChange={(v) => dispatch(setOnScreenKeypad(v))}
          />
        </MenuItem>

        <Divider />

        {/* System: connection, ImSwitch & host, setup file, board firmware,
            WiFi and logs are tabs of one page. Until the backend answers only
            the connection tab works, so that is where it opens. */}
        <MenuItem
          onClick={() =>
            handleNavigationClick(
              isBackendConnected ? "SystemSettings" : "Connections",
            )
          }
        >
          <ListItemIcon>
            <Cable
              fontSize="small"
              color={
                isBackendConnected
                  ? "success"
                  : hasConnectionSettings
                    ? "error"
                    : "warning"
              }
            />
          </ListItemIcon>
          <ListItemText
            primary={t("System & connection")}
            secondary={
              isBackendConnected
                ? t("Connection, setup file, firmware, WiFi, logs")
                : hasConnectionSettings
                  ? t("Connection failed - check settings")
                  : t("Setup required")
            }
          />
        </MenuItem>

        {/* Motor Settings - Motor configuration per axis */}
        <MenuItem
          onClick={() => handleNavigationClick("MotorSettings")}
          disabled={!allowAccess}
          sx={{
            opacity: allowAccess ? 1 : 0.5,
            "&.Mui-disabled": {
              opacity: 0.5,
            },
          }}
        >
          <ListItemIcon>
            <Tune
              fontSize="small"
              color={allowAccess ? "inherit" : "disabled"}
            />
          </ListItemIcon>
          <ListItemText
            primary={t("Motor Settings")}
            secondary={
              allowAccess
                ? isDeveloperMode && !isBackendConnected
                  ? t("Stepsize, homing, TMC config (Developer Mode)")
                  : t("Stepsize, homing, TMC config")
                : t("Requires backend connection")
            }
          />
        </MenuItem>

        {/* Laser Settings - firmware PWM parameters per laser */}
        <MenuItem
          onClick={() => handleNavigationClick("LaserSettings")}
          disabled={!allowAccess}
          sx={{
            opacity: allowAccess ? 1 : 0.5,
            "&.Mui-disabled": {
              opacity: 0.5,
            },
          }}
        >
          <ListItemIcon>
            <Tune
              fontSize="small"
              color={allowAccess ? "inherit" : "disabled"}
            />
          </ListItemIcon>
          <ListItemText
            primary={t("Laser Settings")}
            secondary={
              allowAccess ? t("PWM max value, resolution, frequency") : t("Requires backend connection")
            }
          />
        </MenuItem>

        <Divider />

        {/* Developer Mode Toggle - Only visible when active */}
        {isDeveloperMode && (
          <MenuItem onClick={deactivateDeveloperMode}>
            <ListItemIcon>
              <Build fontSize="small" color="warning" />
            </ListItemIcon>
            <ListItemText
              primary={t("Developer Mode")}
              secondary={t("Click to deactivate (🔧 Active)")}
            />
          </MenuItem>
        )}

        {isDeveloperMode && <Divider />}

        {/* Start Intro Tour - Frontend-only guided tour (always available) */}
        <MenuItem onClick={handleStartTour}>
          <ListItemIcon>
            <School fontSize="small" />
          </ListItemIcon>
          <ListItemText
            primary={t("Start Intro Tour")}
            secondary={t("Replay the guided first-run tour")}
          />
        </MenuItem>

        <MenuItem onClick={() => handleNavigationClick("DesktopApp")}>
          <ListItemIcon>
            <DesktopWindows fontSize="small" color="primary" />
          </ListItemIcon>
          <ListItemText
            primary={t("Desktop App")}
            secondary={t("Install and uninstall PWA app")}
          />
        </MenuItem>

        <Divider />
        {Object.entries(POWER_ACTIONS).map(([key, action]) => (
          <MenuItem
            key={key}
            disabled={!isBackendConnected}
            onClick={() => {
              handleClose();
              setPowerAction(key);
            }}
          >
            <ListItemIcon>
              {key === "shutdown" ? (
                <PowerSettingsNew fontSize="small" color="error" />
              ) : (
                <RestartAlt fontSize="small" />
              )}
            </ListItemIcon>
            <ListItemText primary={t(action.label)} secondary={t(action.secondary)} />
          </MenuItem>
        ))}
        <Divider />

        {/* About - Always available (static information) */}
        <MenuItem onClick={() => handleNavigationClick("About")}>
          <ListItemIcon>
            <Info fontSize="small" />
          </ListItemIcon>
          <ListItemText
            primary={t("About ImSwitch")}
            secondary={t("Version & information")}
          />
        </MenuItem>
      </Menu>
      <ConfirmDialog
        open={Boolean(powerAction)}
        danger
        title={t(POWER_ACTIONS[powerAction]?.title)}
        text={t(POWER_ACTIONS[powerAction]?.text)}
        confirmLabel={t(POWER_ACTIONS[powerAction]?.label)}
        onCancel={() => setPowerAction(null)}
        onConfirm={runPowerAction}
      />
      <Snackbar
        open={Boolean(powerMessage)}
        autoHideDuration={8000}
        onClose={() => setPowerMessage("")}
        message={powerMessage}
      />
    </>
  );
};

export default SettingsMenu;
