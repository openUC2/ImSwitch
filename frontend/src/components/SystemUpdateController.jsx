import React, { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { setNotification } from "../state/slices/NotificationSlice.js";
import apiUC2ConfigControllerListSerialPorts from "../backendapi/apiUC2ConfigControllerListSerialPorts";
import apiUC2ConfigControllerSetSerialConfig from "../backendapi/apiUC2ConfigControllerSetSerialConfig";
import apiUC2ConfigControllerGetBusStatus from "../backendapi/apiUC2ConfigControllerGetBusStatus";
import apiUC2ConfigControllerSetBusPower from "../backendapi/apiUC2ConfigControllerSetBusPower";
import apiUC2ConfigControllerGetFanState from "../backendapi/apiUC2ConfigControllerGetFanState";
import apiUC2ConfigControllerSetFanMode from "../backendapi/apiUC2ConfigControllerSetFanMode";
import apiUC2ConfigControllerGetBoardTemperature from "../backendapi/apiUC2ConfigControllerGetBoardTemperature";
import apiUC2ConfigControllerGetDisplayState from "../backendapi/apiUC2ConfigControllerGetDisplayState";
import apiUC2ConfigControllerSetDisplayEnabled from "../backendapi/apiUC2ConfigControllerSetDisplayEnabled";
import apiUC2ConfigControllerSetDisplayFlip from "../backendapi/apiUC2ConfigControllerSetDisplayFlip";
import apiUC2ConfigControllerUpdateDisplayDeviceName from "../backendapi/apiUC2ConfigControllerUpdateDisplayDeviceName";
import apiUC2ConfigControllerStartPalletUpgrade from "../backendapi/apiUC2ConfigControllerStartPalletUpgrade";
import apiUC2ConfigControllerGetPalletUpgradeStatus from "../backendapi/apiUC2ConfigControllerGetPalletUpgradeStatus";
import apiUC2ConfigControllerListPalletVersions from "../backendapi/apiUC2ConfigControllerListPalletVersions";
import {
  Autocomplete,
  Box,
  Typography,
  Card,
  CardContent,
  CardActions,
  Button,
  Alert,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Chip,
  Paper,
  Tooltip,
  Switch,
  FormControlLabel,
  Select,
  MenuItem,
  InputLabel,
  FormControl,
  TextField,
  CircularProgress,
  Divider,
  Slider,
  ToggleButton,
  ToggleButtonGroup,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  IconButton,
} from "@mui/material";
import {
  Memory,
  Warning,
  CheckCircle,
  Refresh,
  Build,
  Usb as UsbIcon,
  Bluetooth as BluetoothIcon,
  LightbulbOutlined as LedIcon,
  Bolt as BoltIcon,
  Air as AirIcon,
  Thermostat as ThermostatIcon,
  Monitor as DisplayIcon,
  ReportProblem as ReportProblemIcon,
  HelpOutline as HelpOutlineIcon,
  SystemUpdateAlt as SystemUpdateAltIcon,
} from "@mui/icons-material";

import FirmwareVersionsPanel from "./FirmwareVersionsPanel";
import FirmwareUpdateDialog from "./FirmwareUpdateDialog";

// Redux state management
import * as uc2Slice from "../state/slices/UC2Slice.js";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";

/**
 * System Update Controller
 * Handles firmware flashing as well as related UC2 device control and
 * status actions, including hardware control and LED matrix status updates.
 */
// Format a °C temperature value for display.
const fmtTemp = (v) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "—"
    : `${Number(v).toFixed(1)} °C`;

// Map an "ok" flag (bool or 0/1) to a Chip color; unknown -> default.
const tempOkColor = (ok) => (ok === false || ok === 0 ? "error" : "default");

const SystemUpdateController = () => {
  const dispatch = useDispatch();
  const uc2State = useSelector(uc2Slice.getUc2State);
  const uc2Connected = uc2State.uc2Connected; // Hardware connected
  const isBackendConnected = uc2State.backendConnected; // API reachable

  // Connection settings for direct API calls
  const { ip: hostIP, apiPort: hostPort } = useSelector(
    getConnectionSettingsState,
  );
  const base = `${hostIP}:${hostPort}/imswitch/api/UC2ConfigController`;
  const experimentBase = `${hostIP}:${hostPort}/imswitch/api/ExperimentController`;

  // UC2 Hardware Control toggle
  const [enableHardwareControl, setEnableHardwareControl] = useState(false);

  // Bluetooth pairing help dialog
  const [showBtPairingHelp, setShowBtPairingHelp] = useState(false);

  // --- USB serial override state (lives inside UC2 Hardware Control card) ---
  const [serialPorts, setSerialPorts] = useState([]);
  const [overridePort, setOverridePort] = useState("");
  const [overrideBaudrate, setOverrideBaudrate] = useState(115200);
  const [isLoadingPorts, setIsLoadingPorts] = useState(false);
  const [isApplyingSerial, setIsApplyingSerial] = useState(false);

  const loadSerialPorts = async () => {
    if (!isBackendConnected) return;
    try {
      setIsLoadingPorts(true);
      const ports = await apiUC2ConfigControllerListSerialPorts();
      setSerialPorts(Array.isArray(ports) ? ports : []);
    } catch (e) {
      dispatch(
        setNotification({
          message: "Failed to list serial ports: " + (e.message || e),
          type: "error",
        }),
      );
    } finally {
      setIsLoadingPorts(false);
    }
  };

  // Auto-load the port list the first time hardware control gets enabled,
  // so the user doesn't have to hunt for a refresh button.
  useEffect(() => {
    if (enableHardwareControl && isBackendConnected && serialPorts.length === 0) {
      loadSerialPorts();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enableHardwareControl, isBackendConnected]);

  const reconnectWithOverrides = async (persist) => {
    try {
      setIsApplyingSerial(true);
      const result = await apiUC2ConfigControllerSetSerialConfig(
        overridePort || null,
        Number(overrideBaudrate) || null,
        persist,
      );
      const ok = result?.status === "success";
      dispatch(
        setNotification({
          message: ok
            ? `ESP32 ${persist ? "saved & " : ""}reconnected (${result?.port || "auto-detected port"} @ ${result?.baudrate || "default"} baud)`
            : `Reconnect finished with status=${result?.status}, connected=${String(result?.connected)} — check backend logs.`,
          type: ok ? "success" : "warning",
        }),
      );
    } catch (e) {
      dispatch(
        setNotification({
          message: "setSerialConfig failed: " + (e.message || e),
          type: "error",
        }),
      );
    } finally {
      setIsApplyingSerial(false);
    }
  };

  // --- CAN-bus power & emergency-stop -------------------------------------
  // Bus/emergency status is signal-driven (sigBusStatusUpdate -> UC2Slice),
  // with an initial fetch on mount via getBusStatus.
  const busPower = uc2State.busPower; // 1=on, 0=off, null=unknown
  const busAvailable = uc2State.busAvailable;
  const emergencyActive = uc2State.emergencyActive;
  const emergencyInfo = uc2State.emergencyInfo;
  const [isSettingBusPower, setIsSettingBusPower] = useState(false);

  const refreshBusStatus = async () => {
    if (!isBackendConnected) return;
    try {
      const status = await apiUC2ConfigControllerGetBusStatus();
      if (status && typeof status === "object") {
        dispatch(uc2Slice.setBusStatus(status));
      }
    } catch (e) {
      // non-fatal: status simply stays unknown
      console.error("getBusStatus failed:", e);
    }
  };

  const handleToggleBusPower = async (enable) => {
    setIsSettingBusPower(true);
    try {
      const res = await apiUC2ConfigControllerSetBusPower(enable);
      if (res?.status === "success") {
        dispatch(uc2Slice.setBusPower(res.power));
        dispatch(
          setNotification({
            message: `CAN-bus power turned ${enable ? "ON" : "OFF"}`,
            type: "success",
          }),
        );
      } else {
        dispatch(
          setNotification({
            message: `Failed to set bus power: ${res?.message || "unknown error"}`,
            type: "error",
          }),
        );
      }
      // Re-read availability (E-stop may keep the bus down even when powered).
      refreshBusStatus();
    } catch (e) {
      dispatch(
        setNotification({
          message: "setBusPower failed: " + (e.message || e),
          type: "error",
        }),
      );
    } finally {
      setIsSettingBusPower(false);
    }
  };

  // --- Fan control --------------------------------------------------------
  const [fanMode, setFanMode] = useState("auto"); // 'auto' | 'manual' | 'off'
  const [fanWiper, setFanWiper] = useState(64); // 0-127 PWM wiper (manual mode)
  const [fanRpm, setFanRpm] = useState(null);
  const [fanTempC, setFanTempC] = useState(null);
  const [isSettingFan, setIsSettingFan] = useState(false);

  const refreshFanState = async () => {
    if (!isBackendConnected) return;
    try {
      const fan = await apiUC2ConfigControllerGetFanState();
      if (fan && typeof fan === "object") {
        if (fan.mode) setFanMode(fan.mode);
        if (fan.wiper !== undefined && fan.wiper !== null)
          setFanWiper(fan.wiper);
        setFanRpm(fan.rpm ?? null);
        setFanTempC(fan.tempC ?? null);
      }
    } catch (e) {
      console.error("getFanState failed:", e);
    }
  };

  const applyFanMode = async (mode, wiper) => {
    setIsSettingFan(true);
    try {
      await apiUC2ConfigControllerSetFanMode(
        mode,
        mode === "manual" ? wiper : null,
      );
      setFanMode(mode);
      // Give the firmware a moment to apply, then read back rpm/wiper.
      setTimeout(refreshFanState, 500);
    } catch (e) {
      dispatch(
        setNotification({
          message: "setFanMode failed: " + (e.message || e),
          type: "error",
        }),
      );
    } finally {
      setIsSettingFan(false);
    }
  };

  const handleFanModeChange = (event, newMode) => {
    if (!newMode) return; // ignore deselect
    applyFanMode(newMode, fanWiper);
  };

  // --- Status display (0.91" OLED on the CAN-HAT master) -------------------
  // {} = firmware without display module; present=0 = module there, no panel found
  const [displayState, setDisplayState] = useState({});
  const [isSettingDisplay, setIsSettingDisplay] = useState(false);

  const refreshDisplayState = async () => {
    if (!isBackendConnected) return;
    try {
      const d = await apiUC2ConfigControllerGetDisplayState();
      setDisplayState(d && typeof d === "object" ? d : {});
    } catch (e) {
      console.error("getDisplayState failed:", e);
    }
  };

  // Run one display action, then read the state back from the ESP32.
  const runDisplayAction = async (label, action) => {
    setIsSettingDisplay(true);
    try {
      const result = await action();
      if (result?.status === "error") throw new Error(result.message);
      setTimeout(refreshDisplayState, 300);
    } catch (e) {
      dispatch(
        setNotification({
          message: label + " failed: " + (e.message || e),
          type: "error",
        }),
      );
    } finally {
      setIsSettingDisplay(false);
    }
  };

  const handleDisplayEnabled = (event) =>
    runDisplayAction("Display on/off", () =>
      apiUC2ConfigControllerSetDisplayEnabled(event.target.checked),
    );

  const handleDisplayFlip = (event) =>
    runDisplayAction("Display rotation", () =>
      apiUC2ConfigControllerSetDisplayFlip(event.target.checked),
    );

  const handleSendDeviceName = () =>
    runDisplayAction("Sending the device name", async () => {
      const result = await apiUC2ConfigControllerUpdateDisplayDeviceName();
      if (result?.status === "success" && !result.name) {
        dispatch(
          setNotification({
            message: "The device name could not be determined on this machine.",
            type: "warning",
          }),
        );
      }
      return result;
    });

  // --- Board temperature polling (every 10s while enabled) ----------------
  const [tempPollingEnabled, setTempPollingEnabled] = useState(false);
  const [temperature, setTemperature] = useState(null);

  const fetchTemperature = async () => {
    try {
      const t = await apiUC2ConfigControllerGetBoardTemperature();
      if (t && typeof t === "object") setTemperature(t);
    } catch (e) {
      console.error("getBoardTemperature failed:", e);
    }
  };

  // Fetch bus + fan state once whenever the backend becomes reachable.
  useEffect(() => {
    if (isBackendConnected) {
      refreshBusStatus();
      refreshFanState();
      refreshDisplayState();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isBackendConnected]);

  // Poll the board temperature every 10s while the user keeps it enabled.
  useEffect(() => {
    if (!tempPollingEnabled || !isBackendConnected) return undefined;
    fetchTemperature(); // immediate first read
    const id = setInterval(fetchTemperature, 10000);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tempPollingEnabled, isBackendConnected]);

  // --- OS update: Forklift pallet upgrade (EXPERIMENTAL) ------------------
  // state is systemd's ActiveState of the host unit: "activating" while it runs.
  const [palletUpgrade, setPalletUpgrade] = useState({ state: "", log: "" });
  // Version to switch to: a branch, tag or commit of github.com/openUC2/os-rpi.
  // Empty = the pallet's stored upgrade query (what `forklift plt upgrade` uses).
  const [palletVersion, setPalletVersion] = useState("");
  const [palletVersions, setPalletVersions] = useState({ branches: [], tags: [] });
  const palletVersioning = palletUpgrade.versioning || {};
  // "github.com/openUC2/os-rpi@beniroquai-patch-1" -> "beniroquai-patch-1"
  const storedPalletVersion = (palletVersioning["upgrade-source"] || "").split("@")[1] || "";
  const palletVersionOptions = [
    ...new Set(["edge", storedPalletVersion, ...palletVersions.branches].filter(Boolean)),
    ...palletVersions.tags,
  ];
  const palletCommand = palletVersion.trim()
    ? `forklift plt upgrade --force --allow-downgrade --set-upgrade-query @${palletVersion.trim()} && forklift stage apply`
    : "forklift plt upgrade --force && forklift stage apply";

  const refreshPalletVersions = async () => {
    try {
      const res = await apiUC2ConfigControllerListPalletVersions();
      if (res?.status === "success") setPalletVersions(res);
    } catch (e) {
      // offline: the field still takes any branch, tag or commit by hand
    }
  };

  const refreshPalletUpgrade = async () => {
    try {
      setPalletUpgrade(await apiUC2ConfigControllerGetPalletUpgradeStatus());
    } catch (e) {
      // expected while the upgrade restarts the ImSwitch container
    }
  };

  const handleStartPalletUpgrade = async () => {
    if (
      !window.confirm(
        `Upgrade the OS software now (${palletCommand})? ImSwitch restarts during the upgrade and running acquisitions are interrupted.`,
      )
    )
      return;
    try {
      const res = await apiUC2ConfigControllerStartPalletUpgrade(
        palletVersion.trim(),
      );
      if (res?.status === "started") {
        setPalletUpgrade({ state: "activating", log: "" });
      } else {
        dispatch(
          setNotification({
            message: "Could not start the upgrade: " + (res?.message || "unknown error"),
            type: "error",
          }),
        );
      }
    } catch (e) {
      dispatch(
        setNotification({
          message: "startPalletUpgrade failed: " + (e.message || e),
          type: "error",
        }),
      );
    }
  };

  // Read the status once, then every 3 s while the upgrade runs.
  useEffect(() => {
    if (!isBackendConnected) return;
    refreshPalletUpgrade();
    refreshPalletVersions();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isBackendConnected]);
  useEffect(() => {
    if (palletUpgrade.state !== "activating") return undefined;
    const id = setInterval(refreshPalletUpgrade, 3000);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [palletUpgrade.state]);

  // LED status control
  const [ledStatus, setLedStatus] = useState("idle");
  const [isSettingLed, setIsSettingLed] = useState(false);

  const handleSetLedStatus = async (status) => {
    setIsSettingLed(true);
    try {
      const url = `${experimentBase}/set_led_status?status=${encodeURIComponent(status)}`;
      await callEndpoint(url);
      setLedStatus(status);
    } finally {
      setIsSettingLed(false);
    }
  };

  // Direct API call helper
  const callEndpoint = async (url) => {
    try {
      const response = await fetch(url, { method: "GET" });
      if (!response.ok) {
        console.error(
          `API call failed: ${response.status} ${response.statusText}`,
        );
      } else {
        const data = await response.json();
        console.log("API response:", data);
      }
    } catch (e) {
      console.error("API call error:", e);
    }
  };

  // Wizard state
  const [showFirmwareUpdate, setShowFirmwareUpdate] = React.useState(false);

  // Mock firmware flash (future API integration)
  const handleFirmwareFlash = async () => {
    window.open("https://youseetoo.github.io", "_blank");
    console.log("Flashing firmware...");
  };

  return (
    <Box sx={{ p: 3, maxWidth: 800, mx: "auto" }}>
      {/* Header */}
      <Box sx={{ mb: 3 }}>
        <Typography variant="h4" gutterBottom>
          Firmware updates
        </Typography>
      </Box>

      {/* Connection Status Alert */}
      {!isBackendConnected && (
        <Alert severity="warning" sx={{ mb: 3 }}>
          <Typography variant="body2">
            Backend connection required for system updates. Please configure
            connection in Settings.
          </Typography>
        </Alert>
      )}

      {/* Firmware Update Card */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <Memory color="secondary" />
            <Typography variant="h6">Device Firmware</Typography>
          </Box>

          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Flash new firmware to connected microscopy devices.
          </Typography>

          {/* Firmware Status */}
          <Paper sx={{ p: 2, bgcolor: "background.default", mb: 2 }}>
            <List dense>
              <ListItem>
                <ListItemIcon>
                  <Memory fontSize="small" />
                </ListItemIcon>
                <ListItemText
                  primary="Device Firmware"
                  secondary="UC2 ESP32 - Version detection pending"
                />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  {isBackendConnected ? (
                    <CheckCircle fontSize="small" color="success" />
                  ) : (
                    <Warning fontSize="small" color="warning" />
                  )}
                </ListItemIcon>
                <ListItemText
                  primary="Connection Status"
                  secondary={
                    isBackendConnected
                      ? "Ready for firmware operations"
                      : "Backend connection required"
                  }
                />
              </ListItem>
            </List>
          </Paper>
        </CardContent>

        <CardActions>
          <Button
            startIcon={<Memory />}
            onClick={handleFirmwareFlash}
            disabled={!isBackendConnected}
          >
            Flash New Firmware
          </Button>
          <Tooltip title="Coming soon: Automatic firmware detection">
            <span>
              <Button startIcon={<Refresh />} disabled={true}>
                Detect Firmware
              </Button>
            </span>
          </Tooltip>
        </CardActions>
      </Card>

      {/* UC2 Hardware Control Card */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 3 }}>
            <Memory color="primary" />
            <Typography variant="h6">UC2 Hardware Control</Typography>
            <Chip
              label={uc2Connected ? "ESP32 Connected" : "ESP32 Disconnected"}
              color={uc2Connected ? "success" : "error"}
              size="small"
              variant="outlined"
            />
          </Box>

          <FormControlLabel
            control={
              <Switch
                checked={enableHardwareControl}
                onChange={(e) => setEnableHardwareControl(e.target.checked)}
              />
            }
            label="Enable UC2 hardware control"
            sx={{ mb: 2 }}
          />

          <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
            <Button
              variant="contained"
              disabled={!enableHardwareControl || !isBackendConnected}
              onClick={() => callEndpoint(`${base}/reconnect`)}
            >
              Reconnect UC2 Board
            </Button>

            <Button
              variant="contained"
              color="warning"
              disabled={!enableHardwareControl || !isBackendConnected}
              onClick={() => callEndpoint(`${base}/espRestart`)}
            >
              Force Restart ESP
            </Button>

            <Button
              variant="contained"
              color="info"
              startIcon={<BluetoothIcon />}
              disabled={!enableHardwareControl || !isBackendConnected}
              onClick={() => callEndpoint(`${base}/btpairing`)}
            >
              Bluetooth Pairing
            </Button>
            <Tooltip title="How do I pair a PS4/PS5 controller?">
              <IconButton
                size="small"
                onClick={() => setShowBtPairingHelp(true)}
              >
                <HelpOutlineIcon fontSize="small" />
              </IconButton>
            </Tooltip>
          </Box>

          {/* USB connection override */}
          <Divider sx={{ my: 3 }} />
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
            <UsbIcon color="action" fontSize="small" />
            <Typography variant="subtitle2">
              USB Connection Override
            </Typography>
          </Box>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Override the serial port and/or baudrate the backend uses to talk
            to the ESP32. Leave the port empty to keep the value from the
            setup JSON. <strong>Reconnect &amp; Save</strong> persists the
            change; <strong>Reconnect (session only)</strong> applies it
            without writing to disk.
          </Typography>

          <Box
            sx={{
              display: "grid",
              gridTemplateColumns: { xs: "1fr", sm: "2fr 1fr" },
              gap: 2,
              alignItems: "start",
              mb: 2,
            }}
          >
            <TextField
              select
              size="small"
              label="Serial Port"
              value={overridePort}
              onChange={(e) => setOverridePort(e.target.value)}
              disabled={!enableHardwareControl || !isBackendConnected}
              helperText={
                serialPorts.length === 0
                  ? "Click 'Refresh Ports' to populate"
                  : `${serialPorts.length} port(s) detected`
              }
              fullWidth
            >
              <MenuItem value="">(keep current)</MenuItem>
              {serialPorts.map((p) => (
                <MenuItem key={p.device} value={p.device}>
                  {p.device}
                  {p.description ? ` — ${p.description}` : ""}
                </MenuItem>
              ))}
            </TextField>

            <TextField
              select
              size="small"
              label="Baudrate"
              value={overrideBaudrate}
              onChange={(e) =>
                setOverrideBaudrate(Number(e.target.value) || 115200)
              }
              disabled={!enableHardwareControl || !isBackendConnected}
              fullWidth
            >
              <MenuItem value={115200}>115200 (default)</MenuItem>
              <MenuItem value={230400}>230400</MenuItem>
              <MenuItem value={460800}>460800</MenuItem>
              <MenuItem value={921600}>921600</MenuItem>
            </TextField>
          </Box>

          <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
            <Button
              variant="outlined"
              size="small"
              startIcon={
                isLoadingPorts ? <CircularProgress size={16} /> : <Refresh />
              }
              onClick={loadSerialPorts}
              disabled={
                !enableHardwareControl ||
                !isBackendConnected ||
                isLoadingPorts
              }
            >
              Refresh Ports
            </Button>
            <Button
              variant="contained"
              size="small"
              onClick={() => reconnectWithOverrides(true)}
              disabled={
                !enableHardwareControl ||
                !isBackendConnected ||
                isApplyingSerial
              }
              startIcon={
                isApplyingSerial ? <CircularProgress size={16} /> : undefined
              }
            >
              Reconnect &amp; Save
            </Button>
            <Button
              variant="text"
              size="small"
              onClick={() => reconnectWithOverrides(false)}
              disabled={
                !enableHardwareControl ||
                !isBackendConnected ||
                isApplyingSerial
              }
            >
              Reconnect (session only)
            </Button>
          </Box>
        </CardContent>
      </Card>

      {/* CAN-Bus Power & Emergency Stop Card */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <BoltIcon color="primary" />
            <Typography variant="h6">
              CAN-Bus Power &amp; Emergency Stop
            </Typography>
            <Chip
              label={
                busPower === 1
                  ? "Power ON"
                  : busPower === 0
                    ? "Power OFF"
                    : "Power ?"
              }
              color={
                busPower === 1
                  ? "success"
                  : busPower === 0
                    ? "default"
                    : "warning"
              }
              size="small"
              variant="outlined"
            />
            <Chip
              label={busAvailable ? "Bus Available" : "Bus Unavailable"}
              color={busAvailable ? "success" : "error"}
              size="small"
              variant="outlined"
            />
          </Box>

          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Control the high-current power that feeds the CAN-bus slave boards
            (motors, lasers, LEDs). When the hardware emergency-stop button is
            pressed the bus is cut and reported as unavailable.
          </Typography>

          {emergencyActive && (
            <Alert
              severity="error"
              icon={<ReportProblemIcon />}
              sx={{ mb: 2 }}
            >
              <Typography variant="body2">
                <strong>Emergency stop active.</strong>{" "}
                {emergencyInfo?.msg ||
                  "Release the E-stop button to restore bus power."}
              </Typography>
            </Alert>
          )}

          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 2,
              flexWrap: "wrap",
            }}
          >
            <FormControlLabel
              control={
                <Switch
                  checked={busPower === 1}
                  onChange={(e) => handleToggleBusPower(e.target.checked)}
                  disabled={!isBackendConnected || isSettingBusPower}
                />
              }
              label={busPower === 1 ? "Bus power ON" : "Bus power OFF"}
            />
            {isSettingBusPower && <CircularProgress size={18} />}
            <Button
              variant="outlined"
              size="small"
              startIcon={<Refresh />}
              onClick={refreshBusStatus}
              disabled={!isBackendConnected}
            >
              Refresh Status
            </Button>
          </Box>
        </CardContent>
      </Card>

      {/* Fan & Temperature Card */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <AirIcon color="primary" />
            <Typography variant="h6">Fan &amp; Temperature</Typography>
            {fanRpm !== null && fanRpm !== undefined && (
              <Chip label={`${fanRpm} rpm`} size="small" variant="outlined" />
            )}
            {fanTempC !== null && fanTempC !== undefined && (
              <Chip
                label={`Fan sensor: ${fmtTemp(fanTempC)}`}
                size="small"
                variant="outlined"
              />
            )}
          </Box>

          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Control the cooling fan. <strong>Auto</strong> drives the fan from
            the onboard temperature curve, <strong>Manual</strong> holds a
            fixed speed, and <strong>Off</strong> disables it.
          </Typography>

          <ToggleButtonGroup
            value={fanMode}
            exclusive
            onChange={handleFanModeChange}
            size="small"
            disabled={!isBackendConnected || isSettingFan}
            sx={{ mb: 2 }}
          >
            <ToggleButton value="auto">Auto</ToggleButton>
            <ToggleButton value="manual">Manual</ToggleButton>
            <ToggleButton value="off">Off</ToggleButton>
          </ToggleButtonGroup>

          {fanMode === "manual" && (
            <Box sx={{ px: 1, mb: 1, maxWidth: 360 }}>
              <Typography variant="body2" gutterBottom>
                Fan speed (wiper): {fanWiper} / 127
              </Typography>
              <Slider
                value={fanWiper}
                min={0}
                max={127}
                step={1}
                valueLabelDisplay="auto"
                onChange={(e, v) => setFanWiper(v)}
                onChangeCommitted={(e, v) => applyFanMode("manual", v)}
                disabled={!isBackendConnected || isSettingFan}
              />
            </Box>
          )}

          <Divider sx={{ my: 2 }} />

          {/* Board temperature polling */}
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
            <ThermostatIcon color="action" fontSize="small" />
            <Typography variant="subtitle2">Board Temperature</Typography>
          </Box>

          <FormControlLabel
            control={
              <Switch
                checked={tempPollingEnabled}
                onChange={(e) => setTempPollingEnabled(e.target.checked)}
                disabled={!isBackendConnected}
              />
            }
            label="Poll temperature every 10 s"
          />

          {tempPollingEnabled && (
            <Paper sx={{ p: 2, mt: 1, bgcolor: "background.default" }}>
              {temperature ? (
                <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
                  <Chip
                    label={`PCB: ${fmtTemp(temperature.pcb)}`}
                    color={tempOkColor(temperature.pcb_ok)}
                    size="small"
                    variant="outlined"
                  />
                  <Chip
                    label={`Air: ${fmtTemp(temperature.air)}`}
                    color={tempOkColor(temperature.air_ok)}
                    size="small"
                    variant="outlined"
                  />
                  <Chip
                    label={`ESP: ${fmtTemp(temperature.esp)}`}
                    size="small"
                    variant="outlined"
                  />
                </Box>
              ) : (
                <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                  <CircularProgress size={16} />
                  <Typography variant="body2" color="text.secondary">
                    Reading temperature…
                  </Typography>
                </Box>
              )}
            </Paper>
          )}
        </CardContent>
      </Card>

      {/* Status Display Card (only when the firmware has the display module) */}
      {displayState && Object.keys(displayState).length > 0 && (
        <Card sx={{ mb: 3 }}>
          <CardContent>
            <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
              <DisplayIcon color="primary" />
              <Typography variant="h6">Status Display</Typography>
              <Chip
                label={displayState.present ? "OLED detected" : "no OLED found"}
                color={displayState.present ? "success" : "default"}
                size="small"
                variant="outlined"
              />
              {displayState.name && (
                <Chip label={displayState.name} size="small" variant="outlined" />
              )}
            </Box>

            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              The small OLED on the CAN HAT shows the firmware version at
              power-up, then this device&apos;s name (its Wi-Fi name) and the
              current experiment step. Turning it off switches the panel
              completely dark; the setting is kept on the ESP32.
            </Typography>

            <Box sx={{ display: "flex", flexDirection: "column", mb: 1 }}>
              <FormControlLabel
                control={
                  <Switch
                    checked={Boolean(displayState.on)}
                    onChange={handleDisplayEnabled}
                    disabled={!isBackendConnected || isSettingDisplay}
                  />
                }
                label="Display on"
              />
              <FormControlLabel
                control={
                  <Switch
                    checked={Boolean(displayState.flip)}
                    onChange={handleDisplayFlip}
                    disabled={!isBackendConnected || isSettingDisplay}
                  />
                }
                label="Rotate picture by 180°"
              />
            </Box>
          </CardContent>
          <CardActions>
            <Button
              size="small"
              onClick={handleSendDeviceName}
              disabled={!isBackendConnected || isSettingDisplay}
            >
              Send device name
            </Button>
            <Button
              size="small"
              startIcon={<Refresh />}
              onClick={refreshDisplayState}
              disabled={!isBackendConnected || isSettingDisplay}
            >
              Refresh
            </Button>
          </CardActions>
        </Card>
      )}

      {/* LED Matrix Status Card */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <LedIcon color="primary" />
            <Typography variant="h6">LED Matrix Status</Typography>
            <Chip
              label={isBackendConnected ? "Available" : "Disconnected"}
              color={isBackendConnected ? "success" : "error"}
              size="small"
              variant="outlined"
            />
          </Box>

          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Override the LED matrix status indicator on the connected device.
          </Typography>

          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 2,
              flexWrap: "wrap",
            }}
          >
            <FormControl size="small" sx={{ minWidth: 180 }}>
              <InputLabel id="led-status-label">Status</InputLabel>
              <Select
                labelId="led-status-label"
                value={ledStatus}
                label="Status"
                onChange={(e) => setLedStatus(e.target.value)}
                disabled={!isBackendConnected}
              >
                <MenuItem value="idle">Idle</MenuItem>
                <MenuItem value="rainbow">Rainbow (Busy)</MenuItem>
                <MenuItem value="error">Error</MenuItem>
                <MenuItem value="scanning">Scanning</MenuItem>
                <MenuItem value="done">Done</MenuItem>
                <MenuItem value="on">On</MenuItem>
                <MenuItem value="off">Off</MenuItem>
              </Select>
            </FormControl>

            <Button
              variant="contained"
              startIcon={<LedIcon />}
              onClick={() => handleSetLedStatus(ledStatus)}
              disabled={!isBackendConnected || isSettingLed}
            >
              {isSettingLed ? "Setting..." : "Apply"}
            </Button>
          </Box>
        </CardContent>
      </Card>

      {/* Firmware: versions of all boards + one "Update firmware" (CAN bus or USB cable) */}
      <Card sx={{ mt: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <Build color="primary" />
            <Typography variant="h6">Firmware</Typography>
          </Box>

          <FirmwareVersionsPanel disabled={!uc2Connected} />

          <Button
            variant="contained"
            onClick={() => setShowFirmwareUpdate(true)}
            startIcon={<Build />}
            size="large"
            fullWidth
          >
            Update firmware…
          </Button>
          {!uc2Connected && (
            <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
              No board connected: only updating over a USB cable is available.
            </Typography>
          )}
        </CardContent>
      </Card>

      {/* OS update: Forklift pallet (EXPERIMENTAL) */}
      <Card sx={{ mt: 3 }}>
        <CardContent>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <SystemUpdateAltIcon color="primary" />
            <Typography variant="h6">
              Operating System Update (experimental)
            </Typography>
          </Box>

          <Alert severity="warning" sx={{ mb: 2 }}>
            <Typography variant="body2" sx={{ mb: 1 }}>
              <strong>Highly experimental.</strong> This button upgrades the
              openUC2 OS software (the Forklift pallet) on the Raspberry Pi.
              ImSwitch restarts during the upgrade, so this page loses its
              connection for a while.
            </Typography>
            <Typography variant="body2">
              It is better to run the command yourself: in the Cockpit terminal
              (<code>/admin/cockpit/</code> on this machine), or connect to the
              microscope over Wi-Fi/Ethernet and run{" "}
              <code>ssh pi@192.168.4.1</code>.
            </Typography>
          </Alert>

          {palletVersioning["upgrade-source"] ? (
            <Box sx={{ mb: 2 }}>
              {[
                ["Running", palletVersioning.current],
                ["After the next reboot", palletVersioning.pending],
                ["Local pallet", palletVersioning.pallet],
                ["Stored upgrade query", palletVersioning["upgrade-source"]],
              ]
                .filter(([, value]) => value)
                .map(([label, value]) => (
                  <Typography key={label} variant="body2">
                    {label}: <code>{value}</code>
                  </Typography>
                ))}
            </Box>
          ) : (
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              The pallet version of this machine is unknown (this OS version
              does not share it with ImSwitch yet).
            </Typography>
          )}

          <Autocomplete
            freeSolo
            options={palletVersionOptions}
            groupBy={(option) =>
              palletVersions.tags.includes(option) ? "Release tags" : "Branches"
            }
            inputValue={palletVersion}
            onInputChange={(event, value) => setPalletVersion(value || "")}
            sx={{ mb: 2, maxWidth: 480 }}
            renderInput={(params) => (
              <TextField
                {...params}
                size="small"
                label="Version (branch, tag or commit)"
                placeholder={
                  storedPalletVersion
                    ? `empty = stored query (${storedPalletVersion})`
                    : "empty = stored upgrade query"
                }
                helperText="Pick e.g. edge to leave a branch that no longer exists. Changes to OS files apply after a reboot."
                InputLabelProps={{ shrink: true }}
              />
            )}
          />

          <Paper
            component="pre"
            sx={{ p: 1.5, mb: 2, bgcolor: "background.default", fontSize: 13, whiteSpace: "pre-wrap" }}
          >
            {palletCommand}
          </Paper>

          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 1 }}>
            <Button
              variant="contained"
              color="warning"
              onClick={handleStartPalletUpgrade}
              disabled={
                !isBackendConnected || palletUpgrade.state === "activating"
              }
            >
              Upgrade pallet
            </Button>
            {palletUpgrade.state === "activating" && (
              <CircularProgress size={18} />
            )}
            {palletUpgrade.state && (
              <Typography variant="body2" color="text.secondary">
                Status: {palletUpgrade.state}
              </Typography>
            )}
          </Box>

          {palletUpgrade.log && (
            <Paper
              component="pre"
              sx={{
                p: 1.5,
                maxHeight: 320,
                overflow: "auto",
                whiteSpace: "pre-wrap",
                fontSize: 12,
                bgcolor: "background.default",
              }}
            >
              {palletUpgrade.log}
            </Paper>
          )}
        </CardContent>
      </Card>

      {/* Bluetooth Pairing Help Dialog */}
      <Dialog
        open={showBtPairingHelp}
        onClose={() => setShowBtPairingHelp(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>Pairing a PS4/PS5 Controller</DialogTitle>
        <DialogContent dividers>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Put the controller into pairing mode, then press{" "}
            <strong>Bluetooth Pairing</strong> above so the ESP32 can find it:
          </Typography>
          <List dense sx={{ mb: 2 }}>
            <ListItem>
              <ListItemText primary="1. Hold the PS button and the Share/Create button together until the light bar starts flashing rapidly." />
            </ListItem>
            <ListItem>
              <ListItemText primary="2. Click Bluetooth Pairing on this page while the controller is still flashing." />
            </ListItem>
            <ListItem>
              <ListItemText primary="3. Once paired, the light bar turns solid — the controller will reconnect automatically next time." />
            </ListItem>
          </List>
          <Box
            component="img"
            src={`${process.env.PUBLIC_URL}/assets/ps4-bluetooth-pairing.svg`}
            alt="PS4 controller Bluetooth pairing steps"
            sx={{
              width: "100%",
              borderRadius: 1,
              border: "1px solid",
              borderColor: "divider",
            }}
          />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setShowBtPairingHelp(false)}>Close</Button>
        </DialogActions>
      </Dialog>

      {showFirmwareUpdate && (
        <FirmwareUpdateDialog
          open
          canAvailable={uc2Connected}
          onClose={() => setShowFirmwareUpdate(false)}
        />
      )}
    </Box>
  );
};

export default SystemUpdateController;
