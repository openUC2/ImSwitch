import React, { useState, useEffect, useMemo, useRef } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  IconButton,
  Badge,
  Popover,
  Box,
  Typography,
  List,
  ListItem,
  ListItemIcon,
  Button,
  Chip,
  CircularProgress,
  Divider,
  LinearProgress,
} from "@mui/material";
import {
  SdStorage as SdStorageIcon,
  CheckCircle as CheckCircleIcon,
  Close as CloseIcon,
  Eject as EjectIcon,
  OpenInNew as OpenInNewIcon,
  Folder as FolderIcon,
} from "@mui/icons-material";
import { setNotification } from "../state/slices/NotificationSlice";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";
import { getStorageState } from "../state/slices/StorageSlice";
import apiStorageControllerSetActivePath from "../backendapi/apiStorageControllerSetActivePath";
import apiStorageControllerTestWriteSpeed from "../backendapi/apiStorageControllerTestWriteSpeed";
import { useT } from "../i18n";

const formatSize = (bytes) => {
  if (typeof bytes !== "number") return "?";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / 1024 ** 2;
  return `${mb.toFixed(2)} MB`;
};

const getUsagePercent = (usage) => {
  if (!usage) return null;
  if (typeof usage.percent_used === "number") return usage.percent_used;
  if (
    typeof usage.used === "number" &&
    typeof usage.total === "number" &&
    usage.total > 0
  ) {
    return (usage.used / usage.total) * 100;
  }
  return null;
};

const errorText = (err) => {
  const detail = err?.response?.data?.detail;
  return typeof detail === "string" ? detail : err?.message || String(err);
};

// One storage device: how full it is, how fast it takes images, SELECT. A drive
// ImSwitch may not write to is shown with the reason and cannot be selected.
const StorageRow = ({ device, detail, Icon, switching, speed, testing, onSelect, onTest }) => {
  const t = useT();
  const isActive = Boolean(device.is_active);
  const isSwitching = switching === device.path;
  const usable = device.writable !== false;
  const percent = getUsagePercent(device.usage);
  const barColor = percent > 90 ? "error.main" : percent > 75 ? "warning.main" : "success.main";
  return (
    <ListItem
      sx={{
        mb: 0.5,
        display: "flex",
        alignItems: "center",
        gap: 1,
        p: 1,
        bgcolor: isActive ? "action.selected" : "transparent",
        borderRadius: 1,
        border: 1,
        borderColor: isActive ? "success.main" : "divider",
      }}
    >
      <ListItemIcon sx={{ minWidth: 32 }}>
        <Icon fontSize="small" color={isActive ? "success" : "action"} />
      </ListItemIcon>
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center", mb: 0.5 }}>
          <Typography variant="body2" sx={{ fontWeight: isActive ? "bold" : "normal" }} noWrap>
            {t(device.label)}
          </Typography>
          {device.usage && (
            <Typography variant="caption" color="text.secondary" sx={{ whiteSpace: "nowrap", ml: 1 }}>
              {formatSize(device.usage.used)} / {formatSize(device.usage.total)}
            </Typography>
          )}
        </Box>
        {typeof percent === "number" && (
          <LinearProgress
            variant="determinate"
            value={percent}
            sx={{
              height: 6,
              borderRadius: 1,
              bgcolor: "action.hover",
              "& .MuiLinearProgress-bar": { bgcolor: barColor },
            }}
          />
        )}
        {detail && (
          <Typography variant="caption" color="text.secondary" sx={{ mt: 0.25, display: "block" }}>
            {detail}
          </Typography>
        )}
        {device.note && (
          <Typography
            variant="caption"
            color={usable ? "text.secondary" : "warning.main"}
            sx={{ mt: 0.25, display: "block", overflowWrap: "anywhere" }}
          >
            {device.note}
          </Typography>
        )}
        {usable && (
          <Box sx={{ display: "flex", alignItems: "center", flexWrap: "wrap", columnGap: 1 }}>
            <Button
              size="small"
              onClick={() => onTest(device.path)}
              disabled={Boolean(testing)}
              sx={{ textTransform: "none", p: 0, minWidth: 0 }}
            >
              {testing === device.path ? t("Writing for 10 s…") : t("Test write speed")}
            </Button>
            {speed && (
              <Typography variant="caption" color="text.secondary">
                {t("{writeMBs} MB/s: a camera image ({imageMB} MB) takes {imageS} s, the slowest {slowestImageS} s", { writeMBs: speed.writeMBs, imageMB: speed.imageMB, imageS: speed.imageS, slowestImageS: speed.slowestImageS })}
              </Typography>
            )}
          </Box>
        )}
      </Box>
      {isActive ? (
        <Chip
          label={t("ACTIVE")}
          color="success"
          size="small"
          icon={<CheckCircleIcon fontSize="small" />}
          sx={{ fontWeight: "bold" }}
        />
      ) : (
        <Button
          variant="contained"
          color="primary"
          size="small"
          onClick={() => onSelect(device.path, true)}
          disabled={isSwitching || !usable}
          startIcon={isSwitching ? <CircularProgress size={12} /> : null}
        >
          {isSwitching ? t("Switching...") : t("SELECT")}
        </Button>
      )}
    </ListItem>
  );
};

/**
 * StorageButton Component
 *
 * Top bar button with auto-detection of external drives.
 * Shows badge with number of available drives and allows switching between them.
 * Note: Drives are automatically mounted by the OS. Use the admin panel for unmounting.
 *
 * @param {function} onStorageChange - Callback when storage location changes
 * @param {boolean} disabled - Disable button when backend is not connected
 */
const StorageButton = ({ onStorageChange, disabled = false }) => {
  const t = useT();
  const dispatch = useDispatch();
  const connectionSettings = useSelector(getConnectionSettingsState);
  const storageState = useSelector(getStorageState);
  const [anchorEl, setAnchorEl] = useState(null);
  const [error, setError] = useState(null);
  const [switching, setSwitching] = useState(null);
  const [previousDriveCount, setPreviousDriveCount] = useState(0);
  const [testing, setTesting] = useState(null); // path of the drive being tested
  const [speeds, setSpeeds] = useState({}); // path -> result of its last test
  const storageUsageAlertLevelRef = useRef(null);

  const open = Boolean(anchorEl);
  const storageStatus = storageState.status;
  const storageDevices = useMemo(
    () => storageStatus.storage_devices || [],
    [storageStatus.storage_devices],
  );
  const externalDrives = useMemo(
    () => storageStatus.external_devices || [],
    [storageStatus.external_devices],
  );
  const defaultDevice = storageStatus.default_device || null;
  const activeDevice = storageStatus.active_device || null;
  const isLoadingStorage = !storageState.hasReceivedSnapshot;

  const getUsageLevel = (percent) => {
    if (typeof percent !== "number") return "normal";
    if (percent >= 90) return "critical";
    if (percent >= 75) return "warning";
    return "normal";
  };

  const handleSelectDrive = async (drivePath, persist = true) => {
    const targetDevice = storageDevices.find(
      (device) => device.path === drivePath,
    );
    setSwitching(drivePath);
    setError(null);

    try {
      const result = await apiStorageControllerSetActivePath(
        drivePath,
        persist,
      );
      const newActivePath = result.active_path || drivePath;

      if (onStorageChange) {
        onStorageChange(newActivePath);
      }

      dispatch(
        setNotification({
          message:
            result.message ||
            (targetDevice?.is_internal
              ? t("Switched to internal storage")
              : t("Switched to external storage")),
          type: "success",
        }),
      );
    } catch (err) {
      console.error("Failed to switch drive:", err);
      setError(t("Failed to switch drive: {err}", { err: errorText(err) }));
    } finally {
      setSwitching(null);
    }
  };

  const handleTestSpeed = async (path) => {
    setTesting(path);
    setError(null);
    try {
      const result = await apiStorageControllerTestWriteSpeed(path);
      setSpeeds((all) => ({ ...all, [path]: result }));
    } catch (err) {
      setError(t("Speed test: {err}", { err: errorText(err) }));
    } finally {
      setTesting(null);
    }
  };

  // Handle button click
  const handleClick = (event) => {
    setAnchorEl(event.currentTarget);
  };

  const handleClose = () => {
    setAnchorEl(null);
    setError(null);
  };

  useEffect(() => {
    if (externalDrives.length > previousDriveCount && previousDriveCount > 0) {
      const newDrive = externalDrives[externalDrives.length - 1];
      dispatch(
        setNotification({
          message: t("New drive detected: {label}", { label: newDrive.label || newDrive.path }),
          type: "info",
        }),
      );
    }

    setPreviousDriveCount(externalDrives.length);
  }, [dispatch, externalDrives, previousDriveCount, t]);

  useEffect(() => {
    const usagePercent = getUsagePercent(activeDevice?.usage);
    const currentLevel = getUsageLevel(usagePercent);
    const previousLevel = storageUsageAlertLevelRef.current;

    if (previousLevel === currentLevel) {
      return;
    }

    storageUsageAlertLevelRef.current = currentLevel;

    if (currentLevel === "normal") {
      return;
    }

    const levelText = currentLevel === "critical" ? t("critical") : t("high");
    const severity = currentLevel === "critical" ? "warning" : "info";
    const storageLabel = activeDevice?.label || t("active storage");
    const usageText =
      typeof usagePercent === "number"
        ? `${usagePercent.toFixed(1)}%`
        : t("unknown");

    dispatch(
      setNotification({
        message: t("Storage usage {levelText} on {storageLabel} ({usageText} used).", { levelText, storageLabel, usageText }),
        type: severity,
      }),
    );
  }, [activeDevice, dispatch, t]);

  return (
    <>
      <IconButton
        onClick={handleClick}
        title={
          disabled
            ? t("Storage Management (Backend not connected)")
            : t("Storage Management")
        }
        size="small"
        disabled={disabled}
        sx={{ color: "inherit" }}
      >
        <Badge badgeContent={externalDrives.length} color="primary">
          <SdStorageIcon />
        </Badge>
      </IconButton>

      <Popover
        open={open}
        anchorEl={anchorEl}
        onClose={handleClose}
        anchorOrigin={{
          vertical: "bottom",
          horizontal: "right",
        }}
        transformOrigin={{
          vertical: "top",
          horizontal: "right",
        }}
      >
        <Box sx={{ width: 460, maxWidth: "calc(100vw - 32px)", maxHeight: "80vh", overflow: "auto" }}>
          {/* Header */}
          <Box
            sx={{
              p: 2,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              borderBottom: 1,
              borderColor: "divider",
            }}
          >
            <Typography
              variant="h6"
              sx={{ display: "flex", alignItems: "center", gap: 1 }}
            >
              <SdStorageIcon />{" "}{t("Select Storage")}
            </Typography>
            <Box>
              <IconButton size="small" onClick={handleClose}>
                <CloseIcon />
              </IconButton>
            </Box>
          </Box>

          {error && (
            <Box
              sx={{
                m: 2,
                p: 2,
                bgcolor: "error.main",
                color: "error.contrastText",
                borderRadius: 1,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <Typography variant="body2">{error}</Typography>
              <IconButton
                size="small"
                onClick={() => setError(null)}
                sx={{ color: "inherit" }}
              >
                <CloseIcon fontSize="small" />
              </IconButton>
            </Box>
          )}

          {/* Current Active Storage */}
          {storageState.hasReceivedSnapshot && (
            <Box
              sx={{
                p: 2,
                bgcolor: "primary.main",
                color: "primary.contrastText",
              }}
            >
              <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                <CheckCircleIcon fontSize="small" />
                <Typography variant="subtitle2" component="div">
                  {t("FileManager Base Directory")}
                </Typography>
              </Box>
              <Typography
                variant="body2"
                component="div"
                sx={{ mt: 1, fontFamily: "monospace", fontSize: "0.85rem" }}
              >
                {storageStatus.active_path || t("Not set")}
              </Typography>
              {activeDevice?.usage && (
                <Box sx={{ mt: 1, display: "flex", gap: 1 }}>
                  <Chip
                    label={t("Free: {free}", { free: formatSize(activeDevice.usage.free) })}
                    size="small"
                    sx={{
                      bgcolor: "rgba(255, 255, 255, 0.2)",
                      color: "inherit",
                    }}
                  />
                  <Chip
                    label={t("Total: {total}", { total: formatSize(activeDevice.usage.total) })}
                    size="small"
                    sx={{
                      bgcolor: "rgba(255, 255, 255, 0.2)",
                      color: "inherit",
                    }}
                  />
                </Box>
              )}
            </Box>
          )}

          <Divider />

          {/* External Drives */}
          <Box sx={{ p: 2 }}>
            {/* Unmount Warning */}
            <Box
              sx={{
                mb: 2,
                p: 1,
                bgcolor: (theme) =>
                  theme.palette.mode === "dark"
                    ? "rgba(255, 152, 0, 0.15)"
                    : "#fff3e0",
                borderRadius: 1,
                border: 1,
                borderColor: "warning.main",
                display: "flex",
                alignItems: "center",
                gap: 1,
              }}
            >
              <EjectIcon sx={{ color: "warning.main", fontSize: 20 }} />
              <Box sx={{ flex: 1 }}>
                <Typography
                  variant="caption"
                  sx={{
                    fontWeight: "bold",
                    color: (theme) =>
                      theme.palette.mode === "dark" ? "#ffa726" : "#e65100",
                    display: "block",
                    mb: 0.25,
                  }}
                >
                  {t("Before removing a drive:")}
                </Typography>
                <Typography
                  variant="caption"
                  sx={{
                    color: (theme) =>
                      theme.palette.mode === "dark"
                        ? "text.secondary"
                        : "#bf360c",
                    fontSize: "0.7rem",
                  }}
                >
                  {t("Unmount it in the Admin Panel first")}
                </Typography>
              </Box>
              <Button
                size="small"
                variant="contained"
                color="warning"
                onClick={() => {
                  const ip = connectionSettings.ip || "localhost";
                  const cleanIp = ip.replace(/^https?:\/\//, "");
                  window.open(
                    `http://${cleanIp}/admin/panel/storage/`,
                    "_blank",
                  );
                }}
                startIcon={<OpenInNewIcon fontSize="small" />}
                sx={{
                  whiteSpace: "nowrap",
                  fontSize: "0.75rem",
                  py: 0.5,
                  px: 1,
                }}
              >
                {t("Open Panel")}
              </Button>
            </Box>

            {/* Internal Storage */}
            <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: "bold" }}>
              {t("Internal Storage")}
            </Typography>

            {isLoadingStorage ? (
              <Box sx={{ display: "flex", justifyContent: "center", p: 2 }}>
                <CircularProgress size={24} />
              </Box>
            ) : defaultDevice ? (
              <List dense>
                <StorageRow
                  device={defaultDevice}
                  detail={defaultDevice.path}
                  Icon={FolderIcon}
                  switching={switching}
                  speed={speeds[defaultDevice.path]}
                  testing={testing}
                  onSelect={handleSelectDrive}
                  onTest={handleTestSpeed}
                />
              </List>
            ) : null}

            <Divider sx={{ my: 2 }} />

            {/* External Drives */}
            <Typography
              variant="subtitle2"
              sx={{ mb: 1.5, fontWeight: "bold" }}
            >
              {t("External Drives ({externalDrives})", { externalDrives: externalDrives.length })}
            </Typography>

            {isLoadingStorage ? (
              <Box sx={{ display: "flex", justifyContent: "center", p: 3 }}>
                <CircularProgress size={24} />
              </Box>
            ) : externalDrives.length === 0 ? (
              <Box sx={{ mt: 1, p: 2, textAlign: "center" }}>
                <Typography variant="body2" color="text.secondary">
                  {t("No external drives detected.")}
                </Typography>
              </Box>
            ) : (
              <List dense>
                {externalDrives.map((drive) => (
                  <StorageRow
                    key={drive.path}
                    device={drive}
                    detail={drive.filesystem === "unknown" ? "" : drive.filesystem}
                    Icon={SdStorageIcon}
                    switching={switching}
                    speed={speeds[drive.path]}
                    testing={testing}
                    onSelect={handleSelectDrive}
                    onTest={handleTestSpeed}
                  />
                ))}
              </List>
            )}
          </Box>
        </Box>
      </Popover>
    </>
  );
};

export default StorageButton;
