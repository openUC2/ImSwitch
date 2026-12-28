// The controls that are needed all the time, right at the live image: brightness, raw or JPEG,
// detail window, camera region, focus, light. Which of them are shown is the user's choice (the
// sliders button) and is kept in the browser.
import React, { useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box, Button, Checkbox, Chip, Divider, IconButton, ListItemText, Menu, MenuItem, Popover, Tooltip,
} from "@mui/material";
import {
  AutoFixHigh, BarChart, CenterFocusStrong, Height, NetworkCheck, PhotoCamera, PictureInPictureAlt, Sync,
  Tune, WbIncandescent,
} from "@mui/icons-material";
import { getConnectionSettingsState } from "../state/slices/ConnectionSettingsSlice";
import { getDetectorParameters } from "../state/slices/DetectorParametersSlice";
import { getLiveStreamState, setShowHistogram, setShowSharpnessMap } from "../state/slices/LiveStreamSlice";
import { getUIPreferences, setLiveFocusSlider, setLiveQuickItems } from "../state/slices/UIPreferencesSlice";
import { setNotification } from "../state/slices/NotificationSlice";
import { useDetailWindow, useLiveLevels, useSwitchFormat } from "../hooks/useLiveStream";
import { useT } from "../i18n";
import setDetectorROI from "../backendapi/apiSettingsControllerSetDetectorROI";
import DetectorParameters from "./DetectorParameters";
import IlluminationController from "./IlluminationController";
import StreamSettings from "./StreamSettings";

// id: [name in the menu, what it does]
export const QUICK_ITEMS = {
  auto: ["Auto", "Set black and white once from the image"],
  follow: ["Follow", "Keep black and white at the image's own range while it changes"],
  histogram: ["Histogram", "Histogram with the black and white levels in it"],
  format: ["Raw / JPEG", "Raw: every bit of the camera, more bandwidth. JPEG: small and 8 bits"],
  detail: ["Detail window", "A part of the field at full resolution, with a map of the whole field"],
  stream: ["Stream settings", "Format, pixels sent (subsampling), frame rate and quality of the live stream"],
  region: ["Camera region", "Says when the camera reads out only a part of its sensor, and resets it"],
  exposure: ["Exposure and gain", "Exposure, gain and binning of the camera"],
  light: ["Light", "Lasers and lamps"],
  focus: ["Focus slider", "Focus as a slider with absolute positions"],
  sharpness: ["Sharpness map", "Where the field is sharp, to align holder and objective"],
};
const DETAIL_SIZES = [256, 512, 1024, 2048, 4096]; // those smaller than the sensor are offered
// A larger window is streamed with fewer pixels (LiveViewController.SHOWN_PX).
const FULL_RESOLUTION_UP_TO = 1024;

export default function LiveViewQuickBar() {
  const t = useT();
  const dispatch = useDispatch();
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const { imageFormat, showHistogram, showSharpnessMap } = useSelector(getLiveStreamState);
  const { region } = useSelector(getDetectorParameters);
  const { liveQuickItems, liveFocusSlider } = useSelector(getUIPreferences);
  const { auto, follow, setFollow } = useLiveLevels();
  const { view, cropped, open, close } = useDetailWindow();
  const switchFormat = useSwitchFormat();
  const [menu, setMenu] = useState(null); // {name, anchor}
  const [switching, setSwitching] = useState(false);

  const shown = (id) => liveQuickItems.includes(id);
  const raw = imageFormat === "binary";
  const attempt = async (action) => {
    try {
      await action();
    } catch (error) {
      dispatch(setNotification({ message: error.message || String(error), type: "error" }));
    }
  };
  const changeFormat = async () => {
    setSwitching(true);
    await attempt(() => switchFormat(raw ? "jpeg" : "binary"));
    setSwitching(false);
  };

  const look = (on) => ({
    color: on ? "#000" : "#fff", bgcolor: on ? "#ffeb3b" : "transparent", borderRadius: 1,
    "&:hover": { bgcolor: on ? "#fff176" : "rgba(255,255,255,0.2)" },
  });
  const icon = (id, Icon, onClick, on) => shown(id) && (
    <Tooltip key={id} arrow title={t(QUICK_ITEMS[id][1])}>
      <IconButton size="small" onClick={onClick} aria-label={t(QUICK_ITEMS[id][0])}
        aria-pressed={on === undefined ? undefined : Boolean(on)} sx={look(on)}>
        <Icon fontSize="small" />
      </IconButton>
    </Tooltip>
  );
  const openMenu = (name) => (event) => setMenu({ name, anchor: event.currentTarget });
  const closeMenu = () => setMenu(null);
  const readsPart = region && region.shape.some((v, i) => v < region.fullShape[i]);
  const largest = view ? Math.max(view.sensorWidth, view.sensorHeight) : Infinity;

  const stop = (e) => e.stopPropagation(); // keep clicks off the image below
  return (
    <Box
      role="toolbar" aria-label={t("Live view")}
      onPointerDown={stop} onMouseDown={stop} onClick={stop} onDoubleClick={stop}
      sx={{
        display: "flex", flexWrap: "wrap", alignItems: "center", gap: 0.25, p: 0.25,
        borderRadius: 1, bgcolor: "rgba(0,0,0,0.6)", width: "fit-content",
      }}
    >
      {shown("auto") && (
        <Tooltip describeChild arrow title={t(QUICK_ITEMS.auto[1])}>
          <Button size="small" onClick={auto} startIcon={<AutoFixHigh fontSize="small" />}
            sx={{ ...look(false), minWidth: 0, textTransform: "none", py: 0.25 }}>
            {t("Auto")}
          </Button>
        </Tooltip>
      )}
      {icon("follow", Sync, () => setFollow(!follow), follow)}
      {icon("histogram", BarChart, () => dispatch(setShowHistogram(!showHistogram)), showHistogram)}
      {shown("format") && (
        <Tooltip arrow title={`${t(QUICK_ITEMS.format[1])}. ${t("Click to change; the camera goes on.")}`}>
          <span>
            <Button size="small" disabled={switching} onClick={changeFormat} aria-label={t(QUICK_ITEMS.format[0])}
              sx={{ ...look(raw), minWidth: 0, textTransform: "none", py: 0.25 }}>
              {raw ? t("Raw") : (imageFormat || "jpeg").toUpperCase()}
            </Button>
          </span>
        </Tooltip>
      )}
      {icon("detail", PictureInPictureAlt, openMenu("detail"), cropped)}
      {icon("stream", NetworkCheck, openMenu("stream"))}
      {icon("exposure", PhotoCamera, openMenu("exposure"))}
      {icon("light", WbIncandescent, openMenu("light"))}
      {icon("focus", Height, () => dispatch(setLiveFocusSlider(!liveFocusSlider)), liveFocusSlider)}
      {icon("sharpness", CenterFocusStrong, () => dispatch(setShowSharpnessMap(!showSharpnessMap)), showSharpnessMap)}
      {shown("region") && readsPart && (
        <Tooltip arrow title={t("The camera reads out only this part of its sensor. × reads all of it again.")}>
          <Chip size="small" color="warning" label={t("Camera: {size} px", { size: region.shape.join(" × ") })}
            onDelete={() => attempt(() => setDetectorROI(null))} sx={{ mx: 0.5 }} />
        </Tooltip>
      )}
      <Tooltip arrow title={t("Choose what is shown here")}>
        <IconButton size="small" onClick={openMenu("items")} aria-label={t("Choose the controls")} sx={look(false)}>
          <Tune fontSize="small" />
        </IconButton>
      </Tooltip>

      <Menu open={menu?.name === "detail"} anchorEl={menu?.anchor} onClose={closeMenu}>
        {DETAIL_SIZES.filter((size) => size < largest).map((size) => (
          <MenuItem key={size} selected={cropped && view.width === size}
            onClick={() => { open(size); closeMenu(); }}>
            {size <= FULL_RESOLUTION_UP_TO
              ? t("{size} × {size} px, full resolution", { size })
              : t("{size} × {size} px", { size })}
          </MenuItem>
        ))}
        <Divider />
        <MenuItem disabled={!cropped} onClick={() => { close(); closeMenu(); }}>{t("Whole field")}</MenuItem>
      </Menu>
      <Popover open={["exposure", "light", "stream"].includes(menu?.name)} anchorEl={menu?.anchor} onClose={closeMenu}
        anchorOrigin={{ vertical: "bottom", horizontal: "left" }}>
        {menu?.name === "stream" ? (
          <Box sx={{ width: "38rem", maxWidth: "90vw" }}><StreamSettings /></Box>
        ) : (
          <Box sx={{ p: 2, width: "26rem", maxWidth: "90vw" }}>
            {menu?.name === "exposure" && <DetectorParameters hostIP={ip} hostPort={apiPort} />}
            {menu?.name === "light" && <IlluminationController hostIP={ip} hostPort={apiPort} />}
          </Box>
        )}
      </Popover>
      <Menu open={menu?.name === "items"} anchorEl={menu?.anchor} onClose={closeMenu}>
        {Object.entries(QUICK_ITEMS).map(([id, [name, hint]]) => (
          <MenuItem key={id} dense sx={{ maxWidth: "24rem", whiteSpace: "normal" }}
            onClick={() => dispatch(setLiveQuickItems(
              shown(id) ? liveQuickItems.filter((v) => v !== id) : [...liveQuickItems, id],
            ))}>
            <Checkbox size="small" edge="start" checked={shown(id)} tabIndex={-1} disableRipple />
            <ListItemText primary={t(name)} secondary={t(hint)} />
          </MenuItem>
        ))}
      </Menu>
    </Box>
  );
}
