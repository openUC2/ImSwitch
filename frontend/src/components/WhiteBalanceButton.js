// White balance of a colour camera, next to the exposure: "White balance"
// measures once on what is in view and keeps it, also after a restart (put
// clear glass under the objective first); the arrow offers "reset". No
// "keep adjusting": the HIK's own automatic stops short of the FRAME's LED.
// Backend: SettingsController.setWhiteBalance / setColourGains / getWhiteBalance.
import React, { useState } from "react";
import { useDispatch } from "react-redux";
import { Button, ButtonGroup, CircularProgress, Menu, MenuItem, Tooltip } from "@mui/material";
import ArrowDropDownIcon from "@mui/icons-material/ArrowDropDown";
import WbSunnyIcon from "@mui/icons-material/WbSunny";

import { setNotification } from "../state/slices/NotificationSlice";
import { useT } from "../i18n";

const gains = (r) =>
  r?.red_gain != null && r?.blue_gain != null
    ? `red ×${Number(r.red_gain).toFixed(2)}, blue ×${Number(r.blue_gain).toFixed(2)}`
    : "";

export default function WhiteBalanceButton({ hostIP, hostPort }) {
  const t = useT();
  const dispatch = useDispatch();
  const [anchor, setAnchor] = useState(null);
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState(null);
  const base = `${hostIP}:${hostPort}/imswitch/api/SettingsController`;

  const call = async (path, done) => {
    setAnchor(null);
    setBusy(true);
    try {
      const res = await (await fetch(`${base}/${path}`)).json();
      if (res?.error) throw new Error(res.error);
      setState(res);
      const message = done(res);
      if (message) dispatch(setNotification({ message, type: "success", autoHideDuration: 5000 }));
    } catch (e) {
      dispatch(setNotification({ message: t("White balance: {message}", { message: e.message || e }), type: "error" }));
    } finally {
      setBusy(false);
    }
  };
  const refresh = () =>
    fetch(`${base}/getWhiteBalance`)
      .then((r) => r.json())
      .then((r) => !r?.error && setState(r))
      .catch(() => {});

  const now = state?.awb_mode
    ? `${state.awb_mode === "auto" ? t("Now: keeps adjusting") : t("Now: fixed")}${gains(state) ? ` (${gains(state)})` : ""}.`
    : "";
  return (
    <>
      <Tooltip
        arrow
        title={t("Put clear glass (no tissue, no pen) under the objective, then click: the colours are measured once and kept, so clear glass comes out white. {now}", { now })}
      >
        <span onMouseEnter={refresh}>
          <ButtonGroup size="small" variant="outlined" disabled={busy} sx={{ height: 40 }}>
            <Button
              startIcon={busy ? <CircularProgress size={14} /> : <WbSunnyIcon fontSize="small" />}
              onClick={() =>
                call("setWhiteBalance?mode=once", (r) => `${t("White balance measured and kept")}${gains(r) ? `: ${gains(r)}` : ""}.`)
              }
              sx={{ whiteSpace: "nowrap" }}
            >
              {t("White balance")}
            </Button>
            <Button aria-label={t("More white balance")} onClick={(e) => setAnchor(e.currentTarget)} sx={{ px: 0.25, minWidth: 0 }}>
              <ArrowDropDownIcon fontSize="small" />
            </Button>
          </ButtonGroup>
        </span>
      </Tooltip>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        <MenuItem
          dense
          onClick={() =>
            call("setWhiteBalance?mode=manual", () => null).then(() =>
              call("setColourGains?redGain=1&blueGain=1", () => t("White balance reset: no correction.")),
            )
          }
        >
          {t("Reset (no correction)")}
        </MenuItem>
      </Menu>
    </>
  );
}
