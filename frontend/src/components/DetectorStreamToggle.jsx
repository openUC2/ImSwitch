import React, { useEffect } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";
import {
  Box,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import * as liveViewSlice from "../state/slices/LiveViewSlice.js";
import { switchLiveDetector, syncLiveDetector } from "../utils/liveDetector";
import { useT } from "../i18n";

/**
 * Picks the camera the live view shows. A switch restarts the stream on the
 * new camera by itself (and stops the other cameras' streams), so it works in
 * any app that shows LiveViewControlWrapper. Hidden with fewer than two
 * cameras. On mount it loads the camera list and selects the camera the
 * backend streams if the selected one is not streaming.
 *
 * @param {React.ReactNode} label - Optional caption before the buttons.
 * @param {object} sx - Styles of the row; other props (e.g. data-tour) go on it too.
 */
export default function DetectorStreamToggle({ label = null, sx, ...rest }) {
  const t = useT();
  const dispatch = useDispatch();
  const store = useStore();
  const { detectors = [], activeTab = 0 } = useSelector(
    liveViewSlice.getLiveViewState,
  );

  useEffect(() => {
    syncLiveDetector(dispatch, store.getState).catch((error) =>
      console.warn("[DetectorStreamToggle] Could not sync cameras:", error),
    );
  }, [dispatch, store]);

  if (detectors.length < 2) return null;

  const handleChange = (_event, idx) => {
    if (idx === null || idx === activeTab) return;
    switchLiveDetector(dispatch, store.getState, detectors[idx]).catch(
      (error) => console.error("[DetectorStreamToggle] Switch failed:", error),
    );
  };

  return (
    <Box
      sx={[
        { display: "flex", alignItems: "center", gap: 1, minWidth: 0 },
        ...(Array.isArray(sx) ? sx : sx ? [sx] : []),
      ]}
      {...rest}
    >
      {label && (
        <Typography
          variant="caption"
          sx={{ color: "text.secondary", fontWeight: 600, flexShrink: 0 }}
        >
          {label}
        </Typography>
      )}
      <ToggleButtonGroup
        exclusive
        size="small"
        value={activeTab}
        onChange={handleChange}
        aria-label={t("Camera")}
        sx={{
          overflowX: "auto",
          "& .MuiToggleButton-root": {
            textTransform: "none",
            whiteSpace: "nowrap",
          },
        }}
      >
        {detectors.map((name, idx) => (
          <ToggleButton key={name} value={idx}>
            {name}
          </ToggleButton>
        ))}
      </ToggleButtonGroup>
    </Box>
  );
}
