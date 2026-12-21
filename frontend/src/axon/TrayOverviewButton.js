// The plate map's "New overview": one click takes a new picture of slides 1-4
// with the overview camera and shows it on the map. Only in setups with an
// overview camera; its calibration lives in the Overview tab.
import React from "react";
import { useDispatch } from "react-redux";
import { Box, Button, CircularProgress, Tooltip } from "@mui/material";
import PhotoCameraIcon from "@mui/icons-material/PhotoCamera";

import { setNotification } from "../state/slices/NotificationSlice";
import { useOverviewCamera, useTakeTrayOverview } from "./useTrayOverview";

const NOTIFY = { success: "success", warning: "warning", error: "error" };

const TrayOverviewButton = ({ disabled = false }) => {
  const dispatch = useDispatch();
  const { camera, reload } = useOverviewCamera();
  const { busy, take } = useTakeTrayOverview();

  if (!camera?.name) return null;

  const problems = camera.problems || [];
  const help = !camera.calibrated
    ? "The overview camera is not calibrated: calibrate it in the Overview tab first."
    : problems.length
      ? problems.join(" ")
      : "A new picture of slides 1-4 from the overview camera, shown on the map. The stage drives " +
        "to a few X/Y positions and back; Z goes to the height of the calibration (away from the " +
        "objective) and back.";

  const onClick = async () => {
    const { severity, text } = await take();
    dispatch(
      setNotification({
        message: text,
        type: NOTIFY[severity] || "info",
        autoHideDuration: severity === "error" ? 12000 : 5000,
      }),
    );
    reload();
  };

  return (
    // The span keeps the tooltip on a disabled button; hovering asks again
    // (Z or the camera may have changed since the map opened).
    <Tooltip title={help} arrow>
      <Box component="span" onMouseEnter={() => !busy && reload()}>
        <Button
          size="small"
          variant="outlined"
          color={camera.calibrated && problems.length ? "warning" : "primary"}
          startIcon={busy ? <CircularProgress size={16} /> : <PhotoCameraIcon />}
          onClick={onClick}
          disabled={disabled || busy || !camera.calibrated}
          sx={{ height: 40 }}
        >
          {busy ? "Taking overview…" : "New overview"}
        </Button>
      </Box>
    </Tooltip>
  );
};

export default TrayOverviewButton;
