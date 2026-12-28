import { FiberManualRecord } from "@mui/icons-material";
import { Chip } from "@mui/material";
import { keyframes } from "@mui/system";
import { useSelector } from "react-redux";

import { useT } from "../i18n";
import { getLiveFrame } from "../state/slices/LiveFrameSlice";

/**
 * A small display that changes with every picture of the stream. It reads the live
 * frame by itself, so the page around it is not drawn again with it.
 */

const pulse = keyframes`
  0% { opacity: 1; }
  50% { opacity: 0.5; }
  100% { opacity: 1; }
`;

/** Red "LIVE • 12 FPS" chip on the picture. */
export const LiveBadge = () => {
  const t = useT();
  const fps = useSelector((state) => getLiveFrame(state).stats.fps);
  return (
    <Chip
      icon={<FiberManualRecord sx={{ animation: `${pulse} 1.5s ease-in-out infinite` }} />}
      label={fps > 0 ? t("LIVE • {fps} FPS", { fps: fps.toFixed(1) }) : t("LIVE")}
      size="small"
      sx={{ backgroundColor: "error.main", color: "white", fontWeight: "bold", "& .MuiChip-icon": { color: "white" } }}
    />
  );
};
