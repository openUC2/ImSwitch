// Explanations behind an "i", so that a panel shows its controls and not its manual.
import React from "react";
import { Box, IconButton, Tooltip, Typography } from "@mui/material";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import { useT } from "../i18n";

/** The "i": shows ``children`` while the mouse is over it, on focus, or after a tap. */
const InfoHint = ({ children }) => {
  const t = useT();
  return (
    <Tooltip
      arrow
      enterTouchDelay={0}
      leaveTouchDelay={20000}
      title={<Box sx={{ fontSize: "0.8rem", lineHeight: 1.45 }}>{children}</Box>}
    >
      <IconButton size="small" aria-label={t("Explanation")}>
        <InfoOutlinedIcon fontSize="small" />
      </IconButton>
    </Tooltip>
  );
};

/** A heading with its explanation (``info``) behind the "i". */
export const InfoTitle = ({ children, info, variant = "h6", sx }) => (
  <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 1, ...sx }}>
    <Typography variant={variant}>{children}</Typography>
    <InfoHint>{info}</InfoHint>
  </Box>
);

export default InfoHint;
