import React from "react";
import { Box, Typography } from "@mui/material";
import { Bar } from "react-chartjs-2";
import "../utils/chartSetup"; // Global Chart.js registration
import { useT } from "../i18n";

export default function HistogramOverlay({
  active,
  visible,
  x,
  y,
  options,
  dataObj,
  children, // e.g. the display-range control, drawn under the bars
}) {
  const t = useT();
  if (!active || !visible) return null;

  // Debug: Log histogram data availability
  const hasData = x && x.length > 0 && y && y.length > 0;

  return (
    <Box
      sx={{
        position: "absolute",
        top: 56, // below the button for the stage arrows
        left: 10,
        width: 250,
        backgroundColor: "rgba(0,0,0,0.7)",
        zIndex: 5,
        p: 1,
        borderRadius: 1,
      }}
    >
      {hasData ? (
        <Box sx={{ height: 150 }}>
          <Bar data={dataObj} options={options} />
        </Box>
      ) : (
        <Typography sx={{ color: "#fff", fontSize: "12px" }}>
          {t("Waiting for histogram data...")}
          <br />
          <Typography sx={{ color: "#888", fontSize: "10px", mt: 1 }}>
            {t("x: {n} bins", { n: x?.length || 0 })}
            <br />
            {t("y: {n} values", { n: y?.length || 0 })}
          </Typography>
        </Typography>
      )}
      {children}
    </Box>
  );
}
