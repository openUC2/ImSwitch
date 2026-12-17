// How busy the microscope's computer is, and how long its disk lasts at the rate of the run.
import React from "react";
import { Box, Chip, Tooltip } from "@mui/material";
import { number } from "./RunCharts";

/** [label, hint, is it too much] of the numbers of status().system */
export function loadItems(system, bytesPerSecond) {
  if (!system) return [];
  const { cpuPercent, memoryPercent, memoryFreeMB, temperatureC, diskFreeGB } = system;
  const items = [
    [`CPU ${number(cpuPercent, 0)} %`, "All cores of the microscope's computer. At the limit the live analysis skips frames; the recording has priority.", cpuPercent > 90],
    [`Memory ${number(memoryPercent, 0)} %`, `${number(memoryFreeMB / 1024)} GB free. Frames wait in memory while the disk is busy.`, memoryPercent > 88],
  ];
  if (temperatureC != null) {
    items.push([`${number(temperatureC, 0)} °C`, "Above about 80 °C a Raspberry Pi slows itself down.", temperatureC > 78]);
  }
  if (diskFreeGB != null) {
    const minutes = bytesPerSecond ? (diskFreeGB * 1e9) / bytesPerSecond / 60 : null;
    const lasts = minutes == null ? "" : minutes > 600 ? ", lasts for hours" : `, full in ${number(minutes, 0)} min`;
    items.push([`Disk ${number(diskFreeGB, diskFreeGB < 10 ? 1 : 0)} GB free${lasts}`,
      "Where the recordings go, and how long that lasts at this frame size and rate.", minutes != null && minutes < 15]);
  }
  return items;
}

export default function SystemLoad({ system, bytesPerSecond }) {
  return (
    <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap" }} aria-label="Load of the computer" role="group">
      {loadItems(system, bytesPerSecond).map(([label, hint, tooMuch]) => (
        <Tooltip key={label.replace(/[\d.,]+/g, "")} describeChild arrow title={hint}>
          <Chip size="small" variant={tooMuch ? "filled" : "outlined"} color={tooMuch ? "warning" : "default"} label={label} />
        </Tooltip>
      ))}
    </Box>
  );
}
