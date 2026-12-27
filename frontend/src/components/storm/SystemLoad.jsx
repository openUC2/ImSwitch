// How busy the microscope's computer is, and how long its disk lasts at the rate of the run.
import React from "react";
import { Box, Chip, Tooltip } from "@mui/material";
import { number } from "./RunCharts";

export const USB3_HINT = "Record to at least a USB 3 drive: an SSD, or a fast stick in a blue USB 3 port. "
  + "The SD card and USB 2 keep up only with small regions or slow frame rates; frames that do not fit wait in memory and are lost when it is full.";

// what the server says the recordings are written to (system_load.disk_kind)
const SLOW_DISKS = { sdcard: "Recording to the SD card", usb2: "Recording to USB 2" };

/** [label, hint, is it too much] of the numbers of status().system */
export function loadItems(system, bytesPerSecond) {
  if (!system) return [];
  const { cpuPercent, memoryPercent, memoryFreeMB, temperatureC, diskFreeGB, diskKind } = system;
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
      `Where the recordings go, and how long that lasts at this frame size and rate. ${USB3_HINT}`, minutes != null && minutes < 15]);
  }
  const slowDisk = SLOW_DISKS[diskKind];
  if (slowDisk) items.push([slowDisk, USB3_HINT, true]);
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
