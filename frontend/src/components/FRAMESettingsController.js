import React, { useEffect, useState } from "react";
import { useSelector } from "react-redux";
import { Tabs, Tab, Box } from "@mui/material";
import PixelCalibrationTab from "./FRAMESettings/PixelCalibrationTab";
import ManualPixelCalibrationTab from "./FRAMESettings/ManualPixelCalibrationTab";
import VerifyCalibrationTab from "./FRAMESettings/VerifyCalibrationTab";
import SetLasersTab from "./FRAMESettings/SetLasersTab";
import FrameHomingTab from "./FRAMESettings/FrameHomingTab";
import ZStageSyncTab from "./FRAMESettings/ZStageSyncTab";
import ReadNoiseCalibrationTab from "./FRAMESettings/ReadNoiseCalibrationTab";
import ExtendedObjectiveController from "./ObjectiveController";
import OpticalFlowTab from "./FRAMESettings/OpticalFlowTab";
import CollisionDetectionTab from "./FRAMESettings/CollisionDetectionTab";
import EncoderAxesTab from "./FRAMESettings/EncoderAxesTab";
import { selectHasController } from "../state/slices/BackendCapabilitiesSlice";
import { useT } from "../i18n";

/**
 * FRAMESettings - Main component for pixel calibration and frame setup
 *
 * Expert tools for the FRAME. Pixel size, camera rotation, stage offset and
 * objective offsets are calibrated by the FRAME Calibration app
 * (FrameCalibrationApp.jsx) with the calibration plate.
 */
// localStorage handshake key: another view (e.g. the startup "Homing
// Recommended" dialog) can request a specific tab to be opened on mount by
// setting this key before navigating to the FRAME Settings plugin. Consumed
// once so a later manual visit still opens the default tab.
const INITIAL_TAB_KEY = "frameSettings.initialTab";

const FRAMESettings = () => {
  const t = useT();
  const [selectedTab, setSelectedTab] = useState(() => {
    const requested = localStorage.getItem(INITIAL_TAB_KEY);
    if (requested) {
      localStorage.removeItem(INITIAL_TAB_KEY);
      return requested;
    }
    return "autoPixel";
  });
  const hasObjectiveController = useSelector(
    selectHasController("ObjectiveController"),
  );

  useEffect(() => {
    if (!hasObjectiveController && selectedTab === "objective") {
      setSelectedTab("autoPixel");
    }
  }, [hasObjectiveController, selectedTab]);

  const handleTabChange = (event, newValue) => {
    setSelectedTab(newValue);
  };

  return (
    <Box sx={{ width: "100%" }}>
      <Tabs
        value={selectedTab}
        onChange={handleTabChange}
        variant="scrollable"
        scrollButtons="auto"
        sx={{ borderBottom: 1, borderColor: "divider", mb: 3 }}
      >
        <Tab value="autoPixel" label={t("Automatic Pixel Calibration")} />
        <Tab value="manualPixel" label={t("Manual Pixel Calibration")} />
        <Tab value="verifyCalibration" label={t("Verify Calibration")} />
        <Tab value="readNoise" label={t("Read Noise Calibration")} />
        <Tab value="setLasers" label={t("Set Lasers")} />
        <Tab value="frameHoming" label={t("Frame Homing & Transport")} />
        <Tab value="zStageSync" label={t("Z-Stage Sync")} />
        {hasObjectiveController && (
          <Tab value="objective" label={t("Objective Controller")} />
        )}
        <Tab value="opticalFlow" label={t("Optical Flow Alignment")} />
        <Tab value="collision" label={t("Collision Detection")} />
        <Tab value="encoders" label={t("Encoder Axes")} />
      </Tabs>

      <Box sx={{ mt: 2 }}>
        {selectedTab === "autoPixel" && <PixelCalibrationTab />}
        {selectedTab === "manualPixel" && <ManualPixelCalibrationTab />}
        {selectedTab === "verifyCalibration" && <VerifyCalibrationTab />}
        {selectedTab === "readNoise" && <ReadNoiseCalibrationTab />}
        {selectedTab === "setLasers" && <SetLasersTab />}
        {selectedTab === "frameHoming" && <FrameHomingTab />}
        {selectedTab === "zStageSync" && <ZStageSyncTab />}
        {hasObjectiveController && selectedTab === "objective" && (
          <ExtendedObjectiveController />
        )}
        {selectedTab === "opticalFlow" && <OpticalFlowTab />}
        {selectedTab === "collision" && <CollisionDetectionTab />}
        {selectedTab === "encoders" && <EncoderAxesTab />}
      </Box>
    </Box>
  );
};

export default FRAMESettings;
