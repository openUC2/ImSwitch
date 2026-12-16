import React from "react";
import DetectorStreamToggle from "../components/DetectorStreamToggle.jsx";

/**
 * DetectorToggle - the WellPlate app's camera selector (e.g. overview vs
 * widefield): the shared DetectorStreamToggle with a "Camera:" caption.
 */
const DetectorToggle = () => (
  <DetectorStreamToggle label="Camera:" sx={{ mb: 1 }} />
);

export default DetectorToggle;
