import React from "react";
import DetectorStreamToggle from "../components/DetectorStreamToggle.jsx";
import { useT } from "../i18n";

/**
 * DetectorToggle - the WellPlate app's camera selector (e.g. overview vs
 * widefield): the shared DetectorStreamToggle with a "Camera:" caption.
 */
const DetectorToggle = () => {
  const t = useT();
  return <DetectorStreamToggle label={t("Camera:")} sx={{ mb: 1 }} />;
};

export default DetectorToggle;
