// Why the last prescan has no pictures, with the way out where there is one.
import React, { useEffect, useState } from "react";
import { useSelector } from "react-redux";
import { Alert, Button } from "@mui/material";

import * as stageMapSlice from "../state/slices/StageMapSlice.js";
import { apiStageMapGetParams, apiStageMapSetParams } from "../backendapi/apiStageMapController";
import { withComputerTrigger } from "./StrobeSettingsButton.jsx";
import { useT } from "../i18n";

export default function PrescanProblem() {
  const t = useT();
  const status = useSelector((state) => stageMapSlice.getStageMapState(state)?.status);
  const problem = (!status?.prescanRunning && status?.lastError) || "";
  const [done, setDone] = useState("");
  useEffect(() => setDone(""), [status?.prescanRunning]);
  if (!problem || done === "closed") return null;
  if (done) return <Alert severity="info" onClose={() => setDone("closed")}>{done}</Alert>;

  const useComputer = () =>
    apiStageMapGetParams()
      .then((params) => apiStageMapSetParams(withComputerTrigger(params, true)))
      .then(() => setDone(t("The computer triggers the camera now. Start the prescan again.")))
      .catch(() => setDone(t("Could not save the strobe settings")));

  return (
    <Alert
      severity="warning"
      onClose={() => setDone("closed")}
      action={problem.startsWith("Trigger cable missing") ? (
        <Button color="inherit" size="small" onClick={useComputer}>{t("Trigger by the computer")}</Button>
      ) : undefined}
    >
      {t(problem)}
    </Alert>
  );
}
