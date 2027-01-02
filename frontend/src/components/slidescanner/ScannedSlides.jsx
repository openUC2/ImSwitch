// Scanned slides: the runs of the experiment engine, newest first, each image
// one click from the OME-Zarr viewer or its folder in the File Manager.
import React, { useEffect, useState } from "react";
import { useDispatch } from "react-redux";
import { Box } from "@mui/material";

import apiExperimentControllerGetExperimentRuns from "../../backendapi/apiExperimentControllerGetExperimentRuns";
import { durationLabel, runStartLabel } from "../../axon/experiment-designer/LastScanBar";
import { useT } from "../../i18n";
import * as vizarrViewerSlice from "../../state/slices/VizarrViewerSlice";
import { openInFileManager } from "../../utils/openInFileManager";
import { Btn, C, Label, Note, Value } from "./bench";

const ScannedSlides = ({ running }) => {
  const t = useT();
  const dispatch = useDispatch();
  const [runs, setRuns] = useState(null);

  useEffect(() => {
    let live = true;
    apiExperimentControllerGetExperimentRuns(30)
      .then((res) => live && setRuns(res?.runs || []))
      .catch(() => live && setRuns([]));
    return () => {
      live = false;
    };
  }, [running]);

  return (
    <Box sx={{ flex: 1, minHeight: 0, overflowY: "auto", p: 2 }}>
      <Box sx={{ maxWidth: 960, mx: "auto" }}>
        {runs === null && <Note>{t("Loading…")}</Note>}
        {runs?.length === 0 && <Note>{t("Nothing scanned yet.")}</Note>}
        {(runs || []).map((run) => (
          <Box
            key={run.id}
            sx={{
              background: C.surface,
              border: `1px solid ${C.line}`,
              borderRadius: "8px",
              mb: 1.5,
              overflow: "hidden",
            }}
          >
            <Box
              sx={{
                display: "flex",
                alignItems: "baseline",
                gap: 2,
                px: 2,
                py: 1,
                borderBottom: `1px solid ${C.line}`,
              }}
            >
              <Value sx={{ fontWeight: 600 }}>{runStartLabel(run.id)}</Value>
              <Label>{run.running ? t("running") : durationLabel(run.wallS)}</Label>
              {run.wallS > 0 && run.sPerFrame > 0 && (
                <Label>{t("{n} fields", { n: Math.round(run.wallS / run.sPerFrame) })}</Label>
              )}
              {run.flatField && <Label>{t("evened brightness")}</Label>}
              <Btn small sx={{ ml: "auto" }} onClick={() => openInFileManager(run.dir)}>
                {t("Folder")}
              </Btn>
            </Box>
            {(run.images || []).map((image) => (
              <Box
                key={image.path}
                sx={{
                  display: "flex",
                  alignItems: "center",
                  gap: 2,
                  px: 2,
                  py: 0.75,
                  "&:not(:last-of-type)": { borderBottom: `1px solid ${C.sunken}` },
                }}
              >
                <Value sx={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis" }}
                  title={image.path}>
                  {image.area || image.name}
                </Value>
                <Label>{image.kind}</Label>
                <Btn
                  small
                  onClick={() =>
                    dispatch(vizarrViewerSlice.openViewer({ url: image.path, fileName: image.area || image.name }))
                  }
                >
                  {t("Open")}
                </Btn>
              </Box>
            ))}
            {!run.images?.length && (
              <Note sx={{ px: 2, py: 1 }}>{t("No image in this run (yet).")}</Note>
            )}
          </Box>
        ))}
      </Box>
    </Box>
  );
};

export default ScannedSlides;
