// Calibrate the overview camera. With the stage: it carries the loaded slides through the
// view, which also gives the lens distortion and the white reference. By hand: one snapshot,
// then click the slot corners the tray map points at (skip those the camera does not see);
// four or more points fix the camera. Every snapshot is then placed in stage µm.
import React, { useCallback, useEffect, useState } from "react";
import { Box } from "@mui/material";

import {
  apiSlideScannerCalibrateOverview,
  apiSlideScannerSnapOverview,
} from "../../backendapi/apiSlideScannerController";
import { useT } from "../../i18n";
import { Btn, C, Label, Meter, Note, SANS } from "./bench";
import TrayMap from "./TrayMap";
import { calibrationTargets, errorText } from "./slideScanner";
import useStageCalibration from "./useStageCalibration";

const OverviewCameraDialog = ({ info, onClose }) => {
  const t = useT();
  const targets = calibrationTargets(info.tray.slots);
  const [snap, setSnap] = useState(null);
  const [answers, setAnswers] = useState([]); // per target: [u, v] or null (skipped)
  const [message, setMessage] = useState(null);
  const [saving, setSaving] = useState(false);

  const take = useCallback(() => {
    setMessage(null);
    apiSlideScannerSnapOverview()
      .then((s) => {
        setSnap(s);
        setAnswers([]);
      })
      .catch((e) => setMessage({ tone: "error", text: errorText(e, t("No picture from the overview camera.")) }));
  }, [t]);
  useEffect(() => {
    take();
  }, [take]);

  const stage = useStageCalibration((s) => {
    if (s.error) return; // shown below
    setMessage({ tone: "", text: t("Calibrated with the stage: {rms} µm rms.", { rms: Math.round(s.result.rmsUm) }) });
    setTimeout(() => onClose(true), 1500);
  });
  const run = stage.state;

  const index = answers.length;
  const target = targets[index];
  const points = answers
    .map((px, i) => (px ? { px, stage: [targets[i].x, targets[i].y] } : null))
    .filter(Boolean);

  const click = (e) => {
    if (!snap || !target) return;
    const r = e.currentTarget.getBoundingClientRect();
    const u = ((e.clientX - r.left) / r.width) * snap.width;
    const v = ((e.clientY - r.top) / r.height) * snap.height;
    setAnswers((a) => [...a, [u, v]]);
  };
  const save = () => {
    setSaving(true);
    apiSlideScannerCalibrateOverview({
      pixels: points.map((p) => p.px),
      stage: points.map((p) => p.stage),
      stageX: snap.stageX,
      stageY: snap.stageY,
      width: snap.width,
      height: snap.height,
    })
      .then((res) => {
        const rms = Math.round(res.rmsUm);
        setMessage({ tone: rms > 500 ? "warn" : "", text: t("Saved: {n} points, {rms} µm rms.", { n: res.nPoints, rms }) });
        setTimeout(() => onClose(true), 1200);
      })
      .catch((e) => setMessage({ tone: "error", text: errorText(e, t("Calibration failed.")) }))
      .finally(() => setSaving(false));
  };

  return (
    <Box
      sx={{
        position: "fixed",
        inset: 0,
        zIndex: 1300,
        background: "rgba(20,27,36,.45)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontFamily: SANS,
      }}
    >
      <Box
        role="dialog"
        aria-label={t("Calibrate the overview camera")}
        sx={{
          width: "min(1200px, 96vw)",
          height: "min(760px, 92vh)",
          background: C.surface,
          borderRadius: "8px",
          border: `1px solid ${C.line}`,
          display: "grid",
          gridTemplateRows: "auto 1fr auto",
          overflow: "hidden",
          color: C.ink,
        }}
      >
        <Box sx={{ px: 2, py: 1.25, borderBottom: `1px solid ${C.line}`, display: "flex", gap: 2, alignItems: "baseline" }}>
          <Box component="span" sx={{ fontSize: 15, fontWeight: 600 }}>
            {t("Calibrate the overview camera")}
          </Box>
          <Label>{info.overviewCamera?.name}</Label>
        </Box>

        <Box sx={{ display: "grid", gridTemplateColumns: "1fr 300px", minHeight: 0 }}>
          <Box sx={{ background: C.sunken, minHeight: 0, display: "flex", alignItems: "center", justifyContent: "center", p: 1 }}>
            {snap && (
              <Box sx={{ position: "relative", maxWidth: "100%", maxHeight: "100%", lineHeight: 0 }}>
                <Box
                  component="img"
                  alt={t("Overview camera")}
                  src={`data:image/jpeg;base64,${snap.image}`}
                  onClick={click}
                  sx={{ maxWidth: "100%", maxHeight: "calc(92vh - 140px)", cursor: target ? "crosshair" : "default", display: "block" }}
                />
                {answers.map((px, i) =>
                  px ? (
                    <Box
                      key={i}
                      title={t(targets[i].label, { n: targets[i].slot })}
                      sx={{
                        position: "absolute",
                        left: `${(px[0] / snap.width) * 100}%`,
                        top: `${(px[1] / snap.height) * 100}%`,
                        width: 14,
                        height: 14,
                        ml: "-7px",
                        mt: "-7px",
                        border: `2px solid ${C.error}`,
                        borderRadius: "50%",
                        pointerEvents: "none",
                      }}
                    />
                  ) : null,
                )}
              </Box>
            )}
          </Box>
          <Box sx={{ borderLeft: `1px solid ${C.line}`, p: 2, display: "flex", flexDirection: "column", gap: 1.5, minHeight: 0 }}>
            <Box>
              <Label>{t("With the stage (recommended)")}</Label>
              <Note sx={{ my: 0.5 }}>
                {t("The stage carries the loaded slides through the view over its whole X/Y range; Z stays. Also measures the light.")}
              </Note>
              <Btn small primary={!run.running} onClick={run.running ? stage.stop : stage.start}>
                {run.running ? t("Stop") : t("Calibrate with the stage")}
              </Btn>
              {run.running && (
                <Box sx={{ mt: 1 }}>
                  <Meter value={run.total ? run.done / run.total : 0} />
                </Box>
              )}
              {run.error && <Note tone="error">{run.error}</Note>}
            </Box>
            <Box sx={{ height: 150 }}>
              <TrayMap slots={info.tray.slots} target={target} labels />
            </Box>
            <Box>
              <Label>{t("Or click in the picture")}</Label>
              <Box sx={{ fontSize: 14, fontWeight: 500, mt: 0.5 }}>
                {target ? t(target.label, { n: target.slot }) : t("All corners done.")}
              </Box>
              <Note sx={{ mt: 0.5 }}>
                {t("The red ring on the tray shows the corner of the slot pocket. Skip it when the camera does not see it.")}
              </Note>
            </Box>
            <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
              <Btn small disabled={!target} onClick={() => setAnswers((a) => [...a, null])}>
                {t("Skip")}
              </Btn>
              <Btn small disabled={!answers.length} onClick={() => setAnswers((a) => a.slice(0, -1))}>
                {t("Undo")}
              </Btn>
              <Btn small onClick={take}>
                {t("New picture")}
              </Btn>
            </Box>
            <Label>{t("{n} of {m} corners clicked (4 needed)", { n: points.length, m: targets.length })}</Label>
            {message && <Note tone={message.tone}>{message.text}</Note>}
          </Box>
        </Box>

        <Box sx={{ px: 2, py: 1.25, borderTop: `1px solid ${C.line}`, display: "flex", gap: 1, justifyContent: "flex-end" }}>
          <Btn onClick={() => onClose(false)}>{t("Cancel")}</Btn>
          <Btn primary disabled={points.length < 4 || saving || run.running} onClick={save}>
            {t("Save calibration")}
          </Btn>
        </Box>
      </Box>
    </Box>
  );
};

export default OverviewCameraDialog;
