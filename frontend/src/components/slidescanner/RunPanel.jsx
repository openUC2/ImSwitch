// The end of the side panel, always in view: what the scan will be and its start button, the
// progress while it runs, and the way to its images when it is done.
import React, { useEffect, useRef, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box } from "@mui/material";

import apiExperimentControllerGetExperimentRuns from "../../backendapi/apiExperimentControllerGetExperimentRuns";
import apiExperimentControllerPauseWorkflow from "../../backendapi/apiExperimentControllerPauseWorkflow";
import apiExperimentControllerResumeExperiment from "../../backendapi/apiExperimentControllerResumeExperiment";
import apiExperimentControllerStopExperiment from "../../backendapi/apiExperimentControllerStopExperiment";
import { runImages } from "../../axon/experiment-designer/LastScanBar";
import { useT } from "../../i18n";
import { openViewer } from "../../state/slices/VizarrViewerSlice";
import { Btn, C, Label, Meter, Note, Section, TextBtn, Value } from "./bench";
import { formatBytes, formatSeconds } from "./slideScanner";

export const BUSY = ["running", "paused", "stopping"];

/** Fields taken so far. It changes several times a second in a scan: only for small parts. */
export const useFieldsDone = () =>
  useSelector((state) => state.experimentWorkflowState?.scannedTiles?.length || 0);

const Progress = ({ run, starting, total, startedAt }) => {
  const t = useT();
  const done = useFieldsDone();
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  // time per field from the first field on: the focus map before it is no field's
  const [first, setFirst] = useState(null);
  useEffect(() => {
    setFirst((f) => (done ? f || { at: Date.now(), n: done } : null));
  }, [done]);
  const left =
    first && done > first.n && total > done
      ? ((now - first.at) / 1000 / (done - first.n)) * (total - done)
      : null;

  let phase = t("Scanning");
  if (starting && !BUSY.includes(run?.status)) phase = t("Started: objective and focus");
  else if (run?.phase === "preparing") phase = t("Started: measuring the focus map");
  else if (run?.status === "paused") phase = t("Paused");
  else if (run?.status === "stopping") phase = t("Stopping");
  const af = run?.autofocus;
  return (
    <Section title={phase}>
      <Box sx={{ mb: 1 }}>
        <Meter value={total ? done / total : 0} color={C.green} />
      </Box>
      <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", rowGap: 0.5, mb: 1.5 }}>
        <Label>{t("Fields")}</Label>
        <Value>
          {done} / {total || "–"}
        </Value>
        <Label>{t("Elapsed")}</Label>
        <Value>{startedAt ? formatSeconds((now - startedAt) / 1000) : "–"}</Value>
        <Label>{t("Left")}</Label>
        <Value>{left == null ? "–" : `~${formatSeconds(left)}`}</Value>
        {af && (af.successes || af.failures) ? (
          <>
            <Label>{t("Focus points")}</Label>
            <Value sx={{ color: af.failures ? C.warn : C.ink }}>
              {af.successes} {t("ok")}
              {af.failures ? `, ${af.failures} ${t("failed")}` : ""}
            </Value>
          </>
        ) : null}
      </Box>
      <Box sx={{ display: "flex", gap: 1 }}>
        {run?.status === "paused" ? (
          <Btn onClick={() => apiExperimentControllerResumeExperiment().catch(() => {})}>
            {t("Resume")}
          </Btn>
        ) : (
          <Btn
            disabled={run?.status !== "running"}
            onClick={() => apiExperimentControllerPauseWorkflow().catch(() => {})}
          >
            {t("Pause")}
          </Btn>
        )}
        <Btn danger onClick={() => apiExperimentControllerStopExperiment().catch(() => {})}>
          {t("Stop")}
        </Btn>
      </Box>
    </Section>
  );
};

/**
 * The run that just ended: why, if it ended early, and its images, one click from the viewer.
 * `writing`: images still being written in the background, each appears when it is ready.
 */
const Finished = ({ error, writing, onShowScanned }) => {
  const t = useT();
  const dispatch = useDispatch();
  const [run, setRun] = useState(null);
  useEffect(() => {
    let live = true;
    apiExperimentControllerGetExperimentRuns(1)
      .then((res) => live && setRun(res?.runs?.[0] || null))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [writing]);
  const images = runImages(run);
  return (
    <Section
      title={error ? t("The scan ended early") : t("Your scan is finished")}
      sx={{ background: error ? C.sunken : C.accentSoft }}
    >
      {error && <Note tone="error" sx={{ mb: 1 }}>{t(error)}</Note>}
      {writing > 0 && <Note sx={{ mb: 1 }}>{t("The image is still being written. It appears here when it is ready.")}</Note>}
      <Box sx={{ display: "flex", flexWrap: "wrap", gap: 1 }}>
        {images.slice(0, 4).map((image, i) => (
          <Btn
            key={image.path}
            primary={i === 0}
            title={image.name}
            onClick={() => dispatch(openViewer({ url: image.path, fileName: image.area || image.name }))}
          >
            {images.length === 1 ? t("See the image") : image.area || t("See image {n}", { n: i + 1 })}
          </Btn>
        ))}
      </Box>
      <Note sx={{ mt: images.length ? 1 : 0 }}>
        <TextBtn onClick={onShowScanned}>{t("All scanned slides")}</TextBtn>
      </Note>
    </Section>
  );
};

const RunPanel = ({ plan, run, starting, busy, hint, startedAt, onStart, onShowScanned }) => {
  const t = useT();
  const running = starting || BUSY.includes(run?.status);
  // ended while this app watched it, with at least one field taken
  const done = useFieldsDone() > 0;
  const was = useRef(false);
  const [finished, setFinished] = useState(false);
  useEffect(() => {
    if (running) setFinished(false);
    else if (was.current) setFinished(true);
    was.current = running;
  }, [running]);

  if (running) {
    return <Progress run={run} starting={starting} total={plan?.total?.fields || 0} startedAt={startedAt} />;
  }
  const slides = plan?.slides.filter((s) => s.fields).length || 0;
  return (
    <>
      {finished && (done || run?.error) && (
        <Finished error={run?.error} writing={run?.writer?.stitchedPending || 0} onShowScanned={onShowScanned} />
      )}
      <Section step={4} title={t("Scan")}>
        {plan ? (
          <Box
            sx={{
              display: "grid",
              gridTemplateColumns: "auto 1fr auto 1fr",
              columnGap: 1,
              rowGap: 0.5,
              alignItems: "baseline",
              mb: 1.5,
            }}
          >
            <Label>{t("Images")}</Label>
            <Value>{plan.total.sections}</Value>
            <Label>{t("Fields")}</Label>
            <Value>{plan.total.fields}</Value>
            <Label>{t("Time")}</Label>
            <Value>~{formatSeconds(plan.total.seconds)}</Value>
            <Label>{t("Size")}</Label>
            <Value>~{formatBytes(plan.total.bytes)}</Value>
          </Box>
        ) : (
          <Note tone="warn" sx={{ mb: 1.5 }}>{hint}</Note>
        )}
        <Btn primary disabled={!plan || busy} onClick={onStart} sx={{ width: "100%" }}>
          {plan ? t(slides === 1 ? "Scan 1 slide" : "Scan {n} slides", { n: slides }) : t("Scan")}
        </Btn>
      </Section>
    </>
  );
};

export default RunPanel;
