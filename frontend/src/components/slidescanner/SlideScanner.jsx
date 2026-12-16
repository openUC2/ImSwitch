// Slide Scanner app: load the tray, take an overview, check the sections found,
// scan. Tabs: Tray (home), Microscope (live view and navigation), Scanned slides.
// Runs on the existing machinery: StageMap prescan + detectTissue, the
// SlideScannerController (overview camera, plan) and the experiment engine.
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box } from "@mui/material";

import {
  apiSlideScannerCaptureTray,
  apiSlideScannerGetInfo,
  apiSlideScannerPlan,
  apiSlideScannerSetOverviewLight,
  apiSlideScannerStart,
} from "../../backendapi/apiSlideScannerController";
import {
  apiStageMapDetectTissue,
  apiStageMapGetScanPicture,
  apiStageMapStartPrescan,
  apiStageMapStopPrescan,
} from "../../backendapi/apiStageMapController";
import apiExperimentControllerGetExperimentStatus from "../../backendapi/apiExperimentControllerGetExperimentStatus";
import apiExperimentControllerGetPlateMapRotation from "../../backendapi/apiExperimentControllerGetPlateMapRotation";
import apiExperimentControllerPauseWorkflow from "../../backendapi/apiExperimentControllerPauseWorkflow";
import apiExperimentControllerResumeExperiment from "../../backendapi/apiExperimentControllerResumeExperiment";
import apiExperimentControllerStopExperiment from "../../backendapi/apiExperimentControllerStopExperiment";
import useStoredState from "../../hooks/useStoredState";
import { useT } from "../../i18n";
import * as experimentStateSlice from "../../state/slices/ExperimentStateSlice";
import { getPositionState } from "../../state/slices/PositionSlice";
import { getStageMapState } from "../../state/slices/StageMapSlice";
import { setMapRotationDeg } from "../../state/slices/WellSelectorSlice";
import { Btn, C, Input, Label, Meter, Note, Row, SANS, Section, Select, Tab, Value } from "./bench";
import MicroscopeTab from "./MicroscopeTab";
import OverviewCameraDialog from "./OverviewCameraDialog";
import ScannedSlides from "./ScannedSlides";
import TrayMap from "./TrayMap";
import {
  detectRequest,
  errorText,
  formatBytes,
  formatSeconds,
  foundFromDetection,
  planRequest,
  prescanObjective,
  prescanRequest,
  scanObjective,
  slidesToScan,
} from "./slideScanner";

const BUSY = ["running", "paused", "stopping"];
const DEFAULT_SLIDES = [1, 2, 3, 4].map((slot) => ({ slot, name: "", scan: slot === 1 }));
const DEFAULT_PROFILE = {
  objectiveSlot: null,
  light: "",
  intensity: 0,
  exposureMs: null,
  focus: "map",
  focusRangeUm: 0,
  overlap: 0.1,
  shading: true,
  stitchedTiff: true,
  pyramid: true,
};

const SlideScanner = () => {
  const t = useT();
  const dispatch = useDispatch();
  const [tab, setTab] = useStoredState("slideScanner.tab", "tray");
  const [info, setInfo] = useState(null);
  const [slides, setSlides] = useStoredState("slideScanner.slides", DEFAULT_SLIDES);
  const [profile, setProfile] = useStoredState("slideScanner.profile", DEFAULT_PROFILE);
  // the last overview and what was found on it stay while the tab is open
  const [found, setFound] = useStoredState("slideScanner.found", {}, window.sessionStorage);
  const [overview, setOverview] = useStoredState("slideScanner.overview", null, window.sessionStorage);
  const [plan, setPlan] = useState(null);
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState(null);
  const [run, setRun] = useState(null);
  const [runStart, setRunStart] = useState(null);
  const [selectedSlot, setSelectedSlot] = useState(null);
  const [calibrating, setCalibrating] = useState(false);
  const [scanPicture, setScanPicture] = useState(null);
  const [now, setNow] = useState(Date.now());
  const position = useSelector(getPositionState);
  const stageMap = useSelector(getStageMapState);
  const workflow = useSelector(experimentStateSlice.getExperimentState);
  const prescanPhase = useRef("");
  const lastPicture = useRef(0);

  const fail = useCallback(
    (e, fallback) => setMessage({ tone: "error", text: errorText(e, fallback) }),
    [],
  );

  const loadInfo = useCallback(
    () =>
      apiSlideScannerGetInfo()
        .then((i) => {
          setInfo(i);
          setProfile((p) =>
            p.objectiveSlot == null
              ? { ...p, objectiveSlot: scanObjective(i.objectives, null)?.slot ?? 0 }
              : p,
          );
        })
        .catch((e) => fail(e, t("The slide scanner does not answer."))),
    [fail, setProfile, t],
  );
  useEffect(() => {
    loadInfo();
  }, [loadInfo]);
  // the tray map turns round with the plate map (setup experiment.plateMapRotationDeg)
  useEffect(() => {
    apiExperimentControllerGetPlateMapRotation()
      .then((r) => dispatch(setMapRotationDeg(r?.degrees)))
      .catch(() => {});
  }, [dispatch]);

  const running = BUSY.includes(run?.status) || busy === "start";
  useEffect(() => {
    let live = true;
    const poll = () =>
      apiExperimentControllerGetExperimentStatus()
        .then((s) => live && setRun(s))
        .catch(() => {});
    poll();
    const id = setInterval(poll, running ? 2000 : 10000);
    return () => {
      live = false;
      clearInterval(id);
    };
  }, [running]);
  useEffect(() => {
    if (!running) return undefined;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [running]);

  // The scan's stitched picture, at most every 3 s while it grows.
  const rev = workflow.scanPicture?.bbox ? workflow.scanPicture.rev : 0; // a reset has no bbox
  useEffect(() => {
    if (!rev) return undefined;
    const wait = Math.max(0, lastPicture.current + 3000 - Date.now());
    const id = setTimeout(() => {
      lastPicture.current = Date.now();
      apiStageMapGetScanPicture(1600)
        .then(({ blob, bbox }) =>
          setScanPicture((old) => {
            if (!bbox) return old;
            if (old?.url) URL.revokeObjectURL(old.url);
            return { url: URL.createObjectURL(blob), bbox };
          }),
        )
        .catch(() => {});
    }, wait);
    return () => clearTimeout(id);
  }, [rev]);

  const scanLens = info && scanObjective(info.objectives, profile.objectiveSlot);

  const detect = useCallback(() => {
    if (!info || !scanLens) return Promise.resolve();
    setBusy("detect");
    return apiStageMapDetectTissue(detectRequest(info.tray.slots, slides, scanLens.fov, profile.overlap))
      .then((res) => {
        if (!res?.success) throw new Error(res?.error || "");
        setFound((prev) => foundFromDetection(res, prev));
        if (res.overview) setOverview({ image: res.overview.image, bounds: res.overview.bounds });
        const warnings = (res.slides || []).flatMap((s) =>
          (s.warnings || []).map((w) => `${s.name}: ${w}`),
        );
        setMessage(warnings.length ? { tone: "warn", text: warnings.join(" ") } : null);
      })
      .catch((e) => fail(e, t("Finding the sections failed.")))
      .finally(() => setBusy(""));
  }, [info, scanLens, slides, profile.overlap, setFound, setOverview, fail, t]);
  const detectRef = useRef(detect);
  detectRef.current = detect;

  // A prescan ends over the socket (prescanRunning true, then false): then find the sections.
  const prescanRunning = !!stageMap?.status?.prescanRunning;
  useEffect(() => {
    if (prescanRunning && prescanPhase.current === "started") prescanPhase.current = "running";
    if (!prescanRunning && prescanPhase.current === "running") {
      prescanPhase.current = "";
      detectRef.current();
    }
  }, [prescanRunning]);

  // The tiles depend on the field of the objective that scans: find them again for another.
  const tiledFor = useRef(`${profile.objectiveSlot}/${profile.overlap}`);
  useEffect(() => {
    const key = `${profile.objectiveSlot}/${profile.overlap}`;
    if (key === tiledFor.current) return;
    tiledFor.current = key;
    if (overview && Object.keys(found).length && !busy) detectRef.current();
  }, [profile.objectiveSlot, profile.overlap, overview, found, busy]);

  const takeOverview = () => {
    const chosen = slidesToScan(slides).map((s) => s.slot);
    if (!chosen.length) {
      setMessage({ tone: "warn", text: t("Tick the slides in the tray first.") });
      return;
    }
    setMessage(null);
    setScanPicture(null);
    if (info.overviewCamera?.calibrated) {
      setBusy("overview");
      apiSlideScannerCaptureTray(chosen)
        .then((res) => {
          setOverview({ image: res.image, bounds: res.bounds });
          return detect();
        })
        .catch((e) => {
          setBusy("");
          fail(e, t("The overview camera picture failed."));
        });
      return;
    }
    const lens = prescanObjective(info.objectives);
    const light = profile.light ? { name: profile.light, intensity: profile.intensity } : null;
    setOverview(null);
    setBusy("prescan");
    prescanPhase.current = "started";
    apiStageMapStartPrescan(
      prescanRequest(info.tray.slots, slides, lens, info.objectives.current, light),
    )
      .then((res) => {
        if (!res?.success) throw new Error(res?.error || "");
      })
      .catch((e) => {
        prescanPhase.current = "";
        setBusy("");
        fail(e, t("The prescan did not start."));
      });
  };
  const request = useMemo(() => planRequest(slides, found, profile), [slides, found, profile]);
  useEffect(() => {
    if (!info || !request.slides.length) {
      setPlan(null);
      return undefined;
    }
    const id = setTimeout(
      () =>
        apiSlideScannerPlan(request)
          .then(setPlan)
          .catch((e) => {
            setPlan(null);
            fail(e, t("The scan could not be planned."));
          }),
      400,
    );
    return () => clearTimeout(id);
  }, [info, request, fail, t]);

  const start = () => {
    setMessage(null);
    setBusy("start");
    dispatch(experimentStateSlice.clearScannedTiles());
    setScanPicture(null);
    setRunStart(Date.now());
    apiSlideScannerStart(request)
      .catch((e) => fail(e, t("The scan did not start.")))
      .finally(() => setBusy(""));
  };

  const toggleSection = (slot, id) =>
    setFound((f) => ({
      ...f,
      [slot]: {
        ...f[slot],
        sections: f[slot].sections.map((s) => (s.id === id ? { ...s, enabled: !s.enabled } : s)),
      },
    }));
  const setSlide = (slot, patch) =>
    setSlides((list) => list.map((s) => (s.slot === slot ? { ...s, ...patch } : s)));
  const addArea = (slot, section) => {
    setFound((f) => ({
      ...f,
      [slot]: {
        ...(f[slot] || { blank: null, ink: [], warnings: [] }),
        sections: [...(f[slot]?.sections || []), section],
      },
    }));
    setSlide(slot, { scan: true }); // a marked area is meant to be scanned
  };

  const done = workflow.scannedTiles?.length || 0;
  const total = plan?.total?.fields || 0;
  const elapsed = runStart ? (now - runStart) / 1000 : 0;
  // time per field from the first field on: the focus map before it is no field's
  const [firstField, setFirstField] = useState(null);
  useEffect(() => {
    setFirstField((f) => (done ? f || { at: Date.now(), n: done } : null));
  }, [done]);
  const left =
    firstField && done > firstField.n && total > done
      ? ((now - firstField.at) / 1000 / (done - firstField.n)) * (total - done)
      : null;
  let statusText = t("Ready");
  if (busy === "prescan") statusText = t("Prescan");
  else if (busy === "overview") statusText = t("Overview camera");
  else if (busy === "detect") statusText = t("Finding sections");
  else if (running) {
    statusText = total ? `${t("Scanning")} ${Math.round((100 * done) / total)} %` : t("Scanning");
  }

  return (
    <Box
      sx={{
        display: "flex",
        flexDirection: "column",
        flex: 1,
        width: "100%",
        height: "100%",
        minHeight: 0,
        background: C.page,
        color: C.ink,
        fontFamily: SANS,
      }}
    >
      <Box
        sx={{
          display: "flex",
          alignItems: "stretch",
          height: 44,
          px: 2,
          gap: 2,
          background: C.navy,
          color: "#fff",
          flex: "0 0 auto",
        }}
      >
        <Box sx={{ display: "flex", alignItems: "baseline", gap: 1.5, alignSelf: "center" }}>
          <Box component="span" sx={{ fontSize: 15, fontWeight: 600 }}>
            {t("Slide scanner")}
          </Box>
          <Label sx={{ color: "rgba(255,255,255,.65)" }}>{info?.tray?.name || ""}</Label>
        </Box>
        <Box sx={{ display: "flex", ml: 2 }}>
          <Tab active={tab === "tray"} onClick={() => setTab("tray")}>
            {t("Tray")}
          </Tab>
          <Tab active={tab === "microscope"} onClick={() => setTab("microscope")}>
            {t("Microscope")}
          </Tab>
          <Tab active={tab === "scanned"} onClick={() => setTab("scanned")}>
            {t("Scanned slides")}
          </Tab>
        </Box>
        <Box sx={{ ml: "auto", alignSelf: "center" }}>
          <Label sx={{ color: "rgba(255,255,255,.85)" }}>{statusText}</Label>
        </Box>
      </Box>

      {tab === "tray" && (
        <Box sx={{ flex: 1, minHeight: 0, display: "grid", gridTemplateColumns: "1fr 360px" }}>
          <Box sx={{ minWidth: 0, minHeight: 0, p: 2, display: "flex", flexDirection: "column" }}>
            <Box sx={{ flex: 1, minHeight: 0 }}>
              {info && (
                <TrayMap
                  slots={info.tray.slots}
                  slides={slides}
                  found={found}
                  overview={busy === "prescan" ? null : overview}
                  strips={busy === "prescan" ? stageMap?.tiles || [] : []}
                  scanned={running || done ? workflow.scannedTiles || [] : []}
                  scanPicture={scanPicture}
                  position={position}
                  fov={scanLens?.fov}
                  selectedSlot={selectedSlot}
                  onSelectSlot={setSelectedSlot}
                  onToggleSection={running ? undefined : toggleSection}
                />
              )}
            </Box>
            <Note sx={{ pt: 1 }}>
              {t(
                "Blue: sections that will be scanned (click one to leave it out). Hatched: pen ink. Green ring: clear glass for the shading reference. Red: the objective.",
              )}
            </Note>
          </Box>

          <Box
            sx={{
              borderLeft: `1px solid ${C.line}`,
              background: C.surface,
              overflowY: "auto",
              minHeight: 0,
            }}
          >
            {message && (
              <Section>
                <Note tone={message.tone}>{message.text}</Note>
              </Section>
            )}
            <SlidesSection
              t={t}
              slides={slides}
              found={found}
              plan={plan}
              disabled={running}
              selectedSlot={selectedSlot}
              onSelect={setSelectedSlot}
              onChange={setSlide}
            />
            <OverviewSection
              t={t}
              info={info}
              busy={busy}
              running={running}
              hasOverview={!!overview}
              onTake={takeOverview}
              onStopPrescan={() => {
                prescanPhase.current = "";
                apiStageMapStopPrescan().finally(() => setBusy(""));
              }}
              onDetect={() => detect()}
              onCalibrate={() => setCalibrating(true)}
              onLight={(light) => {
                setMessage(null);
                apiSlideScannerSetOverviewLight(light)
                  .then(loadInfo)
                  .catch((e) => fail(e, t("The overview light was not changed.")));
              }}
            />
            <ProfileSection
              t={t}
              info={info}
              profile={profile}
              disabled={running}
              onChange={(patch) => setProfile((p) => ({ ...p, ...patch }))}
            />
            {running ? (
              <RunSection
                t={t}
                run={run}
                starting={busy === "start"}
                done={done}
                total={total}
                elapsed={elapsed}
                left={left}
              />
            ) : (
              <Section title={t("Scan")}>
                {plan ? (
                  <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", rowGap: 0.5, mb: 1.5 }}>
                    <Label>{t("Sections")}</Label>
                    <Value>{plan.total.sections}</Value>
                    <Label>{t("Fields")}</Label>
                    <Value>{plan.total.fields}</Value>
                    <Label>{t("Time")}</Label>
                    <Value>~{formatSeconds(plan.total.seconds)}</Value>
                    <Label>{t("Size")}</Label>
                    <Value>~{formatBytes(plan.total.bytes)}</Value>
                  </Box>
                ) : (
                  <Note sx={{ mb: 1.5 }}>
                    {t("Take an overview: the sections found on the ticked slides are scanned.")}
                  </Note>
                )}
                <Btn primary disabled={!plan || !!busy} onClick={start} sx={{ width: "100%" }}>
                  {plan
                    ? t("Scan {n} slide(s)", { n: plan.slides.filter((s) => s.fields).length })
                    : t("Scan")}
                </Btn>
              </Section>
            )}
            {running && (
              <Section>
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
            )}
            {!running && runStart && done > 0 && (
              <Section>
                <Note>
                  {t("Last scan: {n} fields.", { n: done })}{" "}
                  <Box
                    component="button"
                    type="button"
                    onClick={() => setTab("scanned")}
                    sx={{ border: 0, p: 0, background: "none", color: C.accent, cursor: "pointer" }}
                  >
                    {t("Open in Scanned slides")}
                  </Box>
                </Note>
              </Section>
            )}
          </Box>
        </Box>
      )}

      {tab === "microscope" && info && (
        <MicroscopeTab
          info={info}
          slides={slides}
          found={found}
          overview={overview}
          position={position}
          scanLens={scanLens}
          running={running}
          onAddArea={addArea}
          onChanged={loadInfo}
        />
      )}
      {tab === "scanned" && <ScannedSlides running={running} />}

      {calibrating && info && (
        <OverviewCameraDialog
          info={info}
          onClose={(changed) => {
            setCalibrating(false);
            if (changed) loadInfo();
          }}
        />
      )}
    </Box>
  );
};

const SlidesSection = ({ t, slides, found, plan, disabled, selectedSlot, onSelect, onChange }) => (
  <Section title={t("Slides in the tray")}>
    {slides.map((s) => {
      const f = found[s.slot];
      const on = (f?.sections || []).filter((x) => x.enabled).length;
      const planned = plan?.slides?.find((p) => p.slot === s.slot);
      let summary = s.scan ? t("not looked at") : t("left out");
      if (s.scan && f) {
        summary = on ? `${on} ${t(on === 1 ? "section" : "sections")}` : t("no tissue");
        if (planned) summary += ` · ${formatSeconds(planned.seconds)}`;
      }
      return (
        <Box
          key={s.slot}
          onClick={() => onSelect(s.slot)}
          sx={{
            display: "grid",
            gridTemplateColumns: "20px 44px 1fr",
            alignItems: "center",
            columnGap: 1,
            py: 0.5,
            borderLeft: `2px solid ${selectedSlot === s.slot ? C.accent : "transparent"}`,
            pl: 0.75,
            ml: -1,
          }}
        >
          <input
            type="checkbox"
            aria-label={t("Scan slot {n}", { n: s.slot })}
            checked={!!s.scan}
            disabled={disabled}
            onChange={(e) => onChange(s.slot, { scan: e.target.checked })}
          />
          <Label>{`${t("Slot")} ${s.slot}`}</Label>
          <Box sx={{ minWidth: 0 }}>
            <Input
              value={s.name}
              placeholder={t("Slide name")}
              disabled={disabled}
              onChange={(e) => onChange(s.slot, { name: e.target.value })}
            />
            <Note sx={{ fontSize: 11, mt: 0.25 }}>{summary}</Note>
          </Box>
        </Box>
      );
    })}
  </Section>
);

const OverviewSection = ({
  t,
  info,
  busy,
  running,
  hasOverview,
  onTake,
  onStopPrescan,
  onDetect,
  onCalibrate,
  onLight,
}) => {
  const camera = info?.overviewCamera || {};
  const lens = info && prescanObjective(info.objectives);
  return (
    <Section title={t("Overview")}>
      <Box sx={{ display: "flex", gap: 1, alignItems: "center", mb: 1 }}>
        {busy === "prescan" ? (
          <Btn onClick={onStopPrescan}>{t("Stop prescan")}</Btn>
        ) : (
          <Btn primary={!hasOverview} disabled={!info || !!busy || running} onClick={onTake}>
            {busy === "overview" || busy === "detect" ? t("Working…") : t("Take overview")}
          </Btn>
        )}
        {hasOverview && (
          <Btn small disabled={!!busy || running} onClick={onDetect}>
            {t("Find sections again")}
          </Btn>
        )}
      </Box>
      <Note>
        {camera.calibrated
          ? t("With the overview camera {name} ({source}).", {
              name: camera.name,
              source: camera.source,
            })
          : t("A fast prescan with the {lens} objective: the stage sweeps the ticked slides.", {
              lens: lens?.name || "",
            })}{" "}
        {camera.name && (
          <Box
            component="button"
            type="button"
            onClick={onCalibrate}
            disabled={running}
            sx={{ border: 0, p: 0, background: "none", color: C.accent, cursor: "pointer", font: "inherit" }}
          >
            {camera.calibrated ? t("Calibrate again") : t("Calibrate the overview camera")}
          </Box>
        )}
      </Note>
      {camera.name && info.overviewLights?.length > 0 && (
        <OverviewLight
          key={`${camera.light?.name} ${camera.light?.value}`}
          t={t}
          light={camera.light}
          lights={info.overviewLights}
          changed={camera.lightChanged}
          disabled={!!busy || running}
          onChange={onLight}
        />
      )}
    </Section>
  );
};

/** The light for overview pictures, on only while they are taken; saved in the setup. */
const OverviewLight = ({ t, light, lights, changed, disabled, onChange }) => {
  const [value, setValue] = useState(light?.value ?? 0);
  const max = lights.find((l) => l.name === light?.name)?.max;
  return (
    <>
      <Row label={t("Camera light")}>
        <Select
          value={light?.name || ""}
          disabled={disabled}
          title={t("On, and all other lights off, while the overview camera takes pictures")}
          onChange={(name) =>
            onChange({ name, value: Math.min(255, lights.find((l) => l.name === name)?.max ?? 255) })
          }
          options={[{ value: "", label: t("As set by hand") }].concat(
            lights.map((l) => ({ value: l.name, label: l.name })),
          )}
          sx={{ flex: 1 }}
        />
        {light && (
          <Input
            type="number"
            min={1}
            max={max}
            value={value}
            disabled={disabled}
            aria-label={t("Intensity of the overview light")}
            title={t("Intensity ({min}–{max})", { min: 1, max })}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
            onBlur={() => Number(value) !== light.value && onChange({ name: light.name, value: Number(value) })}
            sx={{ width: 84, flex: "0 0 84px" }}
          />
        )}
      </Row>
      {changed && (
        <Note tone="warn">
          {t("The white reference was taken in another light: calibrate the overview camera with the stage again.")}
        </Note>
      )}
    </>
  );
};

const ProfileSection = ({ t, info, profile, disabled, onChange }) => {
  const objectives = info?.objectives?.slots || [];
  const lights = info?.lights || [];
  const light = lights.find((l) => l.name === profile.light);
  return (
    <Section title={t("How to scan")}>
      <Row label={t("Objective")}>
        <Select
          value={profile.objectiveSlot ?? ""}
          disabled={disabled}
          onChange={(v) => onChange({ objectiveSlot: Number(v) })}
          options={objectives.map((o) => ({
            value: o.slot,
            label: `${o.name} · ${Math.round(o.fov.x)} × ${Math.round(o.fov.y)} µm`,
          }))}
          sx={{ flex: 1 }}
        />
      </Row>
      <Row label={t("Light")}>
        <Select
          value={profile.light}
          disabled={disabled}
          onChange={(v) => onChange({ light: v })}
          options={[{ value: "", label: t("As set by hand") }].concat(
            lights.map((l) => ({ value: l.name, label: l.name })),
          )}
          sx={{ flex: 1 }}
        />
        {light && (
          <Input
            type="number"
            min={light.min}
            max={light.max}
            value={profile.intensity}
            disabled={disabled}
            title={t("Intensity ({min}–{max})", { min: light.min, max: light.max })}
            onChange={(e) => onChange({ intensity: Number(e.target.value) || 0 })}
            sx={{ width: 84, flex: "0 0 84px" }}
          />
        )}
      </Row>
      <Row label={t("Exposure")}>
        <Input
          type="number"
          min={0}
          placeholder={t("objective's own")}
          value={profile.exposureMs ?? ""}
          disabled={disabled}
          onChange={(e) =>
            onChange({ exposureMs: e.target.value === "" ? null : Number(e.target.value) })
          }
        />
        <Label sx={{ textTransform: "none" }}>ms</Label>
      </Row>
      <Row label={t("Focus")}>
        <Select
          value={profile.focus}
          disabled={disabled}
          onChange={(v) => onChange({ focus: v })}
          options={[
            { value: "map", label: t("Focus map per section") },
            { value: "none", label: t("Keep the current focus") },
          ]}
          sx={{ flex: 1 }}
        />
      </Row>
      <Row label={t("Overlap")}>
        <Select
          value={String(profile.overlap)}
          disabled={disabled}
          onChange={(v) => onChange({ overlap: Number(v) })}
          options={[0.05, 0.1, 0.15, 0.2].map((v) => ({ value: String(v), label: `${v * 100} %` }))}
          sx={{ flex: 1 }}
        />
      </Row>
      <Row label={t("Shading")}>
        <Box component="label" sx={{ display: "flex", alignItems: "center", gap: 1, fontSize: 13 }}>
          <input
            type="checkbox"
            checked={!!profile.shading}
            disabled={disabled}
            onChange={(e) => onChange({ shading: e.target.checked })}
          />
          {t("Correct with clear glass")}
        </Box>
      </Row>
      <Row label={t("Files")}>
        <Box component="label" sx={{ display: "flex", alignItems: "center", gap: 1, fontSize: 13 }}>
          <input
            type="checkbox"
            checked={!!profile.stitchedTiff}
            disabled={disabled}
            onChange={(e) => onChange({ stitchedTiff: e.target.checked })}
          />
          {t("OME-Zarr + stitched OME-TIFF")}
        </Box>
      </Row>
    </Section>
  );
};

const RunSection = ({ t, run, starting, done, total, elapsed, left }) => {
  let phase = t("Scanning");
  if (starting && !BUSY.includes(run?.status)) phase = t("Objective and focus map");
  else if (run?.phase === "preparing") phase = t("Measuring the focus map");
  else if (run?.status === "paused") phase = t("Paused");
  else if (run?.status === "stopping") phase = t("Stopping");
  const af = run?.autofocus;
  return (
    <Section title={phase}>
      <Box sx={{ mb: 1 }}>
        <Meter value={total ? done / total : 0} />
      </Box>
      <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", rowGap: 0.5 }}>
        <Label>{t("Fields")}</Label>
        <Value>
          {done} / {total || "–"}
        </Value>
        <Label>{t("Elapsed")}</Label>
        <Value>{formatSeconds(elapsed)}</Value>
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
    </Section>
  );
};

export default SlideScanner;
