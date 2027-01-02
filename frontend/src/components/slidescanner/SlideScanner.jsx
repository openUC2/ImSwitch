// Slide Scanner app: load the tray, take an overview, check what is scanned, scan.
// Tabs: Tray (home: the slides, the map, the settings), Microscope (one slide live),
// Scanned slides. A row of the slide list switches between the two for its slide.
// Runs on the existing machinery: StageMap prescan + detectTissue, the
// SlideScannerController (overview camera, plan) and the experiment engine.
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";
import { Box } from "@mui/material";

import {
  apiSlideScannerCaptureTray,
  apiSlideScannerFocusSlide,
  apiSlideScannerGetInfo,
  apiSlideScannerPlan,
  apiSlideScannerSetOverviewLight,
  apiSlideScannerStart,
} from "../../backendapi/apiSlideScannerController";
import {
  apiStageMapDetectTissue,
  apiStageMapGotoPosition,
  apiStageMapStartPrescan,
  apiStageMapStopPrescan,
} from "../../backendapi/apiStageMapController";
import { apiAutofocusControllerStopAutofocus } from "../../backendapi/apiAutofocusControllerFindSample";
import apiExperimentControllerGetExperimentStatus from "../../backendapi/apiExperimentControllerGetExperimentStatus";
import apiExperimentControllerGetPlateMapRotation from "../../backendapi/apiExperimentControllerGetPlateMapRotation";
import { replacedByTissue, tissueAreaPoints } from "../../axon/tissueAreas";
import { wellLayoutDevelopment as slideHolderLayout } from "../../axon/WellSelectorUtils";
import useReadPosition from "../../hooks/useReadPosition";
import useStoredState from "../../hooks/useStoredState";
import { useT } from "../../i18n";
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentStateSlice from "../../state/slices/ExperimentStateSlice";
import { getStageMapState } from "../../state/slices/StageMapSlice";
import { setMapRotationDeg } from "../../state/slices/WellSelectorSlice";
import { openApp } from "../../utils/openApp";
import { Btn, C, Input, Label, Note, Row, SANS, Section, Select, Tab, TextBtn } from "./bench";
import MicroscopeTab from "./MicroscopeTab";
import OverviewCameraDialog from "./OverviewCameraDialog";
import RunPanel, { BUSY, useFieldsDone } from "./RunPanel";
import ScannedSlides from "./ScannedSlides";
import ScanSettings from "./ScanSettings";
import SlideRows from "./SlideRows";
import TrayMap from "./TrayMap";
import {
  asDetection,
  detectRequest,
  errorText,
  foundFromDetection,
  manualSection,
  placeOn,
  planRequest,
  prescanObjective,
  prescanRequest,
  scanObjective,
  slidesToScan,
  slideView,
  slotAt,
} from "./slideScanner";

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
  strobed: false,
};

/** Percent done in the header, on its own: it changes with every field. */
const ScanStatus = ({ total }) => {
  const t = useT();
  const done = useFieldsDone();
  return total ? `${t("Scanning")} ${Math.round((100 * done) / total)} %` : t("Scanning");
};

const SlideScanner = () => {
  const t = useT();
  const dispatch = useDispatch();
  const store = useStore();
  const readPosition = useReadPosition();
  const [tab, setTab] = useStoredState("slideScanner.tab", "tray");
  const [info, setInfo] = useState(null);
  const [slides, setSlides] = useStoredState("slideScanner.slides", DEFAULT_SLIDES);
  const [profile, setProfile] = useStoredState("slideScanner.profile", DEFAULT_PROFILE);
  // the last overview and what was found on it stay while the tab is open
  const [found, setFound] = useStoredState("slideScanner.found", {}, window.sessionStorage);
  const [overview, setOverview] = useStoredState("slideScanner.overview", null, window.sessionStorage);
  // {slot: {z, objectiveSlot}}: slides focused on their own. Not kept longer: other slides, or a
  // stage that was homed, need another Z
  const [focus, setFocus] = useStoredState("slideScanner.focus", {}, window.sessionStorage);
  const [focusing, setFocusing] = useState(null); // the slot being focused
  const [reasons, setReasons] = useState({}); // {slot: why it has no focus}
  const [plan, setPlan] = useState(null);
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState(null);
  const [run, setRun] = useState(null);
  const [runStart, setRunStart] = useState(null);
  const [selectedSlot, setSelectedSlot] = useState(null);
  const [shownSlot, setShownSlot] = useState(null); // the map shows this slide only
  const [drawing, setDrawing] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const stageMap = useSelector(getStageMapState);
  const prescanPhase = useRef("");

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
  const active = running || run?.writer?.stitchedPending > 0; // its image is still being written
  useEffect(() => {
    let live = true;
    const poll = () =>
      apiExperimentControllerGetExperimentStatus()
        .then((s) => live && setRun(s))
        .catch(() => {});
    poll();
    const id = setInterval(poll, active ? 2000 : 10000);
    return () => {
      live = false;
      clearInterval(id);
    };
  }, [active]);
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
    dispatch(experimentStateSlice.clearScannedTiles());
    // new slides lie at another height
    const kept = (all) => Object.fromEntries(Object.entries(all).filter(([k]) => !chosen.includes(Number(k))));
    setFocus(kept);
    setReasons(kept);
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

  const slots = useMemo(() => info?.tray?.slots || [], [info]);
  const request = useMemo(
    () => planRequest(slides, found, profile, slots, focus),
    [slides, found, profile, slots, focus],
  );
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
    setDrawing(false);
    setRunStart(Date.now());
    apiSlideScannerStart(request)
      // a strobed scan was chosen, and the stage controller cannot do it
      .then((started) => started?.run?.note && setMessage({ tone: "warn", text: started.run.note }))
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

  const changeProfile = (patch) => setProfile((p) => ({ ...p, ...patch }));
  const removeSection = (slot, id) =>
    setFound((f) => ({
      ...f,
      [slot]: { ...f[slot], sections: f[slot].sections.filter((s) => s.id !== id) },
    }));
  const slideOf = (n) => slides.find((s) => s.slot === n);
  const slotOf = (n) => slots.find((s) => s.slot === n);
  const draw = (a, b) => {
    const slot = slotAt(slots, a.x, a.y);
    if (!slot) {
      setMessage({ tone: "warn", text: t("Start on a slide to draw an area.") });
      return;
    }
    setMessage(null);
    addArea(slot.slot, manualSection(found, slot, a, b));
    if (slideOf(slot.slot)?.roi === "whole") setSlide(slot.slot, { roi: "own" });
    setSelectedSlot(slot.slot);
  };

  // -- one slide: look at it, focus on it ------------------------------------------------------
  const chooseSlot = (n) => {
    setSelectedSlot(n);
    if (shownSlot != null) setShownSlot(n);
  };
  const showLive = (n) => {
    const { x, y } = placeOn(slideOf(n), found[n], slotOf(n));
    setSelectedSlot(n);
    setTab("microscope");
    apiStageMapGotoPosition(x, y).catch((e) => fail(e, t("The stage did not move.")));
  };
  const focusOn = (n, place = placeOn(slideOf(n), found[n], slotOf(n))) => {
    setSelectedSlot(n);
    setFocusing(n);
    setReasons((all) => ({ ...all, [n]: "" }));
    apiSlideScannerFocusSlide({ ...place, profile })
      .then((f) => setFocus((all) => ({ ...all, [n]: f })))
      .catch((e) =>
        setReasons((all) => ({ ...all, [n]: errorText(e, t("The autofocus failed.")) })),
      )
      .finally(() => setFocusing(null));
  };
  const keepFocus = (n, f) => {
    setReasons((all) => ({ ...all, [n]: "" }));
    setFocus(({ [n]: _, ...others }) => (f ? { ...others, [n]: f } : others));
  };
  const stopFocus = () => apiAutofocusControllerStopAutofocus().catch(() => {});

  /** The areas as positions of the multi-dimensional acquisition, for what this app leaves out. */
  const openAcquisition = () => {
    const { points } = tissueAreaPoints(asDetection(slides, found, slots), {
      fovX: scanLens.fov.x,
      fovY: scanLens.fov.y,
      overlap: profile.overlap,
      z: readPosition().z ?? 0,
    });
    const onSlides = slots.map((q) => ({
      minX: q.x - q.width / 2, maxX: q.x + q.width / 2, minY: q.y - q.height / 2, maxY: q.y + q.height / 2,
    }));
    dispatch(experimentSlice.setWellLayout(slideHolderLayout));
    replacedByTissue(store.getState().experimentState.pointList, onSlides)
      .sort((a, b) => b - a)
      .forEach((index) => dispatch(experimentSlice.removePoint(index)));
    points.forEach((p) => dispatch(experimentSlice.createPoint(p)));
    openApp("wellSelector");
  };

  // what is missing before the scan can start
  let hint = t("Take an overview (step 2): the tissue found is scanned.");
  if (!slidesToScan(slides).length) hint = t("Tick the slides to scan (step 1).");
  else if (request.slides.length) hint = t("Planning the scan…");
  else if (Object.keys(found).length) {
    hint = t("Nothing to scan on the ticked slides: draw an area, or choose \"Whole slide\".");
  }
  let statusText = t("Ready");
  if (busy === "prescan") statusText = t("Prescan");
  else if (busy === "overview") statusText = t("Overview camera");
  else if (busy === "detect") statusText = t("Finding sections");
  else if (running) statusText = <ScanStatus total={plan?.total?.fields || 0} />;
  else if (focusing) statusText = t("Focusing on slot {n}", { n: focusing });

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
          <Box sx={{ minWidth: 0, minHeight: 0, p: 2, pt: 1, display: "flex", flexDirection: "column" }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, pb: 1, flexWrap: "wrap" }}>
              <Btn small primary={shownSlot == null} onClick={() => setShownSlot(null)}>
                {t("All slides")}
              </Btn>
              {slots.map(({ slot }) => (
                <Btn
                  key={slot}
                  small
                  primary={shownSlot === slot}
                  aria-label={t("Show slot {n}", { n: slot })}
                  title={slideOf(slot)?.name || t("Show slot {n}", { n: slot })}
                  onClick={() => {
                    setSelectedSlot(slot);
                    setShownSlot(slot);
                  }}
                >
                  {slot}
                </Btn>
              ))}
              <Btn
                small
                primary={drawing}
                aria-pressed={drawing}
                disabled={!info || running}
                onClick={() => setDrawing((d) => !d)}
                sx={{ ml: "auto" }}
              >
                {drawing ? t("Done drawing") : t("Draw an area")}
              </Btn>
            </Box>
            <Box sx={{ flex: 1, minHeight: 0 }}>
              {info && (
                <TrayMap
                  slots={slots}
                  slides={slides}
                  found={found}
                  overview={busy === "prescan" ? null : overview}
                  strips={busy === "prescan" ? stageMap?.tiles || [] : []}
                  progress
                  fov={scanLens?.fov}
                  view={shownSlot == null ? null : slideView(slideOf(shownSlot), found[shownSlot], slotOf(shownSlot))}
                  only={shownSlot}
                  selectedSlot={selectedSlot}
                  onSelectSlot={drawing ? undefined : chooseSlot}
                  onToggleSection={running || drawing ? undefined : toggleSection}
                  onRemoveSection={running ? undefined : removeSection}
                  onDraw={drawing && !running ? draw : undefined}
                />
              )}
            </Box>
            <Note sx={{ pt: 1 }}>
              {drawing
                ? t("Drag over a slide to mark an area. × deletes a drawn one.")
                : t(
                    "Blue: will be scanned (click a section to leave it out or take it in again). Hatched: pen ink. Green ring: clear glass, to even out the brightness. Red: the objective. The wheel zooms.",
                  )}
            </Note>
          </Box>

          <Box
            sx={{
              borderLeft: `1px solid ${C.line}`,
              background: C.surface,
              display: "flex",
              flexDirection: "column",
              minHeight: 0,
            }}
          >
            <Box sx={{ flex: 1, minHeight: 0, overflowY: "auto" }}>
              {message && (
                <Section>
                  <Note tone={message.tone}>{message.text}</Note>
                </Section>
              )}
              <Section step={1} done={slides.some((s) => s.scan)} title={t("Slides in the tray")}>
                <SlideRows
                  slides={slides}
                  found={found}
                  plan={plan}
                  focus={focus}
                  focusing={focusing}
                  reasons={reasons}
                  running={running}
                  busy={!info || !!busy || focusing != null}
                  selectedSlot={selectedSlot}
                  onSelect={chooseSlot}
                  onChange={setSlide}
                  onLive={showLive}
                  onFocus={(n) => focusOn(n)}
                  onStopFocus={stopFocus}
                  onForgetFocus={(n) => keepFocus(n, null)}
                />
              </Section>
              <OverviewSection
                t={t}
                info={info}
                busy={busy}
                running={running || focusing != null}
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
              <ScanSettings
                info={info}
                profile={profile}
                bytes={plan?.total?.bytes || 0}
                disabled={running}
                onChange={changeProfile}
                onOpenAcquisition={request.slides.length ? openAcquisition : undefined}
              />
            </Box>
            <Box sx={{ flex: "0 0 auto", boxShadow: "0 -2px 6px rgba(0,0,0,.08)" }}>
              <RunPanel
                plan={plan}
                run={run}
                starting={busy === "start"}
                busy={!!busy || focusing != null}
                hint={hint}
                startedAt={runStart}
                onStart={start}
                onShowScanned={() => setTab("scanned")}
              />
            </Box>
          </Box>
        </Box>
      )}

      {tab === "microscope" && info && (
        <MicroscopeTab
          info={info}
          slides={slides}
          found={found}
          overview={overview}
          profile={profile}
          focus={focus}
          focusing={focusing}
          reasons={reasons}
          slot={selectedSlot}
          running={running}
          onSlot={chooseSlot}
          onBack={() => setTab("tray")}
          onProfile={changeProfile}
          onFocus={focusOn}
          onStopFocus={stopFocus}
          onKeepFocus={keepFocus}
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
    <Section step={2} done={hasOverview} title={t("Overview")}>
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
          <TextBtn onClick={onCalibrate} disabled={running}>
            {camera.calibrated ? t("Calibrate again") : t("Calibrate the overview camera")}
          </TextBtn>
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

export default SlideScanner;
