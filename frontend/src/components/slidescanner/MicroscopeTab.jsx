// Microscope tab: one slide live. Beside the image the slides to go to, the tray as navigator
// (double-click to go), the objective, the light and exposure of the scan as the live image
// shows them, the focus of this slide, and two corners that mark an area to scan.
import React, { useEffect, useRef, useState } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";
import { Box } from "@mui/material";

import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import { apiStageMapGotoPosition } from "../../backendapi/apiStageMapController";
import apiObjectiveControllerMoveToObjective from "../../backendapi/apiObjectiveControllerMoveToObjective";
import apiLaserControllerSetLaserActive from "../../backendapi/apiLaserControllerSetLaserActive";
import apiLaserControllerSetLaserValue from "../../backendapi/apiLaserControllerSetLaserValue";
import apiSettingsControllerSetDetectorParameterValue from "../../backendapi/apiSettingsControllerSetDetectorParameterValue";
import useReadPosition from "../../hooks/useReadPosition";
import { useT } from "../../i18n";
import { getPositionState } from "../../state/slices/PositionSlice";
import { switchLiveDetector } from "../../utils/liveDetector";
import { Btn, C, Label, Note, Section, Value } from "./bench";
import { LightRows } from "./ScanSettings";
import { FocusLine } from "./SlideRows";
import TrayMap from "./TrayMap";
import { errorText, formatUm, manualSection, placeOn, slideView, slotAt } from "./slideScanner";

/** Stage position, on its own: it changes all the time while the stage moves. */
const Where = () => {
  const position = useSelector(getPositionState);
  return (
    <Box sx={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", columnGap: 1 }}>
      {["X", "Y", "Z"].map((axis) => (
        <Box key={axis}>
          <Label>{axis}</Label>
          <Value sx={{ display: "block" }}>{formatUm(position?.[axis.toLowerCase()])} µm</Value>
        </Box>
      ))}
    </Box>
  );
};

const APPLY_MS = 300; // after the last key: "60" on the way to "600" is not sent

const MicroscopeTab = ({
  info,
  slides,
  found,
  overview,
  profile,
  focus,
  focusing,
  reasons,
  slot,
  running,
  onSlot,
  onBack,
  onProfile,
  onFocus,
  onStopFocus,
  onKeepFocus,
  onAddArea,
  onChanged,
}) => {
  const t = useT();
  const dispatch = useDispatch();
  const store = useStore();
  const readPosition = useReadPosition();
  const known = useSelector((state) => Number.isFinite(getPositionState(state)?.x));
  const lit = useSelector((state) => !!state.laserState?.lasers?.[profile.light]?.enabled);
  const [corner, setCorner] = useState(null);
  const [note, setNote] = useState(null);

  useEffect(() => {
    if (info.camera) {
      switchLiveDetector(dispatch, store.getState, info.camera, { start: true }).catch(() => {});
    }
  }, [dispatch, store, info.camera]);

  const say = (tone, text) => setNote({ tone, text });
  const failed = (fallback) => (e) => say("error", errorText(e, fallback));

  const { slots } = info.tray;
  const current = info.objectives.current;
  const lens = info.objectives.slots.find((o) => o.slot === current);
  const scanLens = info.objectives.slots.find((o) => o.slot === profile.objectiveSlot);
  const go = (x, y) => {
    if (running) return;
    apiStageMapGotoPosition(x, y).catch(failed(t("The stage did not move.")));
  };
  const goToSlide = (s) => {
    onSlot(s.slot);
    const place = placeOn(s, found[s.slot], slots.find((q) => q.slot === s.slot));
    go(place.x, place.y);
  };

  // -- the light and exposure of the scan, on the microscope ---------------------------------
  const setExposure = () =>
    profile.exposureMs > 0 && info.camera
      ? apiSettingsControllerSetDetectorParameterValue({
          detectorName: info.camera, name: "exposure", value: profile.exposureMs,
        })
      : Promise.resolve();
  const switchLight = (on) =>
    (on
      ? setExposure().then(() => apiLaserControllerSetLaserValue(profile.light, profile.intensity))
      : Promise.resolve()
    )
      .then(() => apiLaserControllerSetLaserActive(profile.light, on))
      .catch(failed(t("The light did not switch.")));
  // a value changed here is seen at once
  const pending = useRef({ timer: null, patch: {} });
  const applyRef = useRef(null);
  applyRef.current = (patch) => {
    if ("exposureMs" in patch) setExposure().catch(failed(t("The exposure was not set.")));
    if ("intensity" in patch && lit) {
      apiLaserControllerSetLaserValue(profile.light, profile.intensity)
        .catch(failed(t("The light did not switch.")));
    }
  };
  const change = (patch) => {
    const p = pending.current;
    onProfile(patch);
    p.patch = { ...p.patch, ...patch };
    clearTimeout(p.timer);
    p.timer = setTimeout(() => {
      applyRef.current(p.patch);
      p.patch = {};
    }, APPLY_MS);
  };
  useEffect(() => {
    const p = pending.current;
    return () => clearTimeout(p.timer);
  }, []);

  // -- focus -----------------------------------------------------------------------------------
  /** ``then`` with the slide under the objective and the stage position. */
  const onSlideHere = (then) => () => {
    const here = readPosition();
    const at = slotAt(slots, here.x, here.y);
    if (!at) {
      say("warn", t("There is no slide under the objective."));
      return;
    }
    setNote(null);
    onSlot(at.slot);
    then(at.slot, here);
  };
  const autofocus = onSlideHere((n, { x, y }) => onFocus(n, { x, y }));
  const keepFocus = onSlideHere((n, { z }) => onKeepFocus(n, { z, objectiveSlot: current }));

  // -- an area by two corners --------------------------------------------------------------------
  const markCorner = () => {
    const here = { x: readPosition().x, y: readPosition().y };
    if (!corner) {
      setCorner(here);
      say("", t("First corner kept. Drive to the opposite corner of the area."));
      return;
    }
    const on = slotAt(slots, corner.x, corner.y);
    if (!on) {
      setCorner(null);
      say("warn", t("The first corner is not on a slide. Start again."));
      return;
    }
    if (slotAt(slots, here.x, here.y) !== on) {
      say("warn", t("The opposite corner is not on the same slide. Drive into slot {n}.", { n: on.slot }));
      return;
    }
    onAddArea(on.slot, manualSection(found, on, corner, here));
    setCorner(null);
    say("", t("Area added to slot {n}.", { n: on.slot }));
  };

  const shown = slots.find((s) => s.slot === slot);
  return (
    <Box sx={{ flex: 1, minHeight: 0, display: "grid", gridTemplateColumns: "1fr 340px" }}>
      <Box sx={{ minWidth: 0, minHeight: 0, position: "relative", background: "#000" }}>
        <LiveViewControlWrapper fill enableStageMovement={!running} />
      </Box>
      <Box sx={{ borderLeft: `1px solid ${C.line}`, background: C.surface, overflowY: "auto" }}>
        <Section>
          <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, flexWrap: "wrap" }}>
            <Btn onClick={onBack} sx={{ mr: 0.5 }}>{t("‹ Slides and settings")}</Btn>
            {slides.map((s) => (
              <Btn
                key={s.slot}
                primary={s.slot === slot}
                disabled={running}
                aria-label={t("Go to slot {n}", { n: s.slot })}
                title={s.name || t("Go to slot {n}", { n: s.slot })}
                onClick={() => goToSlide(s)}
              >
                {s.slot}
              </Btn>
            ))}
          </Box>
        </Section>
        <Section title={t("Where")}>
          <Box sx={{ height: 220, mb: 1 }}>
            <TrayMap
              slots={slots}
              slides={slides}
              found={found}
              overview={overview}
              fov={lens?.fov}
              target={corner}
              view={shown && slideView(slides.find((s) => s.slot === slot), found[slot], shown)}
              only={slot}
              onGo={running ? undefined : go}
            />
          </Box>
          <Where />
          <Note sx={{ mt: 0.5 }}>
            {t("Double-click the map, or the live image, to move there.")}
          </Note>
        </Section>
        <Section title={t("Light and exposure of the scan")}>
          <LightRows info={info} profile={profile} disabled={running} onChange={change} />
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mt: 1 }}>
            <Btn primary={lit} disabled={!profile.light || running} onClick={() => switchLight(true)}>
              {t("Light on")}
            </Btn>
            <Btn disabled={!profile.light || running} onClick={() => switchLight(false)}>
              {t("Off")}
            </Btn>
          </Box>
          {!profile.light && (
            <Note sx={{ mt: 0.5 }}>
              {t("Choose the light: the live image shows it as the scan will use it.")}
            </Note>
          )}
        </Section>
        <Section title={t("Focus of this slide")}>
          <Box sx={{ display: "flex", gap: 1 }}>
            {focusing != null ? (
              <Btn danger onClick={onStopFocus}>{t("Stop")}</Btn>
            ) : (
              <Btn disabled={running || !known} onClick={autofocus}>{t("Autofocus")}</Btn>
            )}
            <Btn
              disabled={running || focusing != null || !known}
              title={t("Focus by hand first; the scan then starts focusing here on this slide")}
              onClick={keepFocus}
            >
              {t("Keep the Z of now")}
            </Btn>
          </Box>
          <Box sx={{ mt: 0.5 }}>
            <FocusLine
              focus={focus[slot]}
              focusing={focusing != null}
              reason={reasons[slot]}
              onForget={() => onKeepFocus(slot, null)}
            />
          </Box>
        </Section>
        <Section title={t("Objective")}>
          <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
            {info.objectives.slots.map((o) => (
              <Btn
                key={o.slot}
                primary={o.slot === current}
                disabled={running || o.slot === current}
                onClick={() =>
                  apiObjectiveControllerMoveToObjective(o.slot)
                    .then(() => setTimeout(onChanged, 1500))
                    .catch(failed(t("The turret did not move.")))
                }
              >
                {o.name}
              </Btn>
            ))}
          </Box>
          {scanLens && scanLens.slot !== current && (
            <Note sx={{ mt: 1 }}>
              {t("Scans use {name}; the turret switches when the scan starts.", { name: scanLens.name })}
            </Note>
          )}
        </Section>
        <Section title={t("Mark an area")}>
          <Note sx={{ mb: 1 }}>
            {t("Drive to one corner of the area, keep it, then to the opposite corner. On the Tray tab you can draw it.")}
          </Note>
          <Box sx={{ display: "flex", gap: 1 }}>
            <Btn disabled={running || !known} onClick={markCorner}>
              {corner ? t("Opposite corner here") : t("First corner here")}
            </Btn>
            {corner && <Btn onClick={() => setCorner(null)}>{t("Cancel")}</Btn>}
          </Box>
        </Section>
        {note && (
          <Box sx={{ position: "sticky", bottom: 0, background: C.surface }}>
            <Section>
              <Note tone={note.tone}>{note.text}</Note>
            </Section>
          </Box>
        )}
      </Box>
    </Box>
  );
};

export default MicroscopeTab;
