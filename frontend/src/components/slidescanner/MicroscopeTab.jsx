// Microscope tab: the live image, and beside it the tray as navigator (double-click
// to go), objective, light, autofocus, and two corners that mark an area to scan.
import React, { useEffect, useState } from "react";
import { useDispatch, useStore } from "react-redux";
import { Box } from "@mui/material";

import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import { apiStageMapGotoPosition } from "../../backendapi/apiStageMapController";
import apiObjectiveControllerMoveToObjective from "../../backendapi/apiObjectiveControllerMoveToObjective";
import apiLaserControllerSetLaserActive from "../../backendapi/apiLaserControllerSetLaserActive";
import apiLaserControllerSetLaserValue from "../../backendapi/apiLaserControllerSetLaserValue";
import apiAutofocusControllerDoAutofocusBackground from "../../backendapi/apiAutofocusControllerDoAutofocusBackground";
import { useT } from "../../i18n";
import { switchLiveDetector } from "../../utils/liveDetector";
import { Btn, C, Input, Label, Note, Row, Section, Select, Value } from "./bench";
import TrayMap from "./TrayMap";
import { errorText, manualSection, slotAt } from "./slideScanner";

const fmt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "–");

const MicroscopeTab = ({ info, slides, found, overview, position, scanLens, running, onAddArea, onChanged }) => {
  const t = useT();
  const dispatch = useDispatch();
  const store = useStore();
  const [light, setLight] = useState(info.lights[0]?.name || "");
  const [intensity, setIntensity] = useState(0);
  const [corner, setCorner] = useState(null);
  const [note, setNote] = useState(null);

  useEffect(() => {
    if (info.camera) {
      switchLiveDetector(dispatch, store.getState, info.camera, { start: true }).catch(() => {});
    }
  }, [dispatch, store, info.camera]);

  const say = (tone, text) => setNote({ tone, text });
  const failed = (fallback) => (e) => say("error", errorText(e, fallback));

  const current = info.objectives.current;
  const lens = info.objectives.slots.find((o) => o.slot === current);
  const go = (x, y) => {
    if (running) return;
    apiStageMapGotoPosition(x, y).catch(failed(t("The stage did not move.")));
  };
  const autofocus = () => {
    const high = (lens?.magnification || 10) >= 10;
    apiAutofocusControllerDoAutofocusBackground({
      rangez: high ? 120 : 300,
      resolutionz: high ? 6 : 15,
    })
      .then(() => say("", t("Autofocus running.")))
      .catch(failed(t("Autofocus did not start.")));
  };
  const switchLight = (on) => {
    apiLaserControllerSetLaserValue(light, intensity)
      .then(() => apiLaserControllerSetLaserActive(light, on))
      .catch(failed(t("The light did not switch.")));
  };
  const here = { x: position?.x, y: position?.y };
  const markCorner = () => {
    if (!corner) {
      setCorner(here);
      say("", t("First corner kept. Drive to the opposite corner of the area."));
      return;
    }
    const slot = slotAt(info.tray.slots, corner.x, corner.y);
    if (!slot) {
      setCorner(null);
      say("warn", t("The first corner is not on a slide. Start again."));
      return;
    }
    if (slotAt(info.tray.slots, here.x, here.y) !== slot) {
      say("warn", t("The opposite corner is not on the same slide. Drive into slot {n}.", { n: slot.slot }));
      return;
    }
    onAddArea(slot.slot, manualSection(found, slot.slot, corner, here));
    setCorner(null);
    say("", t("Area added to slot {n}. It is scanned with the sections of that slide.", { n: slot.slot }));
  };

  return (
    <Box sx={{ flex: 1, minHeight: 0, display: "grid", gridTemplateColumns: "1fr 340px" }}>
      <Box sx={{ minWidth: 0, minHeight: 0, position: "relative", background: "#000" }}>
        <LiveViewControlWrapper fill enableStageMovement={!running} />
      </Box>
      <Box sx={{ borderLeft: `1px solid ${C.line}`, background: C.surface, overflowY: "auto" }}>
        <Section title={t("Where")}>
          <Box sx={{ height: 220, mb: 1 }}>
            <TrayMap
              slots={info.tray.slots}
              slides={slides}
              found={found}
              overview={overview}
              position={position}
              fov={lens?.fov}
              target={corner}
              onGo={running ? undefined : go}
            />
          </Box>
          <Box sx={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", columnGap: 1 }}>
            {["X", "Y", "Z"].map((axis) => (
              <Box key={axis}>
                <Label>{axis}</Label>
                <Value sx={{ display: "block" }}>{fmt(position?.[axis.toLowerCase()])} µm</Value>
              </Box>
            ))}
          </Box>
          <Note sx={{ mt: 0.5 }}>{t("Double-click the tray to move there.")}</Note>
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
        <Section title={t("Light and focus")}>
          <Row label={t("Light")}>
            <Select
              value={light}
              onChange={setLight}
              options={info.lights.map((l) => ({ value: l.name, label: l.name }))}
              sx={{ flex: 1 }}
            />
            <Input
              type="number"
              value={intensity}
              onChange={(e) => setIntensity(Number(e.target.value) || 0)}
              sx={{ width: 76, flex: "0 0 76px" }}
            />
          </Row>
          <Box sx={{ display: "flex", gap: 1, mt: 1 }}>
            <Btn disabled={!light || running} onClick={() => switchLight(true)}>
              {t("On")}
            </Btn>
            <Btn disabled={!light || running} onClick={() => switchLight(false)}>
              {t("Off")}
            </Btn>
            <Btn disabled={running} onClick={autofocus} sx={{ ml: "auto" }}>
              {t("Autofocus")}
            </Btn>
          </Box>
        </Section>
        <Section title={t("Mark an area")}>
          <Note sx={{ mb: 1 }}>
            {t("Drive to one corner of the area, keep it, then to the opposite corner.")}
          </Note>
          <Box sx={{ display: "flex", gap: 1 }}>
            <Btn disabled={running || !Number.isFinite(here.x)} onClick={markCorner}>
              {corner ? t("Opposite corner here") : t("First corner here")}
            </Btn>
            {corner && <Btn onClick={() => setCorner(null)}>{t("Cancel")}</Btn>}
          </Box>
        </Section>
        {note && (
          <Section>
            <Note tone={note.tone}>{note.text}</Note>
          </Section>
        )}
      </Box>
    </Box>
  );
};

export default MicroscopeTab;
