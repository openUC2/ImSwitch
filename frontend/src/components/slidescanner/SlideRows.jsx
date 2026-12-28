// One row per slide of the tray: scan it or not, its name, what of it is scanned (the ROI),
// a look at it with the microscope, and its own autofocus.
import React from "react";
import { Box } from "@mui/material";

import { useT } from "../../i18n";
import { Btn, C, Input, Label, Note, Select, TextBtn } from "./bench";
import { ROIS, formatSeconds, formatUm, sectionsToScan } from "./slideScanner";

/** What is known about a slide, in a few words. */
const summary = (t, slide, found, planned) => {
  if (!slide.scan) return t("left out");
  // a narrow row breaks before the time, not between its number and its unit
  const time = planned?.seconds ? `~${formatSeconds(planned.seconds)}`.replace(/ /g, "\u00a0") : "";
  if (slide.roi === "whole") return time;
  if (slide.roi === "own" && !found?.sections?.some((s) => s.manual)) return t("no area drawn yet");
  if (!found) return t("take an overview");
  const on = sectionsToScan(slide, found).length;
  if (!on) return t("no tissue found");
  const count = on === 1 ? t("1 section") : t("{n} sections", { n: on });
  return time ? `${count} · ${time}` : count;
};

/** The focus kept for a slide, or why there is none. */
export const FocusLine = ({ focus, focusing, reason, onForget }) => {
  const t = useT();
  if (focusing) return <Note>{t("Focusing on this slide…")}</Note>;
  if (reason) return <Note tone="warn">{reason}</Note>;
  if (!focus) return null;
  return (
    <Note>
      {t("In focus at Z {z} µm: the scan starts focusing there.", { z: formatUm(focus.z) })}{" "}
      <TextBtn onClick={onForget}>{t("Forget")}</TextBtn>
    </Note>
  );
};

const SlideRows = ({
  slides,
  found,
  plan,
  focus,
  focusing,
  reasons,
  running,
  busy,
  selectedSlot,
  onSelect,
  onChange,
  onLive,
  onFocus,
  onStopFocus,
  onForgetFocus,
}) => {
  const t = useT();
  return slides.map((s) => {
    const { slot } = s;
    const planned = plan?.slides?.find((p) => p.slot === slot);
    const stopRow = (e) => e.stopPropagation(); // a control in the row does not choose the row
    return (
      <Box
        key={slot}
        data-testid={`slide-${slot}`}
        onClick={() => onSelect(slot)}
        sx={{
          display: "grid",
          gridTemplateColumns: "20px max-content 1fr",
          alignItems: "center",
          columnGap: 1,
          rowGap: 0.5,
          py: 0.75,
          pl: 0.75,
          ml: -1,
          cursor: "pointer",
          borderLeft: `2px solid ${selectedSlot === slot ? C.accent : "transparent"}`,
          background: selectedSlot === slot ? C.page : "transparent",
        }}
      >
        <input
          type="checkbox"
          aria-label={t("Scan slot {n}", { n: slot })}
          checked={!!s.scan}
          disabled={running}
          onClick={stopRow}
          onChange={(e) => onChange(slot, { scan: e.target.checked })}
        />
        <Label sx={{ color: s.scan ? C.ink : C.ink2, whiteSpace: "nowrap" }}>{t("Slot {n}", { n: slot })}</Label>
        <Box sx={{ display: "flex", gap: 0.5, minWidth: 0 }}>
          <Input
            value={s.name}
            placeholder={t("Slide name")}
            disabled={running}
            onChange={(e) => onChange(slot, { name: e.target.value })}
            sx={{ height: 26, flex: 1 }}
          />
          <Btn
            small
            disabled={running || busy}
            title={t("Drive to this slide and show it live, with the light and exposure of the scan")}
            onClick={(e) => {
              stopRow(e);
              onLive(slot);
            }}
          >
            {t("Live")}
          </Btn>
          {focusing === slot ? (
            <Btn small danger onClick={(e) => { stopRow(e); onStopFocus(); }}>
              {t("Stop")}
            </Btn>
          ) : (
            <Btn
              small
              disabled={running || busy}
              title={t("Autofocus on this slide; the scan starts focusing at the Z it finds")}
              onClick={(e) => {
                stopRow(e);
                onFocus(slot);
              }}
            >
              {t("Focus")}
            </Btn>
          )}
        </Box>

        <Box sx={{ gridColumn: 3, display: "flex", alignItems: "center", gap: 1, minWidth: 0 }}>
          {s.scan && (
            <Select
              aria-label={t("What of slot {n} is scanned", { n: slot })}
              value={s.roi || "tissue"}
              disabled={running}
              onClick={stopRow}
              onChange={(roi) => onChange(slot, { roi })}
              options={ROIS.map((o) => ({ value: o.value, label: t(o.label) }))}
              sx={{ height: 24, fontSize: 12, flex: "0 0 auto" }}
            />
          )}
          <Note sx={{ fontSize: 11 }}>{summary(t, s, found[slot], planned)}</Note>
        </Box>
        {(focusing === slot || reasons[slot] || focus[slot]) && (
          <Box sx={{ gridColumn: 3 }}>
            <FocusLine
              focus={focus[slot]}
              focusing={focusing === slot}
              reason={reasons[slot]}
              onForget={() => onForgetFocus(slot)}
            />
          </Box>
        )}
      </Box>
    );
  });
};

export default SlideRows;
