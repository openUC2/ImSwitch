// src/components/objective/LensDrawing.jsx
// Side view of an objective under its sample, to scale: the working distance is the gap that
// is drawn. As that gap is often under a millimetre, `zone` adds an enlarged view of it: where
// the lens is in focus, how much closer it may go, and where it stands now.
import React, { useId } from "react";
import { useTheme } from "@mui/material/styles";
import { fmt } from "./objectiveSlots";
import { length, ringColor, usualWorkingDistance } from "./lensProtection";
import { useT } from "../../i18n";

const MM = 4.6; // px per mm of the lens view
const SAMPLE_Y = 20;
const LENS_X = 84;
const H = 222;
const BODY_R = 13; // mm
const GAUGE = { x: 212, top: SAMPLE_Y, bottom: 196, width: 16, range: 1.5 }; // range: × gap
const METAL = "#d9d6cf";
const INK = "#35383c";

/** Outline of the objective, mm, front at y = 0, growing downwards. */
const outline = (noseR, frontR, height) => {
  const bodyR = Math.max(BODY_R, noseR);
  const right = [
    [frontR, 0],
    [noseR, Math.min(1.6, (noseR - frontR) * 0.8)],
    [noseR, 4.5],
    [bodyR, 4.5 + (bodyR - noseR) * 1.1],
    [bodyR, height],
  ];
  const left = right.map(([x, y]) => [-x, y]).reverse();
  return `M${[...right, ...left].map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join("L")}Z`;
};

/** Push labels apart to at least `gap` px, keeping their order. */
const spread = (labels, gap) => {
  const sorted = [...labels].sort((a, b) => a.y - b.y);
  sorted.forEach((label, i) => {
    label.at = i ? Math.max(label.y, sorted[i - 1].at + gap) : label.y;
  });
  return sorted;
};

export default function LensDrawing({ lens, zone = null, dim = false, title, style }) {
  const t = useT();
  const theme = useTheme();
  const id = useId().replace(/:/g, "");
  const dark = theme.palette.mode === "dark";
  const line = theme.palette.text.secondary;
  const accent = theme.palette.primary.main;

  const na = Number(lens.NA) || 0;
  const known = Number(lens.workingDistance) > 0;
  const wd = known ? Number(lens.workingDistance) : usualWorkingDistance(na);
  const noseR = Math.max(3, (Number(lens.noseDiameter) || 22) / 2);
  const immersed = na > 1;
  const sine = Math.min(na / (immersed ? 1.515 : 1), 0.97);
  const coneR = Math.min(noseR * 0.62, Math.max(0.5, wd * Math.tan(Math.asin(sine))));
  const frontR = Math.min(noseR - 0.4, Math.max(noseR * 0.55, coneR + 1.2));
  const height = (H - SAMPLE_Y) / MM - wd + 4;
  const ringAt = 4.5 + (Math.max(BODY_R, noseR) - noseR) * 1.1 + 1.4;
  const bodyR = Math.max(BODY_R, noseR);
  const front = SAMPLE_Y + wd * MM;
  const glass = dark ? "#33434d" : "#d4e5ee";
  const glassEdge = dark ? "#62808f" : "#94b5c6";

  // --- the enlarged gap: y grows with the distance between lens and glass
  const zoom = zone && zone.gap > 0 ? zone : null;
  const span = zoom ? zoom.gap * GAUGE.range : 1;
  const at = (um) => GAUGE.top + ((GAUGE.bottom - GAUGE.top) * Math.max(0, Math.min(span, um))) / span;
  const nearest = zoom && zoom.allowed !== null ? Math.max(0, zoom.gap - zoom.allowed) : null;
  const labels = zoom
    ? spread(
        [
          { y: at(0) + 4, text: t("glass"), strong: false },
          ...(nearest !== null ? [{ y: at(nearest) + 4, text: t("stops here"), value: length(nearest), strong: true }] : []),
          { y: at(zoom.gap) + 4, text: t("in focus"), value: length(zoom.gap), strong: false },
        ],
        24,
      )
    : [];
  const live = zoom && Number.isFinite(zoom.distance) ? zoom.distance : null;
  const far = live !== null && live > span;

  const description =
    title ||
    t("{lens}, working distance {wd}", {
      lens: `${fmt(lens.magnification, 0)}×${na > 0 ? `/${fmt(na, 2)}` : ""}`,
      wd: known ? `${fmt(wd, 2)} mm` : t("not set"),
    });

  return (
    <svg
      viewBox={`0 0 ${zoom ? 330 : LENS_X * 2} ${H}`}
      role="img"
      aria-label={description}
      style={{ width: "100%", display: "block", opacity: dim ? 0.55 : 1, ...style }}
    >
      <defs>
        <linearGradient id={`${id}-shade`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#000" stopOpacity={0.2} />
          <stop offset="0.35" stopColor="#fff" stopOpacity={0.18} />
          <stop offset="0.7" stopColor="#000" stopOpacity={0} />
          <stop offset="1" stopColor="#000" stopOpacity={0.28} />
        </linearGradient>
        <linearGradient id={`${id}-fade`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0.86" stopColor="#fff" />
          <stop offset="1" stopColor="#fff" stopOpacity={0} />
        </linearGradient>
        <mask id={`${id}-mask`}>
          <rect x={0} y={0} width={LENS_X * 2} height={H} fill={`url(#${id}-fade)`} />
        </mask>
        <pattern id={`${id}-hatch`} width={6} height={6} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={6} height={6} fill={theme.palette.error.main} fillOpacity={0.12} />
          <line x1={0} y1={0} x2={0} y2={6} stroke={theme.palette.error.main} strokeWidth={2} strokeOpacity={0.7} />
        </pattern>
      </defs>

      {/* what is enlarged */}
      {zoom && (
        <path
          d={`M${LENS_X + 74} ${SAMPLE_Y}L${GAUGE.x} ${GAUGE.top}V${GAUGE.bottom}L${LENS_X + 74} ${Math.min(H - 20, SAMPLE_Y + wd * GAUGE.range * MM)}Z`}
          fill={line}
          fillOpacity={0.08}
        />
      )}

      {/* light cone, lens */}
      <path
        d={`M${LENS_X - coneR * MM} ${front}L${LENS_X} ${SAMPLE_Y}L${LENS_X + coneR * MM} ${front}Z`}
        fill={accent}
        fillOpacity={0.22}
        stroke={accent}
        strokeOpacity={0.6}
        strokeWidth={0.75}
      />
      <g mask={`url(#${id}-mask)`}>
        <g transform={`translate(${LENS_X} ${front}) scale(${MM})`}>
          <path
            d={outline(noseR, frontR, height)}
            fill={METAL}
            stroke={known ? "rgba(0,0,0,0.45)" : line}
            strokeDasharray={known ? undefined : "4 3"}
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
          />
          <rect x={-coneR} y={0} width={2 * coneR} height={0.5} fill={accent} fillOpacity={0.55} />
          <rect x={-bodyR} y={ringAt} width={2 * bodyR} height={1.7} fill={ringColor(lens.magnification)} />
          {immersed && <rect x={-bodyR} y={ringAt + 2.4} width={2 * bodyR} height={0.7} fill="#1c1c1c" />}
          <path d={outline(noseR, frontR, height)} fill={`url(#${id}-shade)`} />
        </g>
        <text
          x={LENS_X}
          y={front + (ringAt + (immersed ? 7.4 : 6.2)) * MM}
          textAnchor="middle"
          fontSize={14}
          fontWeight={700}
          fill={INK}
        >
          {Number(lens.magnification) > 0 ? `${fmt(lens.magnification, 0)}×` : "—"}
          {na > 0 ? ` / ${fmt(na, 2)}` : ""}
        </text>
        <text
          x={LENS_X}
          y={front + (ringAt + (immersed ? 10.6 : 9.4)) * MM}
          textAnchor="middle"
          fontSize={11}
          fill={INK}
        >
          {known ? `WD ${fmt(wd, 2)} mm` : "WD ?"}
        </text>
      </g>

      {/* slide, sample on its lower face */}
      <rect x={6} y={SAMPLE_Y - MM - 2} width={(LENS_X - 6) * 2} height={MM + 2} fill={glass} stroke={glassEdge} strokeWidth={0.75} />
      <line x1={LENS_X - 34} y1={SAMPLE_Y} x2={LENS_X + 34} y2={SAMPLE_Y} stroke={theme.palette.secondary.main} strokeWidth={2} />

      {zoom && (
        <g>
          <rect x={GAUGE.x - 10} y={GAUGE.top - 8} width={GAUGE.width + 20} height={8} fill={glass} stroke={glassEdge} strokeWidth={0.75} />
          {/* room below the focus, allowed past it, kept free */}
          <rect x={GAUGE.x} y={GAUGE.top} width={GAUGE.width} height={GAUGE.bottom - GAUGE.top} fill={accent} fillOpacity={0.16} />
          {nearest !== null && (
            <>
              <rect x={GAUGE.x} y={at(nearest)} width={GAUGE.width} height={at(zoom.gap) - at(nearest)} fill={accent} fillOpacity={0.42} />
              <rect x={GAUGE.x} y={at(0)} width={GAUGE.width} height={at(nearest) - at(0)} fill={`url(#${id}-hatch)`} />
              <line x1={GAUGE.x - 6} x2={GAUGE.x + GAUGE.width + 6} y1={at(nearest)} y2={at(nearest)} stroke={theme.palette.error.main} strokeWidth={2} />
            </>
          )}
          <line x1={GAUGE.x - 4} x2={GAUGE.x + GAUGE.width + 4} y1={at(zoom.gap)} y2={at(zoom.gap)} stroke={accent} strokeWidth={2} />
          {labels.map((label) => (
            <text key={label.text} x={GAUGE.x + GAUGE.width + 11} y={label.at} fontSize={11.5} fill={theme.palette.text.primary} fontWeight={label.strong ? 700 : 400}>
              {label.text}
              {label.value && (
                <tspan x={GAUGE.x + GAUGE.width + 11} dy={12} fontWeight={400} fill={line}>
                  {label.value}
                </tspan>
              )}
            </text>
          ))}
          {/* the lens now */}
          {live !== null && (
            <g>
              <path
                d={far
                  ? `M${GAUGE.x - 15} ${GAUGE.bottom - 9}h10l-5 8z`
                  : `M${GAUGE.x - 13} ${at(live) - 5}l10 5l-10 5z`}
                fill={theme.palette.text.primary}
              />
              <text x={GAUGE.x + GAUGE.width / 2} y={GAUGE.bottom + 18} textAnchor="middle" fontSize={11.5} fill={theme.palette.text.primary}>
                {live < 0 ? t("now: touching") : t("now {distance} away", { distance: length(live) })}
              </text>
            </g>
          )}
        </g>
      )}
    </svg>
  );
}
