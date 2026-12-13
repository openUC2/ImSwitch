// The slide tray to scale, in stage µm: the four slot pockets, the overview
// picture (or the prescan strips while they arrive), the sections found, the
// fields already taken, where the objective is. Y runs down, as the overview.
// Turned round with the plate map (experiment.plateMapRotationDeg = 180): the
// whole drawing about the tray's centre, the labels kept upright, clicks turned back.
import React, { useEffect, useRef, useState } from "react";
import { useSelector } from "react-redux";
import { Box } from "@mui/material";
import { getWellSelectorState } from "../../state/slices/WellSelectorSlice";
import { C, MONO } from "./bench";
import { labelAt, sectionLetter, slotRect, turnPoint, unionRect } from "./slideScanner";

const jpeg = (b64) => `data:image/jpeg;base64,${b64}`;
const hair = { vectorEffect: "non-scaling-stroke" };

const pathOf = (polygons) =>
  polygons
    .filter((p) => p.length > 2)
    .map((p) => `M${p.map(([x, y]) => `${x} ${y}`).join("L")}Z`)
    .join("");

const sectionPath = (s) => {
  if (s.outlines?.length) return pathOf(s.outlines);
  const b = s.bounds;
  return b ? pathOf([[[b.minX, b.minY], [b.maxX, b.minY], [b.maxX, b.maxY], [b.minX, b.maxY]]]) : "";
};

const TrayMap = ({
  slots,
  slides = [],
  found = {},
  overview,
  strips = [],
  scanned = [],
  scanPicture,
  position,
  fov,
  target,
  selectedSlot,
  onSelectSlot,
  onToggleSection,
  onGo,
  labels = true,
}) => {
  const svgRef = useRef(null);
  const [size, setSize] = useState(null); // rendered px, for labels of a fixed size
  const turn = useSelector(getWellSelectorState)?.mapRotationDeg === 180 ? 180 : 0;
  const count = slots?.length || 0;
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(() =>
      setSize({ w: svg.clientWidth, h: svg.clientHeight }),
    );
    observer.observe(svg);
    return () => observer.disconnect();
  }, [count]);
  if (!count) return null;
  const box = unionRect(slots, 2000);
  const w = box.maxX - box.minX;
  const h = box.maxY - box.minY;
  // 11 px labels: µm per screen pixel of the fitted drawing; the labels take 37 px on top
  const labelPx = labels ? 11 * 3.4 : 0;
  const umPerPx =
    size?.w > 0 && size?.h > labelPx ? Math.max(w / size.w, h / (size.h - labelPx)) : w / 700;
  const fs = 11 * umPerPx;
  const top = labels ? fs * 3.4 : 0;
  // labels stay readable over a picture: a halo in the page colour
  const halo = { stroke: C.page, strokeWidth: fs * 0.3, paintOrder: "stroke", strokeLinejoin: "round" };
  const viewBox = `${box.minX} ${box.minY - top} ${w} ${box.maxY - box.minY + top}`;
  const names = Object.fromEntries(slides.map((s) => [s.slot, s]));

  const stagePoint = (e) => {
    const svg = svgRef.current;
    const m = svg?.getScreenCTM?.();
    if (!m) return null;
    const p = svg.createSVGPoint();
    p.x = e.clientX;
    p.y = e.clientY;
    const q = p.matrixTransform(m.inverse());
    return turnPoint({ x: q.x, y: q.y }, box, turn);
  };
  const turned = turn === 180
    ? `rotate(180 ${(box.minX + box.maxX) / 2} ${(box.minY + box.maxY) / 2})`
    : undefined;

  return (
    <Box
      component="svg"
      ref={svgRef}
      viewBox={viewBox}
      preserveAspectRatio="xMidYMid meet"
      onDoubleClick={(e) => {
        const p = onGo && stagePoint(e);
        if (p) onGo(p.x, p.y);
      }}
      sx={{ width: "100%", height: "100%", display: "block", userSelect: "none" }}
    >
      <defs>
        <pattern id="ss-ink" width={fs / 2} height={fs / 2} patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2={fs / 2} stroke={C.ink2} strokeWidth={fs / 10} />
        </pattern>
      </defs>
      <g data-testid="tray-drawing" transform={turned}>
        <rect x={box.minX} y={box.minY} width={w} height={box.maxY - box.minY} fill={C.sunken}
          stroke={C.line} {...hair} />

        {slots.map((s) => {
          const r = slotRect(s);
          return (
            <rect key={`pocket${s.slot}`} x={r.minX} y={r.minY} width={s.width} height={s.height}
              fill={C.surface} stroke={C.line} {...hair}
              style={{ cursor: onSelectSlot ? "pointer" : "default" }}
              onClick={() => onSelectSlot?.(s.slot)} />
          );
        })}

        {overview?.image && overview.bounds ? (
          <image href={jpeg(overview.image)} x={overview.bounds.minX} y={overview.bounds.minY}
            width={overview.bounds.maxX - overview.bounds.minX}
            height={overview.bounds.maxY - overview.bounds.minY} preserveAspectRatio="none"
            pointerEvents="none" />
        ) : (
          strips.map((t) => (
            <image key={`strip${t.id}`} href={jpeg(t.image)} x={t.x - t.widthUm / 2}
              y={t.y - t.heightUm / 2} width={t.widthUm} height={t.heightUm}
              preserveAspectRatio="none" pointerEvents="none" />
          ))
        )}
        {scanPicture?.url && scanPicture.bbox && (
          <image href={scanPicture.url} x={scanPicture.bbox[0]} y={scanPicture.bbox[1]}
            width={scanPicture.bbox[2] - scanPicture.bbox[0]}
            height={scanPicture.bbox[3] - scanPicture.bbox[1]} preserveAspectRatio="none"
            pointerEvents="none" />
        )}

        {Object.entries(found).map(([slot, f]) => (
          <g key={`found${slot}`}>
            {(f.ink || []).map((ink, i) => (
              <path key={`ink${i}`} d={pathOf([ink.polygon || []])} fill="url(#ss-ink)"
                stroke={C.ink2} strokeWidth={1} {...hair} pointerEvents="none" />
            ))}
            {(f.sections || []).map((s, i) => {
              const b = s.bounds;
              return (
                <g key={s.id} style={{ cursor: onToggleSection ? "pointer" : "default" }}
                  onClick={() => onToggleSection?.(Number(slot), s.id)}>
                  <path d={sectionPath(s)} fill={s.enabled ? C.accent : "transparent"}
                    fillOpacity={0.12} stroke={s.enabled ? C.accent : C.ink2}
                    strokeWidth={s.enabled ? 1.5 : 1} strokeDasharray={s.enabled ? "" : "4 3"}
                    {...hair} />
                  {b && labels && (
                    <text {...labelAt(b, fs * 0.35, turn)} fontFamily={MONO} fontSize={fs}
                      fill={s.enabled ? C.accent : C.ink2} {...halo}>
                      {sectionLetter(i)}
                    </text>
                  )}
                </g>
              );
            })}
            {f.blank && (
              <circle cx={f.blank.x} cy={f.blank.y} r={fs * 0.4} fill="none" stroke={C.teal}
                strokeWidth={1.5} {...hair} pointerEvents="none">
                <title>Clear glass: shading reference</title>
              </circle>
            )}
          </g>
        ))}

        {scanned.map((t, i) => (
          <rect key={`tile${i}`} x={t.x - t.w / 2} y={t.y - t.h / 2} width={t.w} height={t.h}
            fill={C.green} fillOpacity={0.35} pointerEvents="none" />
        ))}

        {labels &&
          slots.map((s) => {
            const r = slotRect(s);
            const slide = names[s.slot];
            const chosen = selectedSlot === s.slot;
            return (
              <g key={`label${s.slot}`} pointerEvents="none">
                <text {...labelAt(r, fs * 1.9, turn)} fontFamily={MONO} fontSize={fs * 0.8}
                  fill={C.ink2} letterSpacing={fs * 0.08} {...halo}>
                  {`SLOT ${s.slot}`}
                </text>
                <text {...labelAt(r, fs * 0.6, turn)} fontFamily={MONO} fontSize={fs}
                  fill={slide?.scan ? C.ink : C.ink2} {...halo}>
                  {slide?.name || "—"}
                </text>
                {chosen && (
                  <rect x={r.minX} y={r.minY} width={s.width} height={s.height} fill="none"
                    stroke={C.accent} strokeWidth={2} {...hair} />
                )}
              </g>
            );
          })}

        {position && Number.isFinite(position.x) && Number.isFinite(position.y) && (
          <g pointerEvents="none">
            {fov && (
              <rect x={position.x - fov.x / 2} y={position.y - fov.y / 2} width={fov.x}
                height={fov.y} fill="none" stroke={C.error} strokeWidth={1.5} {...hair} />
            )}
            <line x1={position.x - fs * 1.2} y1={position.y} x2={position.x + fs * 1.2}
              y2={position.y} stroke={C.error} strokeWidth={1} {...hair} />
            <line x1={position.x} y1={position.y - fs * 1.2} x2={position.x}
              y2={position.y + fs * 1.2} stroke={C.error} strokeWidth={1} {...hair} />
          </g>
        )}
        {target && (
          <circle cx={target.x} cy={target.y} r={fs * 0.7} fill={C.error} fillOpacity={0.25}
            stroke={C.error} strokeWidth={2} {...hair} pointerEvents="none" />
        )}
      </g>
    </Box>
  );
};

export default TrayMap;
