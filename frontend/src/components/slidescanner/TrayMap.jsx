// The slide tray to scale, in stage µm: the four slot pockets, the overview
// picture (or the prescan strips while they arrive), the sections found, the
// fields already taken, where the objective is. Y runs down, as the overview.
// Turned round with the plate map (experiment.plateMapRotationDeg = 180): the
// whole drawing about the tray's centre, the labels kept upright, clicks turned back.
// ``view`` (a stage rectangle) shows a part of it, ``only`` fades all slides but this one;
// the wheel zooms and a drag moves on. With ``onDraw`` a drag marks an area instead.
import React, { useEffect, useMemo, useRef, useState } from "react";
import { useSelector } from "react-redux";
import { Box } from "@mui/material";
import { apiStageMapGetScanPicture } from "../../backendapi/apiStageMapController";
import { useT } from "../../i18n";
import { getPositionState } from "../../state/slices/PositionSlice";
import { getWellSelectorState } from "../../state/slices/WellSelectorSlice";
import { Btn, C, MONO } from "./bench";
import {
  inRoi,
  labelAt,
  panBox,
  sectionLetter,
  slotAt,
  slotRect,
  turnPoint,
  turnRect,
  unionRect,
  wholeSlide,
  zoomBox,
} from "./slideScanner";

const jpeg = (b64) => `data:image/jpeg;base64,${b64}`;
const hair = { vectorEffect: "non-scaling-stroke" };
const DRAG_PX = 4; // a shorter way is a click

const pathOf = (polygons) =>
  polygons
    .filter((p) => p.length > 2)
    .map((p) => `M${p.map(([x, y]) => `${x} ${y}`).join("L")}Z`)
    .join("");

const rectPath = (b) =>
  pathOf([[[b.minX, b.minY], [b.maxX, b.minY], [b.maxX, b.maxY], [b.minX, b.maxY]]]);

const sectionPath = (s) => {
  if (s.outlines?.length) return pathOf(s.outlines);
  return s.bounds ? rectPath(s.bounds) : "";
};

// What changes all the time while the stage moves or a scan runs reads the store by itself, so
// that the map with its pictures is not drawn again for it.

/** Where the objective is: its field and a cross. */
const Here = ({ fov, fs }) => {
  const { x, y } = useSelector(getPositionState) || {};
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return (
    <g pointerEvents="none" data-testid="objective">
      {fov && (
        <rect x={x - fov.x / 2} y={y - fov.y / 2} width={fov.x} height={fov.y} fill="none"
          stroke={C.error} strokeWidth={1.5} {...hair} />
      )}
      <line x1={x - fs * 1.2} y1={y} x2={x + fs * 1.2} y2={y} stroke={C.error} strokeWidth={1} {...hair} />
      <line x1={x} y1={y - fs * 1.2} x2={x} y2={y + fs * 1.2} stroke={C.error} strokeWidth={1} {...hair} />
    </g>
  );
};

/** The fields taken so far, as one shape: a scan has thousands. */
const ScannedFields = () => {
  const tiles = useSelector((state) => state.experimentWorkflowState?.scannedTiles);
  const d = useMemo(
    () =>
      (tiles || [])
        .map((t) => `M${t.x - t.w / 2} ${t.y - t.h / 2}h${t.w}v${t.h}h${-t.w}Z`)
        .join(""),
    [tiles],
  );
  return d ? <path d={d} fill={C.green} fillOpacity={0.35} pointerEvents="none" data-testid="scanned" /> : null;
};

/** The scan's stitched picture, at most every 3 s while it grows. */
const ScanPicture = () => {
  const rev = useSelector(({ experimentWorkflowState: s }) =>
    s?.scanPicture?.bbox ? s.scanPicture.rev : 0); // a reset has no bbox
  const [picture, setPicture] = useState(null);
  const last = useRef(0);
  const url = useRef(null);
  const run = useRef(0); // counts the resets: a picture asked for before one is not shown after it
  const show = (next) => {
    if (url.current) URL.revokeObjectURL(url.current);
    url.current = next?.url || null;
    setPicture(next);
  };
  useEffect(() => {
    if (!rev) {
      run.current += 1;
      show(null);
      return undefined;
    }
    const id = setTimeout(() => {
      const asked = run.current;
      last.current = Date.now();
      apiStageMapGetScanPicture(1600)
        .then(({ blob, bbox }) => {
          if (bbox && asked === run.current) show({ url: URL.createObjectURL(blob), bbox });
        })
        .catch(() => {});
    }, Math.max(0, last.current + 3000 - Date.now()));
    return () => clearTimeout(id);
  }, [rev]);
  useEffect(
    () => () => {
      run.current += 1;
      if (url.current) URL.revokeObjectURL(url.current);
    },
    [],
  );
  if (!picture) return null;
  const [x0, y0, x1, y1] = picture.bbox;
  return (
    <image href={picture.url} x={x0} y={y0} width={x1 - x0} height={y1 - y0}
      preserveAspectRatio="none" pointerEvents="none" />
  );
};

const TrayMap = ({
  slots,
  slides = [],
  found = {},
  overview,
  strips = [],
  progress = false,
  fov,
  target,
  view,
  only,
  selectedSlot,
  onSelectSlot,
  onToggleSection,
  onRemoveSection,
  onDraw,
  onGo,
  labels = true,
}) => {
  const t = useT();
  const svgRef = useRef(null);
  const [size, setSize] = useState(null); // rendered px, for labels of a fixed size
  const [zoom, setZoom] = useState(null); // {x, y, w, h} of the drawing; null: all of the view
  const [drawn, setDrawn] = useState(null); // {a, b}: the area being drawn, stage µm
  const drag = useRef(null);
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
  const viewKey = view ? [view.minX, view.maxX, view.minY, view.maxY].map(Math.round).join() : "";
  useEffect(() => setZoom(null), [viewKey, turn]);

  const box = count ? unionRect(slots, 2000) : null;
  const shown = box && (view ? turnRect(view, box, turn) : box);
  const w = shown ? shown.maxX - shown.minX : 1;
  const h = shown ? shown.maxY - shown.minY : 1;
  // 11 px labels: µm per screen pixel of the fitted drawing; the labels take 37 px on top
  const labelPx = labels && !view ? 11 * 3.4 : 0;
  const fitted =
    size?.w > 0 && size?.h > labelPx ? Math.max(w / size.w, h / (size.h - labelPx)) : w / 700;
  const top = 11 * fitted * (labelPx / 11);
  const fit = shown && { x: shown.minX, y: shown.minY - top, w, h: h + top };
  const seen = zoom || fit;
  const umPerPx = zoom ? (fitted * zoom.w) / fit.w : fitted;
  const fs = 11 * umPerPx;

  // The wheel zooms at the pointer. React listens to it passively: the page would scroll along.
  const zoomRef = useRef(null);
  zoomRef.current = (factor, at) => {
    const centre = { x: seen.x + seen.w / 2, y: seen.y + seen.h / 2 };
    setZoom(zoomBox(seen, fit, factor, at || centre));
  };
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return undefined;
    const onWheel = (e) => {
      const at = svgPoint(svg, e);
      if (!at) return;
      e.preventDefault();
      zoomRef.current(Math.exp(-e.deltaY * 0.0015), at);
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, [count]);
  if (!count) return null;

  // labels stay readable over a picture: a halo in the page colour
  const halo = { stroke: C.page, strokeWidth: fs * 0.3, paintOrder: "stroke", strokeLinejoin: "round" };
  const bySlot = Object.fromEntries(slides.map((s) => [s.slot, s]));
  const stagePoint = (e) => {
    const q = svgPoint(svgRef.current, e);
    return q && turnPoint(q, box, turn);
  };

  const onPointerDown = (e) => {
    if (e.button) return;
    const from = stagePoint(e);
    drag.current = { x: e.clientX, y: e.clientY, from, seen, moved: false };
  };
  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d) return;
    if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) < DRAG_PX) return;
    if (!d.moved) e.currentTarget.setPointerCapture?.(e.pointerId);
    d.moved = true;
    if (onDraw) {
      d.to = stagePoint(e);
      if (d.from && d.to) setDrawn({ a: d.from, b: d.to });
    } else if (zoom) {
      setZoom(panBox(d.seen, fit, (d.x - e.clientX) * umPerPx, (d.y - e.clientY) * umPerPx));
    }
  };
  const onPointerUp = () => {
    const d = drag.current;
    drag.current = null;
    setDrawn(null);
    if (!d?.moved) return;
    if (onDraw && d.from && d.to) onDraw(d.from, d.to);
    // the click that follows a drag chooses nothing
    svgRef.current.addEventListener("click", stop, { capture: true, once: true });
    setTimeout(() => svgRef.current?.removeEventListener("click", stop, { capture: true }), 0);
  };

  const turned = turn === 180
    ? `rotate(180 ${(box.minX + box.maxX) / 2} ${(box.minY + box.maxY) / 2})`
    : undefined;
  let cursor = "default";
  if (onDraw) cursor = "crosshair";
  else if (zoom) cursor = "grab";
  const marked = drawn && slotAt(slots, drawn.a.x, drawn.a.y) ? drawn : null;

  return (
    <Box sx={{ position: "relative", width: "100%", height: "100%", overflow: "hidden" }}>
      <Box
        component="svg"
        ref={svgRef}
        viewBox={`${seen.x} ${seen.y} ${seen.w} ${seen.h}`}
        preserveAspectRatio="xMidYMid meet"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => {
          drag.current = null;
          setDrawn(null);
        }}
        onDoubleClick={(e) => {
          const p = onGo && stagePoint(e);
          if (p) onGo(p.x, p.y);
        }}
        sx={{
          width: "100%",
          height: "100%",
          display: "block",
          userSelect: "none",
          touchAction: onDraw || zoom ? "none" : "auto",
          cursor,
        }}
      >
        <defs>
          <pattern id="ss-ink" width={fs / 2} height={fs / 2} patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2={fs / 2} stroke={C.ink2} strokeWidth={fs / 10} />
          </pattern>
        </defs>
        <g data-testid="tray-drawing" transform={turned}>
          <rect x={box.minX} y={box.minY} width={box.maxX - box.minX} height={box.maxY - box.minY}
            fill={C.sunken} stroke={C.line} {...hair} />

          {slots.map((s) => {
            const r = slotRect(s);
            return (
              <rect key={`pocket${s.slot}`} x={r.minX} y={r.minY} width={s.width} height={s.height}
                fill={C.surface} stroke={C.line} {...hair}
                style={{ cursor: onSelectSlot && !onDraw ? "pointer" : cursor }}
                onClick={() => onSelectSlot?.(s.slot)} />
            );
          })}

          {overview?.image && overview.bounds ? (
            <image href={jpeg(overview.image)} x={overview.bounds.minX} y={overview.bounds.minY}
              width={overview.bounds.maxX - overview.bounds.minX}
              height={overview.bounds.maxY - overview.bounds.minY} preserveAspectRatio="none"
              pointerEvents="none" />
          ) : (
            strips.map((s) => (
              <image key={`strip${s.id}`} href={jpeg(s.image)} x={s.x - s.widthUm / 2}
                y={s.y - s.heightUm / 2} width={s.widthUm} height={s.heightUm}
                preserveAspectRatio="none" pointerEvents="none" />
            ))
          )}
          {progress && <ScanPicture />}

          {slots.map((s) => {
            const slide = bySlot[s.slot];
            if (slide?.roi !== "whole" || !slide.scan) return null;
            return (
              <path key={`whole${s.slot}`} data-testid={`whole-${s.slot}`} pointerEvents="none"
                d={rectPath(wholeSlide(s).bounds)} fill={C.accent} fillOpacity={0.08}
                stroke={C.accent} strokeWidth={1.5} {...hair} />
            );
          })}
          {Object.entries(found).map(([slot, f]) => {
            const roi = bySlot[slot]?.roi;
            return (
              <g key={`found${slot}`}>
                {(f.ink || []).map((ink, i) => (
                  <path key={`ink${i}`} d={pathOf([ink.polygon || []])} fill="url(#ss-ink)"
                    stroke={C.ink2} strokeWidth={1} {...hair} pointerEvents="none" />
                ))}
                {(f.sections || []).map((s, i) => {
                  const on = inRoi(roi, s);
                  // "Whole slide" and "Own areas only" leave the others alone: no click
                  const click = onToggleSection && !onDraw && inRoi(roi, { ...s, enabled: true });
                  return (
                    <g key={s.id} data-testid={`section-${slot}-${s.id}`} data-on={on}
                      style={{ cursor: click ? "pointer" : cursor }}
                      onClick={click ? () => onToggleSection(Number(slot), s.id) : undefined}>
                      <path d={sectionPath(s)} fill={on ? C.accent : "transparent"}
                        fillOpacity={0.12} stroke={on ? C.accent : C.ink2}
                        strokeWidth={on ? 1.5 : 1} strokeDasharray={on ? "" : "4 3"}
                        {...hair} />
                      {s.bounds && labels && (
                        <text {...labelAt(s.bounds, fs * 0.35, turn)} fontFamily={MONO} fontSize={fs}
                          fill={on ? C.accent : C.ink2} {...halo}>
                          {sectionLetter(i)}
                        </text>
                      )}
                      {s.manual && s.bounds && onRemoveSection && (
                        <RemoveMark bounds={s.bounds} fs={fs} turn={turn}
                          title={t("Delete area {name}", { name: sectionLetter(i) })}
                          onClick={() => onRemoveSection(Number(slot), s.id)} />
                      )}
                    </g>
                  );
                })}
                {f.blank && (
                  <circle cx={f.blank.x} cy={f.blank.y} r={fs * 0.4} fill="none" stroke={C.teal}
                    strokeWidth={1.5} {...hair} pointerEvents="none">
                    <title>{t("Clear glass, to even out the brightness")}</title>
                  </circle>
                )}
              </g>
            );
          })}

          {progress && <ScannedFields />}
          {marked && (
            <path data-testid="drawn" pointerEvents="none" fill={C.accent} fillOpacity={0.15}
              stroke={C.accent} strokeWidth={1.5} {...hair}
              d={rectPath({
                minX: Math.min(marked.a.x, marked.b.x),
                maxX: Math.max(marked.a.x, marked.b.x),
                minY: Math.min(marked.a.y, marked.b.y),
                maxY: Math.max(marked.a.y, marked.b.y),
              })} />
          )}

          {labels &&
            slots.map((s) => {
              const r = slotRect(s);
              const slide = bySlot[s.slot];
              const chosen = selectedSlot === s.slot;
              return (
                <g key={`label${s.slot}`} pointerEvents="none">
                  <text {...labelAt(r, fs * 1.9, turn)} fontFamily={MONO} fontSize={fs * 0.8}
                    fill={C.ink2} letterSpacing={fs * 0.08} {...halo}>
                    {t("SLOT {n}", { n: s.slot })}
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

          {slots.filter((s) => s.slot === only).map((s) => (
            <path key="others" pointerEvents="none" fill={C.page} fillOpacity={0.75} fillRule="evenodd"
              d={rectPath(box) + rectPath(slotRect(s))} />
          ))}
          <Here fov={fov} fs={fs} />
          {target && (
            <circle cx={target.x} cy={target.y} r={fs * 0.7} fill={C.error} fillOpacity={0.25}
              stroke={C.error} strokeWidth={2} {...hair} pointerEvents="none" />
          )}
        </g>
      </Box>
      <Box sx={{ position: "absolute", right: 6, bottom: 6, display: "flex", gap: 0.5 }}>
        {zoom && (
          <Btn small onClick={() => setZoom(null)}>
            {t("Fit")}
          </Btn>
        )}
        <Btn small aria-label={t("Zoom out")} disabled={!zoom} onClick={() => zoomRef.current(1 / 1.6)}>
          −
        </Btn>
        <Btn small aria-label={t("Zoom in")} onClick={() => zoomRef.current(1.6)}>
          +
        </Btn>
      </Box>
    </Box>
  );
};

/** A pointer event in the coordinates of the drawing (before it is turned), or null. */
function svgPoint(svg, e) {
  const m = svg?.getScreenCTM?.();
  if (!m) return null;
  const p = svg.createSVGPoint();
  p.x = e.clientX;
  p.y = e.clientY;
  const { x, y } = p.matrixTransform(m.inverse());
  return { x, y };
}

const stop = (e) => {
  e.stopPropagation();
  e.preventDefault();
};

/** The × that deletes a drawn area, at its top right corner as seen. */
const RemoveMark = ({ bounds, fs, turn, title, onClick }) => {
  const x = turn === 180 ? bounds.minX : bounds.maxX;
  const y = turn === 180 ? bounds.maxY : bounds.minY;
  const r = fs * 0.62;
  const arm = r * 0.45;
  return (
    <g role="button" aria-label={title} style={{ cursor: "pointer" }}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}>
      <title>{title}</title>
      <circle cx={x} cy={y} r={r} fill={C.surface} stroke={C.accent} strokeWidth={1.5} {...hair} />
      <path d={`M${x - arm} ${y - arm}L${x + arm} ${y + arm}M${x - arm} ${y + arm}L${x + arm} ${y - arm}`}
        stroke={C.accent} strokeWidth={1.5} {...hair} />
    </g>
  );
};

export default TrayMap;
