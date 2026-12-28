// src/components/objective/HolderPanel.jsx
// The sample holder from above: the window the lens may work in, and how high it may go at
// every place. The window is taught by driving the light spot to its edges; a 3D model can
// replace it.
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Checkbox,
  FormControlLabel,
  Switch,
  Typography,
} from "@mui/material";
import { useTheme } from "@mui/material/styles";
import UploadFileRoundedIcon from "@mui/icons-material/UploadFileRounded";
import NumberSetting from "./NumberSetting.jsx";
import { fmt } from "./objectiveSlots";
import { towards } from "./lensProtection";
import { apiGetObjectiveGuardMap } from "../../backendapi/apiObjectiveGuard.js";
import { useT } from "../../i18n";

const W = 360;
const PAD = 8;

/** The cells of the height map; blue = the lens may go that high, pale = it stops earlier. */
const Cells = React.memo(function Cells({ map, px, py, sign, color, onHover }) {
  const flat = map.z.flat().filter((v) => v !== null).map((v) => sign * v);
  const low = Math.min(...flat);
  const high = Math.max(...flat);
  const dx = Math.abs(px(map.x[1]) - px(map.x[0]));
  const dy = Math.abs(py(map.y[1]) - py(map.y[0]));
  return map.z.map((row, iy) =>
    row.map((z, ix) => (
      <rect
        key={`${ix}/${iy}`}
        x={px(map.x[ix]) - dx / 2}
        y={py(map.y[iy]) - dy / 2}
        width={dx + 0.4}
        height={dy + 0.4}
        fill={color}
        fillOpacity={z === null ? 0 : 0.1 + 0.7 * (high > low ? (sign * z - low) / (high - low) : 1)}
        onPointerEnter={() => onHover({ x: map.x[ix], y: map.y[iy], z })}
      />
    )),
  );
});

export default function HolderPanel({ guard, position, busy, onSettings, onTeach, onModel, onClearModel }) {
  const t = useT();
  const { palette } = useTheme();
  const { holder } = guard;
  const [map, setMap] = useState(null);
  const [hover, setHover] = useState(null);
  const [model, setModel] = useState({ mirrorX: false, mirrorY: false, flipZ: false });
  const file = useRef(null);

  // everything the map depends on, except where the stage is
  const basis = JSON.stringify([holder, guard.surface.points, guard.lenses.map((l) => [l.limit === null, l.focus, l.workingDistance, l.noseDiameter, l.mode, l.margin]), guard.slot, guard.parkedLens]);
  useEffect(() => {
    let gone = false;
    apiGetObjectiveGuardMap({ nx: 60, ny: 40 })
      .then((m) => !gone && setMap(m?.x?.length ? m : null))
      .catch(() => !gone && setMap(null));
    return () => {
      gone = true;
    };
  }, [basis]);

  const window0 = holder.openings[0] || null;
  const area = useMemo(() => {
    if (map) return [map.x[0], map.y[0], map.x[map.x.length - 1], map.y[map.y.length - 1]];
    if (guard.travel) return guard.travel;
    const [x0, y0, x1, y1] = window0 || [position.x - 60000, position.y - 40000, position.x + 60000, position.y + 40000];
    return [x0 - 15000, y0 - 15000, x1 + 15000, y1 + 15000];
  }, [map, guard.travel, window0, position.x, position.y]);
  const width = Math.max(1, area[2] - area[0]);
  const depth = Math.max(1, area[3] - area[1]);
  const scale = (W - 2 * PAD) / width;
  const H = Math.max(80, Math.min(360, depth * scale + 2 * PAD));
  const px = useMemo(() => (x) => PAD + (x - area[0]) * scale, [area, scale]);
  const py = useMemo(() => (y) => PAD + ((y - area[1]) / depth) * (H - 2 * PAD), [area, depth, H]);

  const edges = [
    { edge: "yMin", label: t("Y start"), value: window0?.[1], distance: window0 && Math.abs(position.y - window0[1]) },
    { edge: "xMin", label: t("X start"), value: window0?.[0], distance: window0 && Math.abs(position.x - window0[0]) },
    { edge: "xMax", label: t("X end"), value: window0?.[2], distance: window0 && Math.abs(position.x - window0[2]) },
    { edge: "yMax", label: t("Y end"), value: window0?.[3], distance: window0 && Math.abs(position.y - window0[3]) },
  ];
  // the edge the light spot is at: the one that is most likely meant
  const nearest = window0 ? edges.reduce((a, b) => (b.distance < a.distance ? b : a)).edge : null;
  const teach = ({ edge, label, value }) => (
    <Button
      key={edge}
      size="small"
      variant={edge === nearest ? "contained" : "outlined"}
      disabled={busy || holder.hasModel}
      onClick={() => onTeach(edge)}
      sx={{ minHeight: 40, flexDirection: "column", lineHeight: 1.25, textTransform: "none" }}
    >
      {label}
      <Typography component="span" variant="caption" sx={{ color: "inherit", opacity: 0.8 }}>
        {value === undefined ? "—" : `${fmt(value / 1000, 1)} mm`}
      </Typography>
    </Button>
  );

  const readModel = (e) => {
    const chosen = e.target.files?.[0];
    e.target.value = "";
    if (!chosen) return;
    const reader = new FileReader();
    reader.onload = () => onModel({ stlBase64: String(reader.result).split(",").pop(), rimDepthUm: holder.rimDepthUm, ...model });
    reader.readAsDataURL(chosen);
  };

  return (
    <Box>
      <FormControlLabel
        control={<Switch checked={Boolean(holder.enabled)} disabled={busy} onChange={(e) => onSettings({ holder: { enabled: e.target.checked } })} />}
        label={t("Keep clear of the holder")}
      />
      <Typography variant="body2" sx={{ color: "text.secondary", mb: 1.5 }}>
        {t("The holder usually hangs lower than the sample. Outside its window the lens then stays below the rim, and moves from one side to the other are refused while the lens is up.")}
      </Typography>

      <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap", opacity: holder.enabled ? 1 : 0.6 }}>
        <Box sx={{ flex: "1 1 320px", maxWidth: 460, minWidth: 0 }}>
          <Box
            component="svg"
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label={t("Sample holder from above")}
            onPointerLeave={() => setHover(null)}
            sx={{ width: "100%", display: "block", touchAction: "manipulation" }}
          >
            <rect x={PAD} y={PAD} width={W - 2 * PAD} height={H - 2 * PAD} fill="none" stroke={palette.divider} />
            {map && <Cells map={map} px={px} py={py} sign={towards(guard)} color={palette.primary.main} onHover={setHover} />}
            {window0 && !holder.hasModel && (
              <rect
                x={px(window0[0])}
                y={py(window0[1])}
                width={Math.max(0, px(window0[2]) - px(window0[0]))}
                height={Math.max(0, py(window0[3]) - py(window0[1]))}
                rx={3}
                fill="none"
                stroke={palette.text.primary}
                strokeWidth={1.5}
                pointerEvents="none"
              />
            )}
            {position.x >= area[0] && position.x <= area[2] && position.y >= area[1] && position.y <= area[3] && (
              <circle cx={px(position.x)} cy={py(position.y)} r={6} fill={palette.secondary.main} stroke={palette.background.paper} strokeWidth={2} pointerEvents="none" />
            )}
          </Box>
          <Typography variant="caption" component="div" sx={{ color: "text.secondary", minHeight: "1.5em", fontVariantNumeric: "tabular-nums" }}>
            {hover && hover.z !== null
              ? t("X {x} · Y {y} mm: Z up to {z} µm", { x: fmt(hover.x / 1000, 1), y: fmt(hover.y / 1000, 1), z: fmt(hover.z, 0) })
              : t("Dark: the lens may go up to its limit. Pale: it stays below the holder. Dot: where the stage is.")}
          </Typography>
        </Box>

        <Box sx={{ flex: "1 1 260px", minWidth: 0, display: "flex", flexDirection: "column", gap: 1.5 }}>
          <Typography variant="body2">
            {t("Drive the light spot to an edge of the window, then press that edge. The one next to the spot is filled.")}
          </Typography>
          <Box
            sx={{
              display: "grid",
              gap: 1,
              gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
              gridTemplateAreas: '". a ." "b c d" ". e ."',
              "& > :nth-of-type(1)": { gridArea: "a" },
              "& > :nth-of-type(2)": { gridArea: "b" },
              "& > :nth-of-type(3)": { gridArea: "d" },
              "& > :nth-of-type(4)": { gridArea: "e" },
              "& > :nth-of-type(5)": { gridArea: "c" },
            }}
          >
            {edges.map(teach)}
            <Button size="small" variant="outlined" disabled={busy || holder.hasModel} onClick={() => onTeach("centre")} sx={{ minHeight: 40, lineHeight: 1.25, textTransform: "none" }}>
              {t("Middle is here")}
            </Button>
          </Box>
          <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 1 }}>
            <NumberSetting
              label={t("Window X")}
              value={holder.windowMm[0]}
              unit="mm"
              min={5}
              max={1000}
              disabled={holder.hasModel}
              onSave={(v) => onSettings({ holder: { windowMm: [v, holder.windowMm[1]] } })}
            />
            <NumberSetting
              label={t("Window Y")}
              value={holder.windowMm[1]}
              unit="mm"
              min={5}
              max={1000}
              disabled={holder.hasModel}
              onSave={(v) => onSettings({ holder: { windowMm: [holder.windowMm[0], v] } })}
            />
            <NumberSetting
              label={t("Rim below sample")}
              value={holder.rimDepthUm / 1000}
              unit="mm"
              min={0}
              max={50}
              disabled={holder.hasModel}
              onSave={(v) => onSettings({ holder: { rimDepthUm: v * 1000 } })}
            />
          </Box>
          <Typography variant="caption" sx={{ color: "text.secondary" }}>
            {t("The window size is used by “Middle is here”. Rim: how far the lowest part of the holder reaches below the sample.")}
          </Typography>

          {holder.hasModel ? (
            <Alert severity="success" action={<Button color="inherit" size="small" disabled={busy} onClick={onClearModel}>{t("Remove")}</Button>}>
              {t("The underside comes from a 3D model instead of the window.")}
            </Alert>
          ) : (
            <Box>
              <Typography variant="body2" sx={{ fontWeight: 600 }}>{t("Or use a 3D model of the holder")}</Typography>
              <Typography variant="caption" component="div" sx={{ color: "text.secondary" }}>
                {t("STL in mm, lens side down. Set the rim above and drive the light spot to the middle of the holder first: that is where the model is placed.")}
              </Typography>
              {[
                ["mirrorX", t("Mirror X")],
                ["mirrorY", t("Mirror Y")],
                ["flipZ", t("Upside down")],
              ].map(([key, label]) => (
                <FormControlLabel
                  key={key}
                  control={<Checkbox size="small" checked={model[key]} onChange={(e) => setModel((m) => ({ ...m, [key]: e.target.checked }))} />}
                  label={label}
                />
              ))}
              <Button size="small" variant="outlined" startIcon={<UploadFileRoundedIcon />} disabled={busy} onClick={() => file.current?.click()}>
                {t("Choose STL file…")}
              </Button>
              <input ref={file} type="file" accept=".stl" hidden onChange={readModel} aria-label={t("Choose STL file…")} />
            </Box>
          )}
        </Box>
      </Box>
    </Box>
  );
}
