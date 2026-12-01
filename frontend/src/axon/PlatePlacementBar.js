// Where the plate on the plate map lies on the stage, and how to measure it.
//
// One line under the map toolbar for labware layouts: the first well's stage
// position, the plate's angle and whether that was measured. "Place plate"
// opens the steps: centre the first well in the camera image and press Set
// (the plate's position), then a well far from it (its rotation). For wells
// larger than the field, three points on the first well's rim give its
// centre. The backend keeps the placement in the setup (setPlatePlacement),
// shared with well lists and SiLA.
import React, { useState } from "react";
import { useSelector } from "react-redux";
import { Alert, Box, Button, TextField, Typography } from "@mui/material";
import * as wellSelectorSlice from "../state/slices/WellSelectorSlice.js";
import apiPositionerControllerGetPositions from "../backendapi/apiPositionerControllerGetPositions.js";
import apiPositionerControllerMovePositionerXYZ from "../backendapi/apiPositionerControllerMovePositionerXYZ.js";
import apiExperimentControllerSetPlatePlacement from "../backendapi/apiExperimentControllerSetPlatePlacement.js";
import apiExperimentControllerResetPlatePlacement from "../backendapi/apiExperimentControllerResetPlatePlacement.js";
import { farWell } from "./plateLayout.js";

// Plain integers: a locale's thousands dot ("12.130") reads like a decimal point
const um = (v) => (Number.isFinite(Number(v)) ? String(Math.round(Number(v))) : "?");

/** One sentence about a placement: where the first well is and how it was found. */
export function placementSummary(layout) {
  const p = layout?.placement || {};
  const first = layout?.firstWell || "A1";
  const [x, y] = p.a1 || [];
  const angle = Number(p.angle_deg || 0);
  const turned = Math.abs(angle) > 0.05 ? `, turned ${angle.toFixed(Math.abs(angle) % 90 ? 1 : 0)}°` : "";
  const where = `${first} at X ${um(x)}, Y ${um(y)} µm${turned}`;
  if (!p.calibrated) return `${where}: not measured, where the map draws it`;
  const when = p.timestamp ? ` ${String(p.timestamp).replace("T", " ").slice(0, 16)}` : "";
  const wells = Object.keys(p.wells || {}).join(" + ");
  const how = p.method === "rim" ? `rim of ${wells}` : p.method === "sila-origin" ? "SiLA origin" : wells;
  const fit = p.residual_um != null ? `, wells within ${Number(p.residual_um).toFixed(0)} µm` : "";
  return `${where}: measured${when} (${how}${fit})`;
}

export default function PlatePlacementBar({ layout, onPlaced }) {
  const loadName = layout.labwareLoadName;
  const first = layout.firstWell || "A1";
  const [open, setOpen] = useState(false);
  const [wellA, setWellA] = useState(first);
  const [wellB, setWellB] = useState(() => farWell(layout));
  const [session, setSession] = useState({}); // wells set in this round, well -> [x, y]
  const [rim, setRim] = useState([]);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState(null); // { severity, text }
  // Go to moves like a click on the map: the XY speed selector's value
  const moveSpeedXY = useSelector(
    (s) => Number(wellSelectorSlice.getWellSelectorState(s)?.moveCameraSpeedXY) || 20000,
  );

  const stageXY = async () => {
    const all = await apiPositionerControllerGetPositions();
    const pos = Object.values(all || {})[0] || {};
    const xy = [Number(pos.X), Number(pos.Y)];
    if (!xy.every(Number.isFinite)) throw new Error("no stage position");
    return xy;
  };

  const send = async (body, done) => {
    setBusy(true);
    try {
      const out = await apiExperimentControllerSetPlatePlacement({ load_name: loadName, ...body });
      const rimText = out.rimDiameterUm ? ` Rim: ⌀ ${(out.rimDiameterUm / 1000).toFixed(2)} mm.` : "";
      const spacing = out.spacing_scale ? ` Spacing ${(out.spacing_scale * 100).toFixed(1)} % of the plate's.` : "";
      setNote({ severity: "success", text: `${done}${rimText}${spacing}` });
      onPlaced && onPlaced();
    } catch (e) {
      setNote({ severity: "error", text: e?.response?.data?.detail || e?.message || String(e) });
    } finally {
      setBusy(false);
    }
  };

  const setHere = async (well) => {
    const name = String(well || "").trim().toUpperCase();
    if (!name) return;
    try {
      const xy = await stageXY();
      const wells = { ...session, [name]: xy };
      setSession(wells);
      const n = Object.keys(wells).length;
      await send({ wells }, n > 1
        ? `Placed from ${Object.keys(wells).join(" and ")}: position and rotation.`
        : `Placed at ${name}. Now centre a far well for the rotation, or keep the angle.`);
    } catch (e) {
      setNote({ severity: "error", text: `Could not read the stage: ${e?.message || e}` });
    }
  };

  const addRimPoint = async () => {
    try {
      const pts = [...rim, await stageXY()].slice(-3);
      setRim(pts);
      if (pts.length < 3) {
        setNote({ severity: "info", text: `Rim point ${pts.length} of 3 kept. Move along the rim of ${wellA} and add the next.` });
        return;
      }
      const name = String(wellA || first).trim().toUpperCase();
      const others = Object.fromEntries(Object.entries(session).filter(([w]) => w !== name));
      await send({ wells: others, rim_well: name, rim_points: pts }, `Placed from three points on the rim of ${name}.`);
      setRim([]);
    } catch (e) {
      setNote({ severity: "error", text: `Could not read the stage: ${e?.message || e}` });
    }
  };

  const goTo = (well) => {
    const name = String(well || "").trim().toUpperCase();
    const w = (layout.wells || []).find((it) => it.id === name);
    if (!w) {
      setNote({ severity: "warning", text: `No well ${name} on this plate.` });
      return;
    }
    apiPositionerControllerMovePositionerXYZ({ x: w.x, y: w.y, isAbsolute: true, speed: moveSpeedXY })
      .catch((e) => setNote({ severity: "error", text: e?.response?.data?.detail || String(e) }));
  };

  const forget = async () => {
    setBusy(true);
    try {
      await apiExperimentControllerResetPlatePlacement(loadName);
      setSession({});
      setRim([]);
      setNote({ severity: "info", text: "Measurement forgotten: the plate lies where the map draws it." });
      onPlaced && onPlaced();
    } finally {
      setBusy(false);
    }
  };

  const wellField = (value, onChange, label) => (
    <TextField
      size="small"
      label={label}
      value={value}
      onChange={(e) => onChange(e.target.value.toUpperCase())}
      inputProps={{ maxLength: 4 }}
      sx={{ width: 84 }}
    />
  );

  return (
    <Box sx={{ mb: 1 }}>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
        <Typography variant="body2" sx={{ flex: 1, minWidth: 220 }}>
          <b>{layout.name}</b>: {placementSummary(layout)}
        </Typography>
        <Button size="small" variant={open ? "contained" : "outlined"} onClick={() => setOpen(!open)}>
          Place plate
        </Button>
      </Box>
      {open && (
        <Box sx={{ mt: 1, p: 1, border: 1, borderColor: "divider", borderRadius: 1 }}>
          <Typography variant="caption" color="text.secondary" component="div" sx={{ mb: 1 }}>
            Centre a well in the camera image (Camera feed, or the picture-in-picture over the map)
            and press Set: that places the plate. Then centre a well far from it and press Set:
            that measures how the plate is turned. The map, well lists and SiLA use it.
          </Typography>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap", mb: 1 }}>
            {wellField(wellA, setWellA, "First well")}
            <Button size="small" variant="contained" disabled={busy} onClick={() => setHere(wellA)}>
              Set: centred now
            </Button>
            <Button size="small" onClick={() => goTo(wellA)}>Go to</Button>
            <Box sx={{ width: 16 }} />
            {wellField(wellB, setWellB, "Far well")}
            <Button size="small" variant="outlined" disabled={busy} onClick={() => setHere(wellB)}>
              Set: centred now
            </Button>
            <Button size="small" onClick={() => goTo(wellB)}>Go to</Button>
          </Box>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
            <Typography variant="caption" color="text.secondary">
              Well larger than the field: put three points of the first well&apos;s rim on the image centre.
            </Typography>
            <Button size="small" variant="outlined" disabled={busy} onClick={addRimPoint}>
              Rim point {rim.length + 1} of 3
            </Button>
            {layout.placement?.calibrated && (
              <Button size="small" color="inherit" disabled={busy} onClick={forget} sx={{ ml: "auto" }}>
                Forget measurement
              </Button>
            )}
          </Box>
          {note && (
            <Alert severity={note.severity} sx={{ mt: 1, py: 0 }} onClose={() => setNote(null)}>
              {note.text}
            </Alert>
          )}
        </Box>
      )}
    </Box>
  );
}
