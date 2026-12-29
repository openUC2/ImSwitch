// src/components/objective/LensCard.jsx
// One slot of the turret: everything ImSwitch knows about the lens in it (the setup keeps it as
// one record, objective.slots) and how close it may get to the sample.
import React, { useState } from "react";
import { Box, Button, Chip, IconButton, Paper, TextField, Tooltip, Typography } from "@mui/material";
import CameraRoundedIcon from "@mui/icons-material/CameraRounded";
import CheckRoundedIcon from "@mui/icons-material/CheckRounded";
import CloseRoundedIcon from "@mui/icons-material/CloseRounded";
import EditRoundedIcon from "@mui/icons-material/EditRounded";
import MyLocationRoundedIcon from "@mui/icons-material/MyLocationRounded";
import LensDrawing from "./LensDrawing.jsx";
import NumberSetting from "./NumberSetting.jsx";
import { fmt } from "./objectiveSlots";
import { length, towards } from "./lensProtection";
import { useT } from "../../i18n";

const Heading = ({ children }) => (
  <Typography variant="subtitle2" component="h3" sx={{ color: "text.secondary", mt: 1.5 }}>
    {children}
  </Typography>
);

/** A stored value: what it is, the value with where it comes from, what can be done with it.
 * With `onSave` the pencil opens a field for `value`. */
function Row({ label, help = "", value, unit = "µm", digits = 1, note = "", onSave, children }) {
  const t = useT();
  const [draft, setDraft] = useState(null); // null: not editing
  const parsed = Number(draft);
  const valid = Boolean(draft?.trim()) && Number.isFinite(parsed);
  const save = () => {
    if (!valid) return;
    onSave(parsed);
    setDraft(null);
  };
  if (draft !== null) {
    return (
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, minHeight: 44, py: 0.5 }}>
        <TextField
          label={label}
          type="number"
          size="small"
          autoFocus
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") save();
            else if (e.key === "Escape") setDraft(null);
          }}
          InputProps={{ endAdornment: <Typography variant="caption">{unit}</Typography> }}
          sx={{ flex: 1, maxWidth: 260 }}
        />
        <IconButton color="primary" aria-label={t("Save {label}", { label })} disabled={!valid} onClick={save}>
          <CheckRoundedIcon />
        </IconButton>
        <IconButton aria-label={t("Cancel")} onClick={() => setDraft(null)}>
          <CloseRoundedIcon />
        </IconButton>
      </Box>
    );
  }
  return (
    <Box sx={{ display: "flex", alignItems: "center", flexWrap: "wrap", columnGap: 1.5, minHeight: 44 }}>
      <Tooltip title={help} enterDelay={500}>
        <Typography variant="body2" sx={{ color: "text.secondary", flex: "0 1 190px" }}>{label}</Typography>
      </Tooltip>
      <Typography component="span" sx={{ flex: "1 1 170px", minWidth: 0, fontWeight: 500, fontVariantNumeric: "tabular-nums" }}>
        {typeof value === "string" ? value : Number.isFinite(value) ? `${fmt(value, digits)} ${unit}` : t("not set")}
        {note && <Typography component="span" variant="body2" sx={{ color: "text.secondary" }}>, {note}</Typography>}
      </Typography>
      <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
        {children}
        {onSave && (
          <IconButton size="small" aria-label={t("Edit {label}", { label })} onClick={() => setDraft(Number.isFinite(value) ? String(value) : "")}>
            <EditRoundedIcon fontSize="small" />
          </IconButton>
        )}
      </Box>
    </Box>
  );
}

const day = (iso) => new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

/** `slot`: the stored values (getSlots); `lens`: what the Z limit makes of them (getObjectiveGuard),
 * missing when the stage cannot be protected. */
export default function LensCard({ slot, lens, guard, z, hasMotor, onChange, onPick, onStorePosition, onUseCurrent, onMeasure }) {
  const t = useT();
  const inBeam = guard.slot === slot.index;
  const distance =
    inBeam && lens?.gap && lens.focusHere !== null && Number.isFinite(Number(z))
      ? lens.gap - towards(guard) * (Number(z) - lens.focusHere)
      : null;
  const [shiftX, shiftY] = slot.xyOffset;

  return (
    <Paper
      variant="outlined"
      component="section"
      aria-label={slot.name}
      sx={{ p: 2, borderRadius: 2, borderWidth: inBeam ? 2 : 1, borderColor: inBeam ? "primary.main" : "divider", minWidth: 0 }}
    >
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1.5, flexWrap: "wrap" }}>
        <Typography variant="h6" component="h2" sx={{ fontWeight: 700 }}>{t("Slot {n}", { n: slot.index + 1 })}</Typography>
        <Typography sx={{ color: "text.secondary", flex: 1, minWidth: 0 }} noWrap>{slot.name}</Typography>
        {!slot.configured && <Chip size="small" color="warning" variant="outlined" label={t("Not configured")} />}
        {guard.active && guard.limit?.slot === slot.index && (
          <Chip size="small" color="warning" variant="outlined" label={t("Sets the Z limit")} />
        )}
        {inBeam && <Chip size="small" color="primary" label={t("In beam")} />}
      </Box>

      <Box sx={{ display: "flex", gap: 2.5, flexWrap: "wrap", alignItems: "flex-start" }}>
        {lens && (
          <Box sx={{ flex: "1 1 260px", maxWidth: 380, minWidth: 0, mx: "auto" }}>
            <LensDrawing
              lens={lens}
              style={lens.gap ? undefined : { width: "51%", margin: "0 auto" }} // the same scale without the enlarged gap
              zone={lens.gap ? { gap: lens.gap, allowed: lens.allowed, distance } : null}
            />
            {lens.allowed !== null && (
              <Typography variant="body2" sx={{ mt: 1 }}>
                {lens.gap
                  ? t("May go {past} past its focus. {rest} stay free to the glass.", {
                      past: length(lens.allowed),
                      rest: length(Math.max(0, lens.gap - lens.allowed)),
                    })
                  : t("May go {past} past its focus, half the working distance once that is set.", { past: length(lens.allowed) })}
                {lens.depthOfField ? ` ${t("Depth of field: {dof}.", { dof: length(lens.depthOfField) })}` : ""}
              </Typography>
            )}
          </Box>
        )}

        <Box sx={{ flex: "1 1 260px", minWidth: 0, display: "flex", flexDirection: "column", gap: 1.5 }}>
          <NumberSetting text label={t("Name")} value={slot.name} onSave={(v) => onChange({ objectiveName: v })} />
          <Box sx={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 1.5 }}>
            <NumberSetting
              label={t("Magnification")}
              value={slot.magnification > 0 ? slot.magnification : null}
              unit="×"
              min={1}
              max={200}
              required
              presets="4,10,20,40,60,100"
              onSave={(v) => onChange({ magnification: v })}
            />
            <NumberSetting
              label={t("NA")}
              value={slot.na > 0 ? slot.na : null}
              min={0.01}
              max={1.7}
              onSave={(v) => onChange({ NA: v })}
            />
            {lens && (
              <>
                <NumberSetting
                  label={t("Working distance")}
                  value={lens.workingDistance}
                  unit="mm"
                  min={0.01}
                  max={100}
                  required
                  presets="0.17,0.6,1,4,17"
                  helper={
                    lens.workingDistance
                      ? ""
                      : lens.suggestion
                        ? t("“WD” on the lens; {name} has {wd}", { name: lens.suggestion.name, wd: fmt(lens.suggestion.workingDistanceMm, 2) })
                        : t("“WD” on the lens")
                  }
                  onSave={(v) => onChange({ workingDistance: v })}
                />
                <NumberSetting
                  label={t("Width of the front")}
                  value={lens.noseDiameter}
                  unit="mm"
                  min={1}
                  max={100}
                  presets="12,16,20,22,26"
                  onSave={(v) => onChange({ noseDiameter: v })}
                />
              </>
            )}
          </Box>
          {lens && (
            <Button variant="outlined" startIcon={<CameraRoundedIcon />} onClick={onPick} sx={{ alignSelf: "flex-start", minHeight: 40 }}>
              {t("Choose from the lens list…")}
            </Button>
          )}
        </Box>
      </Box>

      <Heading>{t("Stored positions")}</Heading>
      <Row
        label={t("In focus at Z")}
        help={t("Z at which this objective is in focus. With Z leveling on, switching moves Z by the difference between the two stored foci.")}
        value={lens ? lens.focus ?? NaN : slot.focusPosition} // the stored one is 0 when there is none
        onSave={(v) => onStorePosition("z", v)}
      >
        <Button size="small" variant="outlined" startIcon={<MyLocationRoundedIcon />} onClick={() => onUseCurrent("z")} disabled={!inBeam}>
          {t("Use current")}
        </Button>
      </Row>
      {hasMotor && (
        <Row
          label={t("In the beam at A")}
          help={t("Revolver A position that puts this objective under the optical axis.")}
          value={slot.turretPosition}
          onSave={(v) => onStorePosition("a", v)}
        >
          <Button size="small" variant="outlined" startIcon={<MyLocationRoundedIcon />} onClick={() => onUseCurrent("a")}>
            {t("Use current")}
          </Button>
        </Row>
      )}
      {slot.index > 0 && (
        <Row
          label={t("Picture shifted against slot 1")}
          help={t("The stage goes this far when the lens changes, so that the same spot stays in the picture. The FRAME calibration measures it.")}
          value={`X ${fmt(shiftX)}, Y ${fmt(shiftY)} µm`}
        />
      )}

      <Heading>{t("Camera")}</Heading>
      <Row
        label={t("Pixel size")}
        help={t("The pixel size drives stitching, tiling and click-to-move — keep it in sync with the mounted objective.")}
        value={slot.pixelSize}
        digits={3}
        note={slot.calibrated ? t("measured on {day}", { day: day(slot.calibrated) }) : ""}
        onSave={(v) => onChange({ pixelsize: v })}
      >
        <Button size="small" onClick={onMeasure}>{slot.calibrated ? t("Measure again") : t("Measure")}</Button>
      </Row>
      <Row
        label={t("Exposure and gain")}
        value={slot.exposureMs === null && slot.gain === null
          ? t("not used yet")
          : t("{ms} ms, gain {gain}", { ms: fmt(slot.exposureMs), gain: fmt(slot.gain) })}
        note={slot.exposureMs === null && slot.gain === null ? "" : t("as last used with this lens")}
      />
    </Paper>
  );
}
