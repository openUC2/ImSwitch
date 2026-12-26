// src/components/objective/LensProtectionPanel.jsx
// "Lens protection" on the objective page (docs/OBJECTIVE_GUARD.md): switch it on and off, set
// the working distance of each lens, tell it where the sample lies and what the holder looks
// like. The stage driver refuses every move that would bring a lens closer than set here.
import React, { useState } from "react";
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Chip,
  FormControlLabel,
  Paper,
  Switch,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import ShieldRoundedIcon from "@mui/icons-material/ShieldRounded";
import GppMaybeRoundedIcon from "@mui/icons-material/GppMaybeRounded";
import ConfirmDialog from "../../mobile/components/ConfirmDialog.jsx";
import LensClearance from "./LensClearance.jsx";
import LensPickerDialog from "./LensPickerDialog.jsx";
import LensProtectionCard from "./LensProtectionCard.jsx";
import SampleSurfacePanel from "./SampleSurfacePanel.jsx";
import HolderPanel from "./HolderPanel.jsx";
import NumberSetting from "./NumberSetting.jsx";
import useObjectiveGuard from "./useObjectiveGuard.js";
import { fmt } from "./objectiveSlots";
import { length, problemText } from "./lensProtection";
import apiObjectiveControllerSetObjectiveParameters from "../../backendapi/apiObjectiveControllerSetObjectiveParameters.js";
import * as api from "../../backendapi/apiObjectiveGuard.js";
import { useT } from "../../i18n";

function Fold({ title, summary, children }) {
  return (
    <Accordion variant="outlined" disableGutters slotProps={{ transition: { unmountOnExit: true } }} sx={{ borderRadius: 2, "&:before": { display: "none" } }}>
      <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />}>
        <Box sx={{ display: "flex", gap: 1.5, alignItems: "baseline", flexWrap: "wrap" }}>
          <Typography sx={{ fontWeight: 700 }}>{title}</Typography>
          <Typography variant="body2" sx={{ color: "text.secondary" }}>{summary}</Typography>
        </Box>
      </AccordionSummary>
      <AccordionDetails>{children}</AccordionDetails>
    </Accordion>
  );
}

function ZDirection({ guard, busy, onSettings }) {
  const t = useT();
  return (
    <Box>
      <Typography variant="body2" sx={{ mb: 0.75 }}>
        {t("Which way does Z bring the lens closer to the sample? If you are not sure: retract, move Z by 100 µm and look at the lens.")}
      </Typography>
      <ToggleButtonGroup
        exclusive
        size="small"
        value={guard.zTowardSample}
        disabled={busy}
        onChange={(_, v) => v && onSettings({ zTowardSample: v })}
        aria-label={t("Direction of Z")}
        sx={{ "& .MuiToggleButton-root": { minHeight: 40, textTransform: "none", px: 2 } }}
      >
        <ToggleButton value="positive">{t("Larger Z is closer")}</ToggleButton>
        <ToggleButton value="negative">{t("Smaller Z is closer")}</ToggleButton>
      </ToggleButtonGroup>
    </Box>
  );
}

export default function LensProtectionPanel({ onUseFocus, onOpticsChanged, notify }) {
  const t = useT();
  const { guard, z, position, change, refresh } = useObjectiveGuard();
  const [busy, setBusy] = useState(false);
  const [picking, setPicking] = useState(null); // the lens whose slot is being filled
  const [confirm, setConfirm] = useState(null);

  if (!guard) return null; // a backend without lens protection

  const run = async (request, message) => {
    setBusy(true);
    const ok = await change(request, message);
    setBusy(false);
    return ok;
  };
  const settings = (s) => run(api.apiSetObjectiveGuardSettings(s));
  const setLens = async (slot, values) => {
    const ok = await run(apiObjectiveControllerSetObjectiveParameters({ objectiveSlot: slot, ...values }));
    if (ok) onOpticsChanged?.();
    return ok;
  };

  const problem = problemText(guard, t);
  const paused = guard.enabled && !guard.active;

  const toggle = (on) => {
    if (on) {
      run(api.apiSetObjectiveGuardEnabled(true), t("Lens protection is on"));
      return;
    }
    setConfirm({
      title: t("Switch the lens protection off?"),
      text:
        guard.focusCeiling === null
          ? t("Nothing will then stop an objective before it touches the sample, neither here nor in a scan.")
          : t("Only the one Z limit for all lenses from the motor settings ({z} µm) counts then.", { z: fmt(guard.focusCeiling, 0) }),
      confirmLabel: t("Switch off"),
      danger: true,
      onConfirm: () => run(api.apiSetObjectiveGuardEnabled(false), t("Lens protection is off")),
    });
  };

  const setMode = (lens, values) => {
    if (values.limitMode !== "off") return setLens(lens.slot, values);
    setConfirm({
      title: t("No limit for {name}?", { name: lens.name }),
      text: t("This lens can then be driven into the sample. With the turret it also no longer counts while it stands beside the beam."),
      confirmLabel: t("No limit"),
      danger: true,
      onConfirm: () => setLens(lens.slot, values),
    });
    return undefined;
  };

  const pick = async (choice) => {
    const lens = picking;
    setPicking(null);
    const same = Math.abs(Number(lens.magnification) - choice.magnification) < 0.5 && Math.abs(Number(lens.NA) - choice.NA) <= 0.03;
    const values = { workingDistance: choice.workingDistanceMm, noseDiameter: choice.noseDiameterMm };
    if (!same) Object.assign(values, { objectiveName: choice.name, magnification: choice.magnification, NA: choice.NA });
    if ((await setLens(lens.slot, values)) && !same) {
      notify?.(t("Slot {n} now holds {name}. Its pixel size and focus still belong to the lens before: calibrate them.", { n: lens.slot + 1, name: choice.name }), "warning");
    }
  };

  const askRetract = () =>
    setConfirm({
      title: t("Retract the lens?"),
      text: t("Z moves away from the sample to {z} µm. There the turret may turn and the stage may go anywhere.", { z: fmt(guard.clearZ, 0) }),
      confirmLabel: t("Retract lens"),
      onConfirm: () => run(api.apiRetractObjective()),
    });

  const chip = guard.active ? (
    <Chip size="small" color="success" icon={<ShieldRoundedIcon />} label={t("On")} />
  ) : paused ? (
    <Chip size="small" color="warning" icon={<GppMaybeRoundedIcon />} label={t("On, but not working")} />
  ) : (
    <Chip size="small" variant="outlined" label={t("Off")} />
  );
  const { surface, holder } = guard;

  return (
    <Paper variant="outlined" component="section" aria-label={t("Lens protection")} sx={{ p: 2, borderRadius: 2, minWidth: 0, display: "flex", flexDirection: "column", gap: 2 }}>
      <Box>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
          <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>{t("Lens protection")}</Typography>
          {chip}
          <Box sx={{ flex: 1 }} />
          <FormControlLabel
            labelPlacement="start"
            control={
              <Switch
                checked={Boolean(guard.enabled)}
                disabled={busy || (!guard.enabled && Boolean(problem))}
                onChange={(e) => toggle(e.target.checked)}
              />
            }
            label={t("Protect the lenses")}
          />
        </Box>
        <Typography variant="body2" sx={{ color: "text.secondary" }}>
          {t("Stops every stage move before an objective reaches the sample: by hand, while focusing, when switching lenses and in scans. The gamepad reaches the motors directly and is only stopped with limits on the motor board (“More settings”).")}
        </Typography>
      </Box>

      {problem && (
        <Alert severity={guard.enabled ? "warning" : "info"}>
          {guard.enabled ? t("The protection is switched on but cannot work:") : t("Still needed before it can be switched on:")} {problem}
          {guard.problem?.code === "direction" && (
            <Box sx={{ mt: 1 }}>
              <ZDirection guard={guard} busy={busy} onSettings={settings} />
            </Box>
          )}
        </Alert>
      )}
      {guard.enabled && guard.zHomed === false && (
        <Alert severity="warning">
          {t("Z was not homed since the motor board started, so the height of the lens is not known. Home Z before you go towards the sample.")}
        </Alert>
      )}

      <LensClearance guard={guard} z={z} onRetract={askRetract} busy={busy} />

      {guard.supported && (
        <>
          <Box sx={{ display: "grid", gap: 2, gridTemplateColumns: { xs: "minmax(0, 1fr)", lg: "repeat(2, minmax(0, 1fr))" } }}>
            {guard.lenses.map((lens) => (
              <LensProtectionCard
                key={lens.slot}
                guard={guard}
                lens={lens}
                z={z}
                onChange={(values) => ("limitMode" in values ? setMode(lens, values) : setLens(lens.slot, values))}
                onPick={() => setPicking(lens)}
                onUseFocus={async () => {
                  await onUseFocus?.(lens.slot);
                  refresh();
                }}
              />
            ))}
          </Box>

          <Box>
            <Fold
              title={t("The sample")}
              summary={
                surface.kind === "none"
                  ? t("as stored")
                  : surface.kind === "plane"
                    ? t("height and tilt measured")
                    : t("height measured")
              }
            >
              <SampleSurfacePanel
                guard={guard}
                busy={busy}
                onAdd={(glassUm) => run(api.apiAddObjectiveGuardPoint(glassUm), t("Sample surface stored"))}
                onClear={() => run(api.apiClearObjectiveGuardSurface())}
              />
            </Fold>
            <Fold
              title={t("The sample holder")}
              summary={
                !holder.enabled
                  ? t("not considered")
                  : holder.hasModel
                    ? t("3D model")
                    : holder.openings.length
                      ? t("window {x} × {y} mm", { x: fmt(holder.windowMm[0], 1), y: fmt(holder.windowMm[1], 1) })
                      : t("window not set")
              }
            >
              <HolderPanel
                guard={guard}
                position={position}
                busy={busy}
                onSettings={settings}
                onTeach={(edge) => run(api.apiTeachHolderEdge(edge))}
                onModel={(model) => run(api.apiSetHolderModel(model), t("Holder model stored"))}
                onClearModel={() => run(api.apiClearHolderModel())}
              />
            </Fold>
            <Fold
              title={t("More settings")}
              summary={guard.zTowardSample === null ? t("direction of Z not set") : guard.zTowardSample === "positive" ? t("larger Z is closer") : t("smaller Z is closer")}
            >
              <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <ZDirection guard={guard} busy={busy} onSettings={settings} />
                {guard.hasTurret && (
                  <Box>
                    <FormControlLabel
                      control={<Switch checked={Boolean(guard.parkedLens)} disabled={busy} onChange={(e) => settings({ parkedLens: e.target.checked })} />}
                      label={t("The lens beside the beam counts too")}
                    />
                    <Typography variant="body2" sx={{ color: "text.secondary" }}>
                      {t("Both lenses rise together and stand {distance} apart. Without this, focusing with the long working distance can lift the other lens into the slide. Switch it off only if there is no sample or holder above the second lens.", { distance: length(guard.parkedDistance) })}
                    </Typography>
                    <NumberSetting
                      label={t("Free height for the turret")}
                      value={guard.turretClearanceUm / 1000}
                      unit="mm"
                      min={0}
                      max={20}
                      helper={t("The lens goes this far below the sample before the turret turns")}
                      onSave={(v) => settings({ turretClearanceUm: v * 1000 })}
                      sx={{ mt: 1.5, maxWidth: 340 }}
                    />
                  </Box>
                )}
                <Box>
                  <FormControlLabel
                    control={
                      <Switch
                        checked={Boolean(guard.firmware?.wanted)}
                        disabled={busy || (!guard.firmware?.wanted && !guard.firmware?.supported)}
                        onChange={(e) => settings({ firmwareLimits: e.target.checked })}
                      />
                    }
                    label={t("Limits on the motor board")}
                  />
                  <Typography variant="body2" sx={{ color: "text.secondary" }}>
                    {guard.firmware?.supported
                      ? t("The motor boards refuse to pass the limit themselves, so the gamepad is covered too.")
                      : guard.firmware?.supported == null && guard.firmware?.lacking
                      ? t("Asking the motor boards whether they can do this…")
                      : t("Also stops the gamepad. Needs motor firmware with soft limits; the one on this microscope does not have them.")}
                  </Typography>
                  {guard.firmware?.supported && guard.firmware.lacking?.length > 0 && (
                    <Typography variant="body2" sx={{ color: "warning.main" }}>
                      {t("The motor boards of {axes} still need the new firmware: the gamepad is not stopped there.", {
                        axes: guard.firmware.lacking.join(", "),
                      })}
                    </Typography>
                  )}
                </Box>
              </Box>
            </Fold>
          </Box>
        </>
      )}

      <LensPickerDialog open={Boolean(picking)} lens={picking} onClose={() => setPicking(null)} onPick={pick} />
      <ConfirmDialog
        open={Boolean(confirm)}
        title={confirm?.title}
        text={confirm?.text}
        confirmLabel={confirm?.confirmLabel}
        danger={confirm?.danger}
        onCancel={() => setConfirm(null)}
        onConfirm={() => {
          const action = confirm?.onConfirm;
          setConfirm(null);
          action?.();
        }}
      />
    </Paper>
  );
}
