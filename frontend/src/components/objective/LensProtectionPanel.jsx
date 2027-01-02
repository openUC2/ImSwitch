// src/components/objective/LensProtectionPanel.jsx
// The Z limit on the objective page (docs/OBJECTIVE_GUARD.md): where Z stops and which lens says
// so, one card per lens, where the sample lies and what its holder looks like. The stage driver
// refuses every move that would bring a lens closer than set here.
import React, { useState } from "react";
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  FormControlLabel,
  Paper,
  Switch,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import HomeRoundedIcon from "@mui/icons-material/HomeRounded";
import ConfirmDialog from "../../mobile/components/ConfirmDialog.jsx";
import LensCard from "./LensCard.jsx";
import LensClearance from "./LensClearance.jsx";
import LensPickerDialog from "./LensPickerDialog.jsx";
import SampleSurfacePanel from "./SampleSurfacePanel.jsx";
import HolderPanel from "./HolderPanel.jsx";
import NumberSetting from "./NumberSetting.jsx";
import ZScale from "./ZScale.jsx";
import useObjectiveGuard from "./useObjectiveGuard.js";
import { fmt } from "./objectiveSlots";
import { problemText, sameOptics } from "./lensProtection";
import apiObjectiveControllerSetObjectiveParameters from "../../backendapi/apiObjectiveControllerSetObjectiveParameters.js";
import apiPositionerControllerHomeAxis from "../../backendapi/apiPositionerControllerHomeAxis.js";
import * as api from "../../backendapi/apiObjectiveGuard.js";
import { openApp } from "../../utils/openApp.js";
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

/** `slots`: the stored values of each lens (getSlots); `children`: more settings of the turret. */
export default function LensProtectionPanel({ slots, hasMotor, onStorePosition, onUseCurrent, onOpticsChanged, notify, children }) {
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
      text: t("Nothing will then stop an objective before it touches the sample, neither here nor in a scan."),
      confirmLabel: t("Switch off"),
      danger: true,
      onConfirm: () => run(api.apiSetObjectiveGuardEnabled(false), t("Lens protection is off")),
    });
  };

  const pick = async (choice) => {
    const lens = picking;
    setPicking(null);
    const same = sameOptics(lens, choice);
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

  const askHomeZ = () =>
    setConfirm({
      title: t("Home Z?"),
      text: t("Z drives to its home switch and counts from there again. Look that nothing is in its way."),
      confirmLabel: t("Home Z"),
      onConfirm: () => run(apiPositionerControllerHomeAxis("Z"), t("Z drives to its home switch")),
    });

  // a value of a lens was changed on its card: what the limit makes of it comes with the next state
  const andRefresh = (action) => async (...args) => {
    await action?.(...args);
    refresh();
  };
  const { surface, holder } = guard;

  return (
    <>
    <Paper variant="outlined" component="section" aria-label={t("Z limit")} sx={{ p: 2, borderRadius: 2, minWidth: 0, display: "flex", flexDirection: "column", gap: 2 }}>
      <Box>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
          <Typography variant="subtitle1" component="h2" sx={{ fontWeight: 700, flex: 1 }}>{t("Z limit")}</Typography>
          <FormControlLabel
            labelPlacement="start"
            control={
              <Switch
                checked={Boolean(guard.enabled)}
                disabled={busy || !guard.supported}
                onChange={(e) => toggle(e.target.checked)}
              />
            }
            label={t("Protect the lenses")}
          />
        </Box>
        {!guard.enabled && (
          <Typography variant="body2" sx={{ color: "warning.main" }}>
            {t("Nothing stops a lens before it touches the sample. Only the travel ranges count.")}
          </Typography>
        )}
      </Box>

      {problem && (
        <Alert severity={guard.enabled ? "warning" : "info"}>
          {paused ? `${t("The protection is switched on but cannot work:")} ` : ""}{problem}
          {guard.problem?.code === "direction" && (
            <Box sx={{ mt: 1 }}>
              <ZDirection guard={guard} busy={busy} onSettings={settings} />
            </Box>
          )}
        </Alert>
      )}
      {guard.enabled && guard.zHomed === false && (
        <Alert
          severity="warning"
          action={
            <Button color="inherit" size="small" startIcon={<HomeRoundedIcon />} onClick={askHomeZ} disabled={busy}>
              {t("Home Z")}
            </Button>
          }
        >
          {t("Z was not homed since its motor board started, so nobody knows how close the lenses are. Until then Z only moves away from the sample and the turret does not turn.")}
        </Alert>
      )}

      <LensClearance guard={guard} z={z} onRetract={askRetract} busy={busy} />
      {guard.active && <ZScale guard={guard} z={z} />}
    </Paper>

    <Box sx={{ display: "grid", gap: 2, gridTemplateColumns: { xs: "minmax(0, 1fr)", lg: "repeat(2, minmax(0, 1fr))" } }}>
      {slots.map((slot) => {
        const lens = guard.lenses.find((l) => l.slot === slot.index);
        return (
          <LensCard
            key={slot.index}
            slot={slot}
            lens={lens}
            guard={guard}
            z={z}
            hasMotor={hasMotor}
            onChange={(values) => setLens(slot.index, values)}
            onPick={() => setPicking(lens)}
            onStorePosition={andRefresh((kind, value) => onStorePosition(slot.index, kind, value))}
            onUseCurrent={andRefresh((kind) => onUseCurrent(slot.index, kind))}
            onMeasure={() => openApp("frameSettings")}
          />
        );
      })}
    </Box>

      <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
        {guard.supported && (
          <>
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
          </>
        )}
        <Fold
          title={t("More")}
          summary={[
            guard.supported && (guard.zTowardSample === null ? t("direction of Z not set") : guard.zTowardSample === "positive" ? t("larger Z is closer") : t("smaller Z is closer")),
            guard.hasTurret && t("{mm} mm free height for the turret", { mm: fmt(guard.turretClearanceUm / 1000, 1) }),
            hasMotor && t("home the turret"),
            t("switch speed"),
          ].filter(Boolean).join(" · ")}
        >
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            {guard.supported && <ZDirection guard={guard} busy={busy} onSettings={settings} />}
            {guard.supported && guard.hasTurret && (
              <NumberSetting
                label={t("Free height for the turret")}
                value={guard.turretClearanceUm / 1000}
                unit="mm"
                min={0}
                max={20}
                helper={t("The lens goes this far below the sample before the turret turns")}
                onSave={(v) => settings({ turretClearanceUm: v * 1000 })}
                sx={{ maxWidth: 340 }}
              />
            )}
            {children}
          </Box>
        </Fold>
      </Box>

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
    </>
  );
}
