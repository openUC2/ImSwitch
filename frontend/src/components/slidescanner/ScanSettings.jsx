// "How to scan": what the run uses for all slides. The light and exposure rows are also in the
// Microscope tab, where the live image shows them.
import React, { useState } from "react";
import { useSelector } from "react-redux";

import apiStorageControllerSetActivePath from "../../backendapi/apiStorageControllerSetActivePath";
import { useT } from "../../i18n";
import { getStorageState } from "../../state/slices/StorageSlice";
import { Box } from "@mui/material";
import StrobeSettingsButton from "../StrobeSettingsButton";
import { Input, Label, Note, Row, Section, Select, TextBtn } from "./bench";
import { errorText, formatBytes, freeAfter } from "./slideScanner";

/** Light, its intensity and the exposure of the scan. */
export const LightRows = ({ info, profile, disabled, onChange }) => {
  const t = useT();
  const powers = useSelector((state) => state.laserState?.lasers) || {};
  const lights = info?.lights || [];
  const light = lights.find((l) => l.name === profile.light);
  return (
    <>
      <Row label={t("Light")}>
        <Select
          aria-label={t("Light")}
          value={profile.light}
          disabled={disabled}
          // a light that is set already keeps its intensity
          onChange={(name) =>
            onChange({ light: name, intensity: powers[name]?.power || profile.intensity })}
          options={[{ value: "", label: t("As set by hand") }].concat(
            lights.map((l) => ({ value: l.name, label: l.name })),
          )}
          sx={{ flex: 1 }}
        />
        {light && (
          <Input
            type="number"
            aria-label={t("Intensity")}
            min={light.min}
            max={light.max}
            value={profile.intensity}
            disabled={disabled}
            title={t("Intensity ({min}–{max})", { min: light.min, max: light.max })}
            onChange={(e) => onChange({ intensity: Number(e.target.value) || 0 })}
            sx={{ width: 84, flex: "0 0 84px" }}
          />
        )}
      </Row>
      <Row label={t("Exposure")}>
        <Input
          type="number"
          aria-label={t("Exposure")}
          min={0}
          placeholder={t("as in the live image")}
          title={t("Empty: the exposure this objective was last used with")}
          value={profile.exposureMs ?? ""}
          disabled={disabled}
          onChange={(e) =>
            onChange({ exposureMs: e.target.value === "" ? null : Number(e.target.value) })
          }
        />
        <Label sx={{ textTransform: "none" }}>ms</Label>
      </Row>
    </>
  );
};

const LOW_BYTES = 1e9; // ImSwitch and the system need some room as well

/** The drive the scan is saved to: the one setting of ImSwitch for all apps (also in its top
 * bar), with a warning when this scan would fill it. */
export const SaveTo = ({ bytes, disabled }) => {
  const t = useT();
  const status = useSelector(getStorageState)?.status;
  const [error, setError] = useState("");
  const [switching, setSwitching] = useState(false);
  const drives = (status?.storage_devices || []).filter((d) => d.is_available);
  const active = status?.active_device;
  if (!drives.length || !active) return null;
  const left = freeAfter(active, bytes);
  const choose = (path) => {
    setError("");
    setSwitching(true);
    apiStorageControllerSetActivePath(path, true)
      .catch((e) => setError(errorText(e, t("The drive was not changed."))))
      .finally(() => setSwitching(false));
  };
  return (
    <>
      <Row label={t("Save to")}>
        <Select
          aria-label={t("Save to")}
          title={t("For all apps; also in the top bar, with a write speed test")}
          value={active.path}
          disabled={disabled || switching}
          onChange={choose}
          options={drives.map((d) => {
            const free = d.usage?.free;
            const label = d.is_internal ? t("Internal storage") : d.label;
            return {
              value: d.path,
              label: Number.isFinite(free) ? `${label} · ${t("{size} free", { size: formatBytes(free) })}` : label,
              disabled: d.writable === false,
            };
          })}
          sx={{ flex: 1 }}
        />
      </Row>
      {left != null && left < LOW_BYTES && (
        <Note tone="error">
          {t("This scan takes about {need}; only {free} are free there. Choose another drive or delete old scans.", {
            need: formatBytes(bytes),
            free: formatBytes(active.usage.free),
          })}
        </Note>
      )}
      {error && <Note tone="error">{error}</Note>}
    </>
  );
};

const Check = ({ label, children, checked, disabled, onChange }) => (
  <Row label={label}>
    <Box component="label" sx={{ display: "flex", alignItems: "center", gap: 1, fontSize: 13 }}>
      <input
        type="checkbox"
        checked={!!checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      {children}
    </Box>
  </Row>
);

const ScanSettings = ({ info, profile, bytes, disabled, onChange, onOpenAcquisition }) => {
  const t = useT();
  const [more, setMore] = useState(false);
  const objectives = info?.objectives?.slots || [];
  return (
    <Section step={3} done={!!info} title={t("How to scan")}>
      <Row label={t("Objective")}>
        <Select
          aria-label={t("Objective")}
          value={profile.objectiveSlot ?? ""}
          disabled={disabled}
          onChange={(v) => onChange({ objectiveSlot: Number(v) })}
          options={objectives.map((o) => ({
            value: o.slot,
            label: `${o.name} · ${Math.round(o.fov.x)} × ${Math.round(o.fov.y)} µm`,
          }))}
          sx={{ flex: 1 }}
        />
      </Row>
      <LightRows info={info} profile={profile} disabled={disabled} onChange={onChange} />
      <Row label={t("Focus")}>
        <Select
          aria-label={t("Focus")}
          value={profile.focus}
          disabled={disabled}
          onChange={(v) => onChange({ focus: v })}
          options={[
            { value: "map", label: t("Measured across each section") },
            { value: "none", label: t("One Z per slide (its Focus, else the current Z)") },
          ]}
          sx={{ flex: 1 }}
        />
      </Row>
      <SaveTo bytes={bytes} disabled={disabled} />
      {more && (
        <>
          <Row label={t("Overlap")}>
            <Select
              aria-label={t("Overlap")}
              value={String(profile.overlap)}
              disabled={disabled}
              onChange={(v) => onChange({ overlap: Number(v) })}
              options={[0.05, 0.1, 0.15, 0.2].map((v) => ({ value: String(v), label: `${v * 100} %` }))}
              sx={{ flex: 1 }}
            />
          </Row>
          <Check
            label={t("Brightness")}
            checked={profile.shading}
            disabled={disabled}
            onChange={(shading) => onChange({ shading })}
          >
            {t("Even out dark corners with a picture of clear glass; the colours stay natural")}
          </Check>
          <Check
            label={t("Files")}
            checked={profile.stitchedTiff}
            disabled={disabled}
            onChange={(stitchedTiff) => onChange({ stitchedTiff })}
          >
            {t("One stitched OME-TIFF next to the OME-Zarr")}
          </Check>
          <Check
            label={t("Strobed scan")}
            checked={profile.strobed}
            disabled={disabled}
            onChange={(strobed) => onChange({ strobed })}
          >
            {t("The stage does not stop, a flash takes each picture")}
          </Check>
          {profile.strobed && (
            <Box sx={{ display: "flex", alignItems: "center" }}>
              <Note>
                {profile.light
                  ? t("The length of the flash sets the brightness, not the exposure. Calibrate it with the objective of the scan:")
                  : t("Choose a light above: the scan has to flash it.")}
              </Note>
              {profile.light && <StrobeSettingsButton disabled={disabled} />}
            </Box>
          )}
        </>
      )}
      <Note sx={{ mt: 0.5 }}>
        <TextBtn aria-expanded={more} onClick={() => setMore(!more)}>
          {more ? t("Fewer settings") : t("More settings: overlap, brightness, files, strobed scan")}
        </TextBtn>
      </Note>
      <Note sx={{ mt: 0.5 }}>
        {t("Z-stacks, several channels or time series:")}{" "}
        <TextBtn disabled={disabled || !onOpenAcquisition} onClick={onOpenAcquisition}>
          {t("open these areas in Multi-dimensional acquisition")}
        </TextBtn>
      </Note>
    </Section>
  );
};

export default ScanSettings;
