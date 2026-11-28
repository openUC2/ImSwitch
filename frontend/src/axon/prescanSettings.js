// What a prescan needs beyond the selected area: the objective it sweeps with
// (by default the one with the lowest magnification), that objective's field
// of view for the line spacing, and the light the scan will use.

const slotCount = (objectiveState) =>
  Math.max(
    (objectiveState?.availableObjectiveMagnifications || []).length,
    (objectiveState?.availableObjectivesNames || []).length,
  );

/** Configured turret slots as {slot, label, magnification}. */
export function objectiveChoices(objectiveState) {
  const names = objectiveState?.availableObjectivesNames || [];
  const mags = objectiveState?.availableObjectiveMagnifications || [];
  const configured = objectiveState?.slotConfigured || [];
  const choices = [];
  for (let slot = 0; slot < slotCount(objectiveState); slot += 1) {
    if (configured[slot] === false) continue;
    const mag = Number(mags[slot]) || 0;
    const name = names[slot] && names[slot] !== "No Name" ? names[slot] : "";
    const magLabel = mag > 0 ? `${mag}x` : "";
    const named = name && magLabel && name.toLowerCase().includes(magLabel) ? name : "";
    const label = named || [magLabel, name].filter(Boolean).join(" ") || `Slot ${slot + 1}`;
    choices.push({ slot, label, magnification: mag });
  }
  return choices;
}

/** The configured slot with the lowest magnification (null when none is known). */
export function lowestMagnificationSlot(objectiveState) {
  const known = objectiveChoices(objectiveState).filter((c) => c.magnification > 0);
  if (!known.length) return null;
  return known.reduce((a, b) => (b.magnification < a.magnification ? b : a)).slot;
}

/**
 * Field of view (µm) of ``slot``, from the current objective's by the ratio of
 * pixel sizes (or magnifications). The prescan spaced its lines by the current
 * objective's field: a 4x prescan started from the 20x swept 4.5 times as many
 * lines as needed (FRAME, 2026-11-28).
 */
export function slotFieldOfView(objectiveState, slot) {
  const fovX = Number(objectiveState?.fovX) || 0;
  const fovY = Number(objectiveState?.fovY) || 0;
  const current = objectiveState?.currentObjective;
  if (slot == null || current == null || slot === current) return { fovX, fovY };
  const px = objectiveState?.availableObjectivePixelSizes || [];
  const mags = objectiveState?.availableObjectiveMagnifications || [];
  let ratio = 0;
  if (px[slot] > 0 && px[current] > 0) ratio = px[slot] / px[current];
  else if (mags[slot] > 0 && mags[current] > 0) ratio = mags[current] / mags[slot];
  return ratio > 0 ? { fovX: fovX * ratio, fovY: fovY * ratio } : { fovX, fovY };
}

/**
 * The run's first lit conventional channel as {illumination, intensity}, or {}
 * when no channel is on (the prescan then leaves the lights as they are).
 * ``sources`` are the conventional light names the channel lists index into.
 */
export function prescanLight(parameterValue, sources) {
  const names = Array.isArray(sources) ? sources : [];
  const intensities = Array.isArray(parameterValue?.illuIntensities)
    ? parameterValue.illuIntensities
    : [];
  const enabled = Array.isArray(parameterValue?.channelEnabledForExperiment)
    ? parameterValue.channelEnabledForExperiment
    : [];
  for (let i = 0; i < names.length; i += 1) {
    const value = Number(intensities[i]) || 0;
    if (enabled[i] === true && value > 0) return { illumination: names[i], intensity: value };
  }
  return {};
}
