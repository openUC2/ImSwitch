// Autofocus search that fits the objective in place. The step follows its depth
// of field, wave optics λ/NA² plus the share of a camera pixel e/(M·NA), the
// range a dozen steps either side: about 25 planes at any magnification. A 4x
// needs tens of µm per plane and a few hundred µm of range, a 20x/0.75 half a µm
// and ±10 µm; one setting for both is too slow for the one or misses the other.

import { english } from "../i18n";

const NICE_STEPS = [0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100];
const LAMBDA_UM = 0.55; // green, transmitted light
const CAMERA_PIXEL_UM = 2.4; // IMX178 (FRAME)

/** {dof, step, range} in µm for {magnification, NA}, or null when either is unknown. */
export const autofocusForObjective = ({ magnification, NA } = {}) => {
  if (!(magnification > 0) || !(NA > 0)) return null;
  const dof = LAMBDA_UM / (NA * NA) + CAMERA_PIXEL_UM / (magnification * NA);
  const step = NICE_STEPS.filter((s) => s <= dof / 2).pop() || NICE_STEPS[0];
  return { dof, step, range: Math.max(10, 12 * step) };
};

/** "Set by the objective (4x/0.10: depth of field 61 µm): ±360 µm in 30 µm steps." */
export const autofocusHint = (objective, suggestion, t = english) =>
  suggestion
    ? t("{objective}: depth of field {dof} µm, so ±{range} µm in {step} µm steps.", {
        objective: `${objective.magnification}x/${Number(objective.NA).toFixed(2)}`,
        dof: suggestion.dof < 10 ? suggestion.dof.toFixed(1) : Math.round(suggestion.dof),
        range: suggestion.range,
        step: suggestion.step,
      })
    : "";
