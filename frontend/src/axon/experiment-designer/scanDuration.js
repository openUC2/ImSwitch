// How long a run takes, at the pace the last scan was measured at (getExperimentRuns().pace):
// {moveS: to the next field, imageS: per image with its exposure and saving, exposureMs}.

// A 20x scan with 20 ms on a FRAME: assumed until one was measured on this microscope
export const DEFAULT_PACE = { moveS: 0.18, imageS: 0.29, exposureMs: 20 };
// One autofocus, as the Slide Scanner plans it
export const FOCUS_S = 8;
// One field of a strobed scan, its way included: calculated (20x: 0.05-0.17 s, and the turns), not measured yet
export const STROBED_IMAGE_S = 0.2;

/**
 * Seconds for one round over all fields.
 *
 * exposuresMs: one entry per image of a field and Z plane, null = not known.
 * focusEvery: an autofocus every so many fields, 0 = none.
 * fixedImageS: seconds per image where the hardware keeps the time (performance mode).
 */
export function roundSeconds({ fields, planes, exposuresMs, focusEvery = 0, fixedImageS = null }, pace) {
  const { moveS, imageS, exposureMs } = pace || DEFAULT_PACE;
  const usual = exposureMs ?? DEFAULT_PACE.exposureMs;
  const image = (ms) => fixedImageS ?? Math.max(0, imageS + ((ms ?? usual) - usual) / 1000);
  const field = moveS + planes * exposuresMs.reduce((sum, ms) => sum + image(ms), 0);
  return fields * field + (focusEvery > 0 ? Math.ceil(fields / focusEvery) * FOCUS_S : 0);
}
