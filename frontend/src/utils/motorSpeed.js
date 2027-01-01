// The boards, the setup and the API count speed in motor steps per second. People read mm/s, as they read
// distances in µm. stepUm: µm of one motor step of the axis (useMotorSteps); a stage that does not
// say it keeps steps/s.
export const toMmPerS = (steps, stepUm) => Number(((steps * stepUm) / 1000).toPrecision(4));
export const toStepsPerS = (mm, stepUm) => Math.max(1, Math.round((mm * 1000) / stepUm));
export const speedUnit = (t, stepUm, per = "s") => 
  stepUm ? `mm/${per}` : per === "s" ? t("steps/s") : t("steps/s²");

/** 20000 → "6.25 mm/s"; per="s²" for an acceleration */
export const speedText = (t, steps, stepUm, per = "s") =>
  `${(stepUm ? toMmPerS(steps, stepUm) : Number(steps)).toLocaleString()} ${speedUnit(t, stepUm, per)}`;
