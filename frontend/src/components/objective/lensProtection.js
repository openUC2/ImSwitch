// src/components/objective/lensProtection.js
// Plain helpers for the lens protection: how the backend's state (getObjectiveGuard) turns
// into what the panels show. No React here.

/** ISO 8578 ring colours, as printed on objective barrels. */
const RINGS = [
  [1.5, "#1c1c1c"],
  [3, "#8d8d8d"],
  [5.5, "#d32f2f"],
  [8, "#ef6c00"],
  [13, "#fbc02d"],
  [32, "#388e3c"],
  [55, "#4fc3f7"],
  [80, "#1a46b8"],
];
export const ringColor = (magnification) =>
  RINGS.find(([upTo]) => Number(magnification) <= upTo)?.[1] || "#f5f5f5";

/** Working distance (mm) a lens of this NA usually has: only for drawings, never for limits. */
export const usualWorkingDistance = (na) => {
  const n = na > 1 ? 1.515 : 1;
  const sine = Math.min((na > 0 ? na : 0.25) / n, 0.97);
  return Math.max(0.15, Math.min(20, 1.6 / Math.tan(Math.asin(sine))));
};

/** Is this lens of the library the kind that sits in the slot? */
export const sameOptics = (lens, choice) =>
  Math.abs(Number(lens?.magnification) - choice.magnification) < 0.5 && Math.abs(Number(lens?.NA) - choice.NA) <= 0.03;

export const towards = (guard) => (guard?.zTowardSample === "negative" ? -1 : 1);

/** µm the lens may still go towards the sample at Z `z`; null without a limit. */
export const distanceLeft = (guard, z) => {
  const value = Number(z);
  if (!guard?.active || !guard.limit || !Number.isFinite(value)) return null;
  return towards(guard) * (guard.limit.z - value);
};

/** "ok" | "near" (less than a fifth of the range left) | "past" */
export const closeness = (guard, z) => {
  const left = distanceLeft(guard, z);
  if (left === null) return "ok";
  if (left < -0.5) return "past";
  const lens = guard.lenses?.find((l) => l.slot === guard.limit.slot);
  return left < Math.max(20, 0.2 * (lens?.allowed || 0)) ? "near" : "ok";
};

/** 412 -> "412 µm", 4120 -> "4.12 mm" */
export const length = (um) => {
  const value = Number(um);
  if (um === null || um === undefined || !Number.isFinite(value)) return "—";
  return Math.abs(value) >= 2000
    ? `${(value / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} mm`
    : `${value.toLocaleString(undefined, { maximumFractionDigits: Math.abs(value) < 10 ? 1 : 0 })} µm`;
};

const MISSING = {
  focus: "the focus position",
  workingDistance: "the working distance",
  margin: "the allowed range",
};

/** One sentence why the protection cannot be switched on; "" when it can. */
export const problemText = (guard, t) => {
  if (!guard) return "";
  if (!guard.supported) return t("The stage of this microscope cannot be protected: its driver does not check moves.");
  const code = guard.problem?.code;
  if (!code) return "";
  if (code === "direction") return t("Set which way Z moves the lens towards the sample (under “More settings”).");
  if (code === "holder") return t("Set the window of the sample holder, or switch “Keep clear of the holder” off.");
  if (code === "noLens") return t("Both lenses are set to “No limit”.");
  if (code === "lenses") {
    return guard.lenses
      .filter((l) => l.missing?.length)
      .map((l) => t("{name}: set {what}.", { name: l.name, what: l.missing.map((m) => t(MISSING[m] || m)).join(` ${t("and")} `) }))
      .join(" ");
  }
  return guard.problem.message;
};
export const MISSING_LABELS = Object.values(MISSING); // for the translation test
