/**
 * Autofocus at one place of the plate: drive there, wait for the stage, focus.
 *
 * Returns the Z in focus (µm). Throws an Error with a sentence for the user when
 * there is none to trust: the Z the stage then stands at is only where the
 * search ended, and would tilt a focus map it is stored in.
 */
import apiPositionerControllerMovePositionerXYZ from "../../backendapi/apiPositionerControllerMovePositionerXYZ";
import apiPositionerControllerGetPositions from "../../backendapi/apiPositionerControllerGetPositions";
import apiAutofocusControllerDoAutofocusBackground, {
  waitForAutofocusComplete,
} from "../../backendapi/apiAutofocusControllerDoAutofocusBackground";

/** Z of a getPositions answer: {Z} or {<stage name>: {X, Y, Z}}. */
export const extractZFromPositions = (positions) => {
  if (!positions) return null;
  if (positions.Z !== undefined) return positions.Z;
  const stage = Object.values(positions).find(
    (p) => p && typeof p === "object" && p.Z !== undefined,
  );
  return stage ? stage.Z : null;
};

/** What a failed request or measurement says, as one readable sentence. */
export const reasonOf = (err) => {
  const detail = err?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    // the server refused a value: [{loc: ["query", "resolutionz"], msg: "..."}]
    return detail
      .map((d) => [d?.loc?.[d.loc.length - 1], d?.msg].filter(Boolean).join(": "))
      .join("; ");
  }
  return err?.message || String(err);
};

/** Why the last search found no focus to trust, or null when it did. */
export const autofocusProblem = (status) => {
  if (status?.state === "aborted") return "Autofocus was stopped.";
  const quality = status?.lastQuality;
  if (status?.state === "error") return "Autofocus failed: no picture could be judged.";
  if (quality && quality.is_valid === false) {
    if (quality.peak_at_edge && !quality.flat) {
      return "No focus within the search range: it lies above or below. Focus by hand nearby first, or widen the autofocus range.";
    }
    return "No focus found: nothing sharp to see here (bare glass, or no light?).";
  }
  return null;
};

export default async function measureFocusAt(pt, parameterValue = {}) {
  // blocking: the search must not start while the stage still travels
  await apiPositionerControllerMovePositionerXYZ({
    x: pt.x, y: pt.y, isAbsolute: true, isBlocking: true, speed: 15000,
  });
  const started = await apiAutofocusControllerDoAutofocusBackground({
    // the setting is ± around the current Z, as a run uses it; rangez is the full width
    rangez: 2 * (parameterValue.autoFocusRange ?? 100),
    resolutionz: parameterValue.autoFocusResolution ?? 10,
    nCropsize: parameterValue.autoFocusCropsize ?? 2048,
    focusAlgorithm: parameterValue.autoFocusAlgorithm || "LAPE",
    tSettle: parameterValue.autoFocusSettleTime ?? 0.1,
    static_offset: parameterValue.autoFocusStaticOffset ?? 0,
    twoStage: parameterValue.autoFocusTwoStage ?? false,
  });
  if (started?.status === "error") throw new Error(started.message || "Autofocus did not start.");

  const status = await waitForAutofocusComplete(500, 120000);
  const problem = autofocusProblem(status);
  if (problem) throw new Error(problem);

  const z = status?.currentZ ?? extractZFromPositions(await apiPositionerControllerGetPositions());
  if (z == null) throw new Error("The stage did not report its Z.");
  return z;
}
