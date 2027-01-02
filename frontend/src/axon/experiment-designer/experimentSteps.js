// What the steps of the bar say, made from the settings themselves: right also while another step
// is open. And what a step that is switched off keeps out of a run.
import { isScanned } from "../CoordinateCalculator";
import { DIMENSIONS, Z_FOCUS_MODES } from "../../state/slices/ExperimentUISlice";
import { burstOf } from "./burst";

const list = (value) => (Array.isArray(value) ? value : []);

/** The lights in the order of their settings, as {name, images}: a DPC pattern takes four images. */
export const channelsOf = (parameterRange) => [
  ...list(parameterRange?.illuSources).map((name) => ({ name, images: 1 })),
  ...list(parameterRange?.syntheticChannels).map((s) => ({ name: s.name, images: s.kind === "dpc" ? 4 : 1, pattern: true })),
];

/** Does the stage controller run this scan alone? With a pattern of the LED matrix it cannot, and
 * it can flash one light only. */
export const isFastScan = (params, parameterRange) => {
  const on = channelsOf(parameterRange).filter((_, i) => list(params.channelEnabledForExperiment)[i]);
  return Boolean(params.performanceMode) && !on.some((c) => c.pattern) && (!params.performanceStrobe || on.length === 1);
};

/** Is this step part of the run? The focus map has a switch of its own, kept over a reload. */
export const isStepOn = (dimension, experimentUI, focusMapConfig) =>
  dimension === DIMENSIONS.FOCUS_MAP
    ? Boolean(focusMapConfig?.enabled)
    : experimentUI.dimensions[dimension]?.enabled ?? false;

/** Z planes of the stack as it is set: the picked slices, else range / step. */
export const zPlanesOf = (params) =>
  params.zStackMode === "individual" && list(params.zStackOffsets).length
    ? params.zStackOffsets.length
    : Math.max(1, Math.ceil((params.zStackMax - params.zStackMin) / (params.zStackStepSize || 1)) + 1);

/** The Z settings to send: a stack or an autofocus must not act while its step is off. */
export const zParameters = (params, on) => ({
  zStack: Boolean(on && params.zStack),
  autoFocus: Boolean(on && params.autoFocus),
});

/** The formats the images are saved in. */
export const imageFormats = (params, t) =>
  [
    params.ome_write_zarr && "OME-Zarr",
    (params.ome_write_stitched_tiff || params.ome_write_tiff) && "OME-TIFF",   // one file, two flags
    params.ome_write_individual_tiffs && t("Individual TIFFs"),
    params.ome_write_ashlar_stitch && params.ome_write_individual_tiffs && "Ashlar",
  ].filter(Boolean);

const positions = (pointList, t) => {
  const pointCount = pointList.length;
  const checkedCount = pointList.filter(isScanned).length;
  if (pointCount === 0) return t("only the current place");
  if (checkedCount < pointCount) return t("{checkedCount} of {pointCount} positions", { checkedCount, pointCount });
  return pointCount === 1 ? t("1 position") : t("{n} positions", { n: pointCount });
};

const channels = (parameterRange, params, t) => {
  const on = channelsOf(parameterRange).filter((_, i) => list(params.channelEnabledForExperiment)[i]);
  if (on.length === 0) return t("No channels selected");
  return on.length <= 2 ? on.map((c) => c.name).join(", ") : t("{n} channels", { n: on.length });
};

const zFocus = (mode, params, t) => {
  const planes = { zStackSteps: zPlanesOf(params) };
  if (mode === Z_FOCUS_MODES.AUTOFOCUS) {
    return params.autoFocusMode === "hardware" ? t("Autofocus (HW)") : t("Autofocus (SW)");
  }
  if (mode === Z_FOCUS_MODES.Z_STACK) return t("Z-Stack ({zStackSteps} planes)", planes);
  if (mode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS) return t("Z-Stack + AF ({zStackSteps} planes)", planes);
  return t("Single Z");
};

const focusMap = ({ config, results }, t) => {
  const maps = Object.values(results || {});
  return maps.length
    ? t("{readyCount}/{groupCount} groups mapped ({method})", {
        readyCount: maps.filter((r) => r.status === "ready").length,
        groupCount: maps.length,
        method: config.method,
      })
    : t("{rows}×{cols} grid, {method}", { rows: config.rows, cols: config.cols, method: config.method });
};

const time = (params, t) => {
  const count = params.numberOfImages || 1;
  const burst = burstOf(params, true);
  if (burst) {
    const until = { frames: t("{n} frames", { n: count }), duration: `${burst.seconds} s`, manual: t("until stopped") };
    return `${t("Max speed")} · ${until[burst.stop]}`;
  }
  return count <= 1
    ? t("Single timepoint")
    : t("Period {interval}s · {count} timepoints", { interval: params.timeLapsePeriod || 0, count });
};

/** The line under each step. */
export function stepSummaries({ experiment, experimentUI, parameterRange, objective, focusMap: map }, t) {
  const params = experiment.parameterValue;
  const formats = imageFormats(params, t);
  return {
    [DIMENSIONS.POSITIONS]: positions(list(experiment.pointList), t),
    [DIMENSIONS.CHANNELS]: channels(parameterRange, params, t),
    [DIMENSIONS.OBJECTIVE]:
      objective.objectivName || (objective.magnification ? `${objective.magnification}x` : ""),
    [DIMENSIONS.Z_FOCUS]: zFocus(experimentUI.dimensions[DIMENSIONS.Z_FOCUS]?.mode, params, t),
    [DIMENSIONS.FOCUS_MAP]: focusMap(map, t),
    [DIMENSIONS.TIME]: time(params, t),
    [DIMENSIONS.TILING]: t("X/Y Overlap {overlapPercent}%", {
      overlapPercent: Math.round((params.overlapWidth || 0) * 100),
    }),
    [DIMENSIONS.OUTPUT]: formats.join(", "),
  };
}
