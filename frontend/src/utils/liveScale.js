// How large a pixel of the live view is on the sample.
import { useSelector } from "react-redux";
import { getObjectiveState } from "../state/slices/ObjectiveSlice";
import { getDetectorParameters } from "../state/slices/DetectorParametersSlice";
import { getLiveStreamState } from "../state/slices/LiveStreamSlice";

/**
 * µm per camera pixel, null while unknown. The objective's field of view covers the whole sensor,
 * also when the camera reads out a region of it.
 * @param {{fovX?: number, pixelsize?: number}} objective
 * @param {number[]|undefined} fullShape - [width, height] of the whole sensor, as binned
 * @param {{sensorWidth: number}|null} view - of the live stream; its sensorWidth is the region
 */
export function umPerCameraPixel(objective, fullShape, view) {
  const width = fullShape?.[0] || view?.sensorWidth;
  if (objective?.fovX && width) return objective.fovX / width;
  return objective?.pixelsize || null;
}

export function useUmPerCameraPixel() {
  const objective = useSelector(getObjectiveState);
  const { region } = useSelector(getDetectorParameters) || {};
  const { view } = useSelector(getLiveStreamState);
  return umPerCameraPixel(objective, region?.fullShape, view);
}
