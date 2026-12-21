// The overview camera for the WellPlate app: what the backend says about it
// (getSlideScannerInfo().overviewCamera) and taking the tray overview of slides
// 1-4, which then shows on the plate map. The plate map's "New overview" button
// takes it; the Overview tab calibrates the camera.
import { useCallback, useEffect, useState } from "react";
import { useDispatch } from "react-redux";

import apiGetOverviewOverlayData from "../backendapi/apiGetOverviewOverlayData.js";
import { apiSlideScannerCaptureTray, apiSlideScannerGetInfo } from "../backendapi/apiSlideScannerController";
import { errorText } from "../components/slidescanner/slideScanner";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";

export const ALL_SLIDES = [1, 2, 3, 4];

/** {camera, reload}; camera: null without a slide scanner in the setup, else
 *  {name, calibrated, anchored, lightChanged, problems, size, z, timestamp, rmsUm, ...}. */
export const useOverviewCamera = () => {
  const [camera, setCamera] = useState(null);
  const reload = useCallback(
    () =>
      apiSlideScannerGetInfo()
        .then((info) => {
          const cam = info?.overviewCamera || {};
          setCamera(cam);
          return cam;
        })
        .catch(() => {
          setCamera(null); // no slide scanner in this setup
          return null;
        }),
    [],
  );
  useEffect(() => {
    reload();
  }, [reload]);
  return { camera, reload };
};

/** What a finished tray overview reports: {severity, text}. */
export const takenMessage = (res) => {
  const hidden = Math.round((1 - (res.shown ?? 1)) * 100);
  return {
    severity: hidden > 0 ? "warning" : "success",
    text:
      `Overview taken from ${res.shots} stage position${res.shots === 1 ? "" : "s"} in ${Math.round(res.seconds)} s.` +
      (hidden > 0 ? ` ${hidden} % of the slides never lie on lit background and stay black.` : ""),
  };
};

/** {busy, take}; take() resolves to {severity, text} and puts the picture on the plate map. */
export const useTakeTrayOverview = () => {
  const dispatch = useDispatch();
  const [busy, setBusy] = useState(false);
  const take = useCallback(async () => {
    setBusy(true);
    try {
      const res = await apiSlideScannerCaptureTray(ALL_SLIDES);
      dispatch(overviewRegSlice.setOverlayData(await apiGetOverviewOverlayData()));
      dispatch(overviewRegSlice.setOverlayEnabled(true));
      return takenMessage(res);
    } catch (e) {
      return { severity: "error", text: errorText(e, "The overview picture failed.") };
    } finally {
      setBusy(false);
    }
  }, [dispatch]);
  return { busy, take };
};
