// The overview camera for the WellPlate app: what the backend says about it
// (getSlideScannerInfo().overviewCamera), taking the tray overview of some or
// all slides, which then shows on the plate map, and lining that overview up
// with the microscope's own pictures. The plate map's "New overview" button
// takes it; the Overview tab calibrates the camera and lines it up.
import { useCallback, useEffect, useState } from "react";
import { useDispatch } from "react-redux";

import apiGetOverviewOverlayData from "../backendapi/apiGetOverviewOverlayData.js";
import {
  apiSlideScannerAlignOverview,
  apiSlideScannerCaptureTray,
  apiSlideScannerGetInfo,
} from "../backendapi/apiSlideScannerController";
import { errorText } from "../components/slidescanner/slideScanner";
import * as overviewRegSlice from "../state/slices/OverviewRegistrationSlice.js";
import { english, useT } from "../i18n";

export const ALL_SLIDES = [1, 2, 3, 4];

/** "slides 1-4", "slides 1, 3", "slide 2". */
export const slideList = (slots, t = english) => {
  const s = [...slots].sort((a, b) => a - b);
  if (s.length === 1) return t("slide {n}", { n: s[0] });
  const run = s.every((n, i) => i === 0 || n === s[i - 1] + 1);
  return t("slides {n}", { n: run && s.length > 2 ? `${s[0]}-${s[s.length - 1]}` : s.join(", ") });
};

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
export const takenMessage = (res, slots = ALL_SLIDES, t = english) => {
  const hidden = Math.round((1 - (res.shown ?? 1)) * 100);
  const what =
    slots.length === ALL_SLIDES.length ? t("Overview") : t("Overview of {slides}", { slides: slideList(slots, t) });
  const seconds = Math.round(res.seconds);
  const taken =
    res.shots === 1
      ? t("{what} taken from 1 stage position in {seconds} s.", { what, seconds })
      : t("{what} taken from {n} stage positions in {seconds} s.", { what, n: res.shots, seconds });
  return {
    severity: hidden > 0 ? "warning" : "success",
    text:
      taken +
      (hidden > 0 ? ` ${t("{n} % of the slides never lie on lit background and stay black.", { n: hidden })}` : ""),
  };
};

const mm = (um) => `${um >= 0 ? "+" : "−"}${(Math.abs(um) / 1000).toFixed(2)} mm`;

/** What lining up reports: {severity, text}. */
export const alignedMessage = (res, t = english) => {
  const off = Math.hypot(res.shiftX, res.shiftY);
  const what = res.reference === "prescan" ? t("prescan") : t("last scan");
  if (off < 100)
    return {
      severity: "success",
      text: t("The overview already lies on the microscope's {what} ({n} µm off).", { what, n: Math.round(off) }),
    };
  return {
    severity: "success",
    text: t("The overview was {n} mm off the microscope's {what} and now lies on it (moved X {x}, Y {y}). New overviews are placed the same way.", {
      n: (off / 1000).toFixed(1), what, x: mm(res.shiftX), y: mm(res.shiftY),
    }),
  };
};

const useOverlayReload = () => {
  const dispatch = useDispatch();
  return useCallback(async () => {
    dispatch(overviewRegSlice.setOverlayData(await apiGetOverviewOverlayData()));
    dispatch(overviewRegSlice.setOverlayEnabled(true));
  }, [dispatch]);
};

/** {busy, take}; take(slots) resolves to {severity, text} and puts the picture on the plate map.
 *  Slides not taken again keep their last picture. */
export const useTakeTrayOverview = () => {
  const t = useT();
  const showOverlay = useOverlayReload();
  const [busy, setBusy] = useState(false);
  const take = useCallback(
    async (slots = ALL_SLIDES) => {
      setBusy(true);
      try {
        const res = await apiSlideScannerCaptureTray(slots);
        await showOverlay();
        return takenMessage(res, slots, t);
      } catch (e) {
        return { severity: "error", text: errorText(e, t("The overview picture failed.")) };
      } finally {
        setBusy(false);
      }
    },
    [showOverlay, t],
  );
  return { busy, take };
};

/** {busy, align}; align() resolves to {severity, text} and shows the moved overview. */
export const useAlignOverview = () => {
  const t = useT();
  const showOverlay = useOverlayReload();
  const [busy, setBusy] = useState(false);
  const align = useCallback(async () => {
    setBusy(true);
    try {
      const res = await apiSlideScannerAlignOverview();
      await showOverlay();
      return alignedMessage(res, t);
    } catch (e) {
      return { severity: "error", text: errorText(e, t("Lining up the overview failed.")) };
    } finally {
      setBusy(false);
    }
  }, [showOverlay, t]);
  return { busy, align };
};
