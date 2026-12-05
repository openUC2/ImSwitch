// Travel limits of the first positioner (user frame, µm) and the last move the
// backend refused (sigStageLimit). WebSocketHandler fires STAGE_LIMIT_EVENT.
import { useEffect, useState } from "react";
import apiPositionerControllerGetStageTravelLimits from "../backendapi/apiPositionerControllerGetStageTravelLimits";
import apiPositionerControllerGetStageMotionLock from "../backendapi/apiPositionerControllerGetStageMotionLock";

export const STAGE_LIMIT_EVENT = "uc2:stage-limit";

const UNLOCKED = { locked: false, reasons: [] };

// Whether the backend refuses manual stage moves because a run drives the stage
// (experiment, job, prescan, calibration ...), polled every `periodMs`.
export function useStageMotionLock(periodMs = 2000) {
  const [lock, setLock] = useState(UNLOCKED);
  useEffect(() => {
    let cancelled = false;
    const load = () =>
      apiPositionerControllerGetStageMotionLock()
        .then((next) => {
          if (cancelled || !next) return;
          const reasons = next.reasons || [];
          setLock((prev) =>
            prev.locked === !!next.locked && prev.reasons.join() === reasons.join()
              ? prev
              : { locked: !!next.locked, reasons },
          );
        })
        .catch(() => {}); // older backend or no positioner: nothing to show
    load();
    const timer = setInterval(load, periodMs);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [periodMs]);
  return lock;
}

export default function useTravelLimits() {
  const [limits, setLimits] = useState({}); // { X: { min, max, enabled }, ... }
  const [refusal, setRefusal] = useState(null); // { message, at }

  useEffect(() => {
    let cancelled = false;
    const load = () =>
      apiPositionerControllerGetStageTravelLimits()
        .then((all) => !cancelled && setLimits(Object.values(all || {})[0] || {}))
        .catch(() => {});
    load();
    const timer = setInterval(load, 30000); // limits change on calibration / motor settings
    const onLimit = (e) => {
      setRefusal({ message: e.detail?.message || "Move refused", at: Date.now() });
      load();
    };
    window.addEventListener(STAGE_LIMIT_EVENT, onLimit);
    return () => {
      cancelled = true;
      clearInterval(timer);
      window.removeEventListener(STAGE_LIMIT_EVENT, onLimit);
    };
  }, []);

  return { limits, refusal };
}
