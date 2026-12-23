// The welcome guide says which of its steps is on screen (null: none), so that the view behind
// it can show what the step points at.
import { useEffect, useState } from "react";

const EVENT = "imswitch:tourStep";

/** @param {?string} id - the step's id in constants/onboardingTour.js */
export const showTourStep = (id) => window.dispatchEvent(new CustomEvent(EVENT, { detail: id }));

/** Whether the guide shows step ``id`` now. */
export const useTourStep = (id) => {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const onStep = (e) => setShown(e.detail === id);
    window.addEventListener(EVENT, onStep);
    return () => window.removeEventListener(EVENT, onStep);
  }, [id]);
  return shown;
};
