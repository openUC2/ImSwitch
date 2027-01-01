// Another lens is in the beam: the channels of the acquisition get the exposure times and gains of
// this lens (ExperimentSlice, channelsOfLens), and the user is told when that changes something.
import * as objectiveSlice from "../state/slices/ObjectiveSlice.js";
import { setNotification } from "../state/slices/NotificationSlice.js";
import { getLanguage } from "../state/slices/LanguageSlice";
import { translate } from "../i18n";

/** Exposures (ms) the lit channels keep for themselves; [] when they follow the camera. */
export const ownExposures = (parameterValue) => {
  const lit = parameterValue?.illuIntensities || [];
  const exposures = parameterValue?.exposureTimes || [];
  return exposures.filter((e, i) => e != null && (lit[i] ?? 0) > 0);
};

const list = (exposures) => [...new Set(exposures)].join(", ");

/** status: what ObjectiveController.getstatus and sigObjectiveChanged say. */
const changeLens = (status) => (dispatch, getState) => {
  const lens = status.currentObjective;
  if (lens == null) return;
  const exposures = () => list(ownExposures(getState().experimentState?.parameterValue));
  const before = exposures();
  dispatch(objectiveSlice.setCurrentObjective(lens));
  const now = exposures();
  if (now === before) return;
  const t = (text, vars) => translate(getLanguage(getState()), text, vars);
  const last = status.availableObjectiveExposures?.[lens];
  const names = {
    lens: status.availableObjectivesNames?.[lens] || t("slot {n}", { n: lens + 1 }),
    before, now, last,
  };
  let message = t("{lens}: the acquisition channels are back at the exposure set for this lens, {now} ms.", names);
  if (!now) {
    message = last == null
      ? t("{lens}: the acquisition channels now follow the camera's exposure. The {before} ms were set for the other lens.", names)
      : t("{lens}: the acquisition channels now follow the camera, last used with this lens at {last} ms. The {before} ms were set for the other lens.", names);
  }
  dispatch(setNotification({ message, type: "info" }));
};

export default changeLens;
