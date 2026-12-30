// src/backendapi/apiObjectiveGuard.js
// The lens protection endpoints of the ObjectiveController: how far each objective may go
// towards the sample. Grouped in one module since only the protection panel uses them. Every
// setter answers with the new state, the same object as apiGetObjectiveGuard.
import createAxiosInstance from "./createAxiosInstance";

const get = async (path, params) =>
  (await createAxiosInstance().get(`/ObjectiveController/${path}`, { params })).data;

const post = async (path, body = null, params = undefined) =>
  (await createAxiosInstance().post(`/ObjectiveController/${path}`, body, { params })).data;

export const apiGetObjectiveGuard = () => get("getObjectiveGuard");
export const apiGetObjectiveLibrary = () => get("getObjectiveLibrary");
// one picture of the observation camera: [{tag, slot (null: not known), lens (null: not in the library)}]
export const apiReadLensTags = () => post("readLensTags");
export const apiGetObjectiveGuardMap = (params) => get("getObjectiveGuardMap", params);

export const apiSetObjectiveGuardEnabled = (enabled) =>
  post("setObjectiveGuardEnabled", null, { enabled });
// {turretClearanceUm, zTowardSample, holder: {...}}: only what changes
export const apiSetObjectiveGuardSettings = (settings) => post("setObjectiveGuardSettings", settings);
// glassUm: glass between lens and sample, null = not known
export const apiAddObjectiveGuardPoint = (glassUm) => post("addObjectiveGuardPoint", { glassUm });
export const apiClearObjectiveGuardSurface = () => post("clearObjectiveGuardSurface");
// edge: xMin | xMax | yMin | yMax | centre
export const apiTeachHolderEdge = (edge) => post("teachHolderEdge", null, { edge });
export const apiSetHolderModel = (model) => post("setHolderModel", model);
export const apiClearHolderModel = () => post("clearHolderModel");
export const apiRetractObjective = () => post("retractObjective");
// the lens in the beam and its stored focus, by up to 100 µm either way; the Z limit goes along
export const apiStepStoredFocus = (distance) => post("stepStoredFocus", null, { distance });

/** The reason a request was refused: the backend's own sentence where it gave one. */
export const refusalText = (e) => {
  const detail = e?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  return detail?.message || e?.message || String(e);
};
