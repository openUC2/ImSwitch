const STORAGE_KEY = "imswitch.objectiveIlluminationPresets.v1";

const readStoredPresets = () => {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch (_e) {
    return {};
  }
};

const writeStoredPresets = (presets) => {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(presets || {}));
  } catch (_e) {
    /* quota or disabled storage — ignore */
  }
};

// Only lights that are on: one that is off says nothing about what this lens needs.
const snapshotLaserState = (laserState) => {
  const lasers = laserState?.lasers || {};
  return Object.entries(lasers).reduce(
    (accumulator, [laserName, laserData]) => {
      if (laserName && laserData?.enabled && laserData.power > 0) {
        accumulator[laserName] = { power: laserData.power };
      }
      return accumulator;
    },
    {},
  );
};

const fetchDetectorState = async ({ hostIP, hostPort }) => {
  try {
    const response = await fetch(
      `${hostIP}:${hostPort}/imswitch/api/SettingsController/getDetectorParameters`,
    );
    if (!response.ok) {
      return { exposure: null, gain: null };
    }

    const data = await response.json();
    return {
      exposure: data?.exposure ?? null,
      gain: data?.gain ?? null,
    };
  } catch (_e) {
    return { exposure: null, gain: null };
  }
};

export const rememberObjectiveIllumination = async ({
  objectiveSlot,
  laserState,
  hostIP,
  hostPort,
}) => {
  if (objectiveSlot === null || objectiveSlot === undefined) return;

  const lasers = snapshotLaserState(laserState);
  const detector = await fetchDetectorState({ hostIP, hostPort });
  if (
    Object.keys(lasers).length === 0 &&
    detector.exposure == null &&
    detector.gain == null
  ) {
    return;
  }

  const presets = readStoredPresets();
  presets[String(objectiveSlot)] = {
    objectiveSlot,
    savedAt: new Date().toISOString(),
    lasers: { ...presets[String(objectiveSlot)]?.lasers, ...lasers },
    detector,
  };
  writeStoredPresets(presets);
};

export const restoreObjectiveIllumination = async ({
  objectiveSlot,
  hostIP,
  hostPort,
  dispatch,
  laserSlice,
  detectorParametersSlice,
}) => {
  if (objectiveSlot === null || objectiveSlot === undefined) {
    return { restored: false, errors: [] };
  }

  const presets = readStoredPresets();
  const preset = presets[String(objectiveSlot)];
  if (!preset?.lasers || typeof preset.lasers !== "object") {
    return { restored: false, errors: [] };
  }

  const errors = [];

  const detector = preset.detector || {};
  if (detector.exposure !== null && detector.exposure !== undefined) {
    try {
      const response = await fetch(
        `${hostIP}:${hostPort}/imswitch/api/SettingsController/setDetectorExposureTime?exposureTime=${detector.exposure}`,
      );
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      if (detectorParametersSlice?.updateParameter) {
        dispatch(
          detectorParametersSlice.updateParameter({
            key: "exposure",
            value: Number(detector.exposure),
          }),
        );
      }
    } catch (error) {
      errors.push(`detector exposure: ${error.message || error}`);
    }
  }

  if (detector.gain !== null && detector.gain !== undefined) {
    try {
      const response = await fetch(
        `${hostIP}:${hostPort}/imswitch/api/SettingsController/setDetectorGain?gain=${detector.gain}`,
      );
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      if (detectorParametersSlice?.updateParameter) {
        dispatch(
          detectorParametersSlice.updateParameter({
            key: "gain",
            value: Number(detector.gain),
          }),
        );
      }
    } catch (error) {
      errors.push(`detector gain: ${error.message || error}`);
    }
  }

  // A preset lives in the browser: it may name lights of another setup, which
  // the backend refuses (500s on every objective switch). Only this setup's.
  let present = null;
  try {
    const response = await fetch(`${hostIP}:${hostPort}/imswitch/api/LaserController/getLaserNames`);
    if (response.ok) present = await response.json();
  } catch (_e) {
    present = null;
  }

  for (const [laserName, laserData] of Object.entries(preset.lasers)) {
    if (!laserName || !laserData) continue;
    if (Array.isArray(present) && !present.includes(laserName)) continue;

    const encodedLaserName = encodeURIComponent(laserName);
    const { power } = laserData;

    if (power > 0) { // presets of older versions have a 0 where the light was not in use
      try {
        const response = await fetch(
          `${hostIP}:${hostPort}/imswitch/api/LaserController/setLaserValue?laserName=${encodedLaserName}&value=${power}`,
        );
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        dispatch(laserSlice.setLaserPower({ laserName, power: Number(power) }));
      } catch (error) {
        errors.push(`laser ${laserName} power: ${error.message || error}`);
      }
    }

    // Do not restore the laser enabled/disabled state when switching objectives.
    // The user controls whether lights are on or off; only the power level is
    // objective-specific and should be restored from the preset.
  }

  return { restored: true, errors };
};
