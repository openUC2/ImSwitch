// The smallest move of each stage axis: one step of its motor, often a fraction of a µm.
// Step selectors offer it as MOTOR_STEP, since it differs from axis to axis.
import { useCallback, useEffect, useState } from "react";
import createAxiosInstance from "../backendapi/createAxiosInstance";

export const MOTOR_STEP = "motor";

export const apiPositionerMotorSteps = async () =>
  (await createAxiosInstance().get("/PositionerController/getPositionerMotorSteps")).data;

/** 0.3125 → "0.31", 12 → "12" */
export const formatUm = (v) => String(v >= 10 ? Math.round(v) : Number(v.toPrecision(2)));

export default function useMotorSteps() {
  const [motorSteps, setMotorSteps] = useState({}); // {X: µm, ...} of the first positioner
  useEffect(() => {
    let left = false;
    Promise.resolve(apiPositionerMotorSteps())
      .then((all) => !left && setMotorSteps(Object.values(all || {})[0] || {}))
      .catch(() => {}); // older backend or no stage: 1 µm stays the smallest step
    return () => { left = true; };
  }, []);

  /** µm of a choice: a number, or MOTOR_STEP */
  const stepOf = useCallback(
    (axis, choice) => (choice === MOTOR_STEP ? motorSteps[axis] || 1 : choice),
    [motorSteps],
  );
  /** [{value, label}]: one motor step of the axis, then the larger ones of `sizes` (µm) */
  const choicesFor = useCallback(
    (axis, sizes) => {
      const smallest = motorSteps[axis];
      const larger = sizes.filter((v) => !smallest || v > 1.5 * smallest);
      return [
        ...(smallest ? [{ value: MOTOR_STEP, label: formatUm(smallest) }] : []),
        ...larger.map((value) => ({ value, label: String(value) })),
      ];
    },
    [motorSteps],
  );
  return { motorSteps, stepOf, choicesFor };
}
