import { useEffect, useState } from "react";
import apiPositionerControllerGetPositions from "../backendapi/apiPositionerControllerGetPositions";

const ORDER = ["X", "Y", "Z", "A"];

/**
 * {name, axes} of the first stage: its name and which of X, Y, Z and A it has. A joins only
 * once the backend listed it: a MiniFrame has no A axis, and controls for it confuse.
 */
export default function useStageAxes() {
  const [stage, setStage] = useState({ name: "", axes: ["X", "Y", "Z"] });
  useEffect(() => {
    let live = true;
    Promise.resolve(apiPositionerControllerGetPositions())
      .then((all) => {
        const [name, position] = Object.entries(all || {})[0] || [];
        if (live && name) setStage({ name, axes: ORDER.filter((axis) => axis in position) });
      })
      .catch(() => {}); // not connected: the default stays
    return () => {
      live = false;
    };
  }, []);
  return stage;
}
