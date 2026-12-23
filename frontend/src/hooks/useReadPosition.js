import { useCallback } from "react";
import { useStore } from "react-redux";
import { getPositionState } from "../state/slices/PositionSlice";

/**
 * The stage position when it is needed (a button that stores it), without
 * drawing the component again on every move of the stage. Components that show
 * the position subscribe to it with useSelector instead.
 *
 *   const readPosition = useReadPosition();
 *   ... onClick={() => save(readPosition().x)}
 */
export default function useReadPosition() {
  const store = useStore();
  return useCallback(() => getPositionState(store.getState()) || {}, [store]);
}
