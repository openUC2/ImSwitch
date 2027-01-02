// src/components/objective/useObjectiveGuard.js
// State of the lens protection (ObjectiveSlice.guard). The backend sends it on every change
// (sigObjectiveGuardChanged, WebSocketHandler); this hook loads it, reloads it now and then,
// and follows the stage where the limit differs from place to place.
import { useCallback, useEffect, useRef } from "react";
import { useDispatch, useSelector, useStore } from "react-redux";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice.js";
import * as positionSlice from "../../state/slices/PositionSlice.js";
import { setNotification } from "../../state/slices/NotificationSlice.js";
import { apiGetObjectiveGuard, refusalText } from "../../backendapi/apiObjectiveGuard.js";

const MOVED_UM = 300; // XY change after which the limit is asked for again

export default function useObjectiveGuard(periodMs = 10000) {
  const dispatch = useDispatch();
  const store = useStore();
  const guard = useSelector(objectiveSlice.getObjectiveState).guard || null;
  const position = useSelector(positionSlice.getPositionState);
  const alive = useRef(true);
  const askedAt = useRef({ x: null, y: null });

  const refresh = useCallback(() => {
    const before = positionSlice.getPositionState(store.getState());
    return apiGetObjectiveGuard()
      .then((state) => {
        if (!alive.current || !state) return;
        // The socket only sends positions while something moves. Until then the page would count
        // from Z 0 and promise room the lens does not have.
        const now = positionSlice.getPositionState(store.getState());
        const unmoved = ["x", "y", "z"].every((ax) => now[ax] === before[ax]);
        if (state.position && unmoved) dispatch(positionSlice.setPosition(state.position));
        dispatch(objectiveSlice.setGuard(state));
      })
      .catch((e) => {
        // a backend without lens protection (also after going back to an older one)
        if (alive.current && e?.response?.status === 404) dispatch(objectiveSlice.setGuard(null));
      });
  }, [dispatch, store]);

  useEffect(() => {
    alive.current = true;
    refresh();
    const timer = setInterval(refresh, periodMs); // the sample or the travel limits may change unasked
    return () => {
      alive.current = false;
      clearInterval(timer);
    };
  }, [refresh, periodMs]);

  // tilt or holder: the limit belongs to a place
  const follows = Boolean(guard?.active && guard.flat === false);
  const { x, y } = position;
  useEffect(() => {
    if (!follows) return undefined;
    const last = askedAt.current;
    if (last.x !== null && Math.abs(x - last.x) < MOVED_UM && Math.abs(y - last.y) < MOVED_UM) return undefined;
    const timer = setTimeout(() => {
      askedAt.current = { x, y };
      refresh();
    }, 250);
    return () => clearTimeout(timer);
  }, [follows, x, y, refresh]);

  /** Run a setter of apiObjectiveGuard and take over the state it answers with. */
  const change = useCallback(
    async (request, message) => {
      try {
        const state = await request;
        if (state?.lenses) dispatch(objectiveSlice.setGuard(state));
        else await refresh();
        if (message) dispatch(setNotification({ message, type: "success" }));
        return true;
      } catch (e) {
        dispatch(setNotification({ message: refusalText(e), type: "error" }));
        refresh();
        return false;
      }
    },
    [dispatch, refresh],
  );

  return { guard, z: position.z, position, refresh, change };
}
