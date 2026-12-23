import * as experimentStateSlice from "../state/slices/ExperimentStateSlice.js";
import * as positionSlice from "../state/slices/PositionSlice.js";

/**
 * Passes the values a running scan sends all the time on to the store: the first
 * at once, then at most one update every ``intervalMs``.
 *
 * A field of a scan brings about twenty messages (steps, positions, a tile).
 * Each used to be dispatched by itself and re-rendered the page, which at two
 * fields a second fell behind the scan and lost the connection. Of a position or
 * a step only the newest value matters; tiles are collected.
 */
export default function createLiveUpdates(dispatch, intervalMs = 100) {
  let position = null;
  let step = null;
  let tiles = [];
  let picture = null;
  let timer = null;
  let last = -Infinity;

  const flush = () => {
    clearTimeout(timer);
    timer = null;
    last = Date.now();
    const now = { position, step, tiles, picture };
    position = step = picture = null;
    tiles = [];
    // several dispatches in one task are one React render
    if (now.position) dispatch(positionSlice.setPosition(now.position));
    if (now.step) dispatch(experimentStateSlice.setWorkflow(now.step));
    if (now.tiles.length) dispatch(experimentStateSlice.addScannedTiles(now.tiles));
    if (now.picture) dispatch(experimentStateSlice.setScanPicture(now.picture));
  };
  const schedule = () => {
    if (timer) return;
    const wait = last + intervalMs - Date.now();
    if (wait <= 0) flush();
    else timer = setTimeout(flush, wait);
  };

  return {
    /** {x, y, z, a, extra}; axes left out keep their value */
    position(update) {
      const extra = { ...position?.extra, ...update.extra };
      position = { ...position, ...update };
      if (Object.keys(extra).length) position.extra = extra;
      schedule();
    },
    /** the payload of sigExperimentWorkflowUpdate; only some steps know the total */
    step({ status, step_id: stepId, name: stepName, total_step_number: totalSteps } = {}) {
      const known = Object.entries({ status, stepId, stepName, totalSteps }).filter(
        ([, v]) => v !== undefined && v !== null,
      );
      step = { ...step, ...Object.fromEntries(known) };
      schedule();
    },
    /** {x, y, w, h (stage µm), run} */
    tile(tile) {
      tiles.push(tile);
      schedule();
    },
    /** {rev, bbox}: the newest one is the picture */
    picture(info) {
      picture = info || {};
      schedule();
    },
    stop() {
      clearTimeout(timer);
      timer = null;
    },
  };
}
