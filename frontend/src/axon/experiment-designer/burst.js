// A time series with period 0 at one position is one burst: the camera runs free and every frame
// goes into one file (backend: scan_plan.burst_limits).

// {stop: "frames" | "duration" | "manual", frames, seconds}, or null for a normal time series.
// frames is an estimate for "duration" and null for "manual".
export function burstOf(params, timeEnabled, exposureMs) {
  if (!timeEnabled || Number(params.timeLapsePeriod) > 0) return null;
  const stop = params.burstStop || "frames";
  const count = params.numberOfImages || 1;
  if (stop === "manual") return { stop, frames: null, seconds: null };
  if (stop === "duration") {
    const seconds = params.burstDurationS || 10;
    return { stop, frames: Math.round((1000 * seconds) / (exposureMs || 100)), seconds };
  }
  return count > 1 ? { stop, frames: count, seconds: (count * (exposureMs || 100)) / 1000 } : null;
}

// The time settings to send: those of a switched-off Time tab, or the stop condition of a burst
// set before the period was raised, must not act unseen.
export function timeParameters(params, timeEnabled) {
  const burst = burstOf(params, timeEnabled);
  return {
    numberOfImages: timeEnabled ? params.numberOfImages || 1 : 1,
    burstStop: burst ? burst.stop : "frames",
    burstDurationS: params.burstDurationS || 10,
  };
}
