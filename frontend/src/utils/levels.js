// Histogram and display levels of raw camera data. Looks at 200 000 pixels at most, so it costs
// about a millisecond whatever the camera. model/live_levels.py does the same for JPEG.
const SAMPLES = 200000;
export const BINS = 256;
// The share of the pixels below the darkest and the brightest level of "Auto"
export const AUTO_LOW = 0.005;
export const AUTO_HIGH = 0.9995;

const tally = new Uint32Array(65536);

const valueBelow = (share, total) => {
  let seen = 0;
  for (let v = 0; v < tally.length; v++) {
    seen += tally[v];
    if (seen >= share * total) return v;
  }
  return tally.length - 1;
};

/** {counts: [256], from, to, top, auto: [low, high]} of 8- or 16-bit data, in camera counts.
 *  It spans the values that are there and `window` ([low, high]), not the range of the camera. */
export function histogramOf(data, window = null) {
  if (!data?.length) return null;
  tally.fill(0);
  // odd, so that it does not walk down a single column of an image of even width
  const step = Math.max(1, Math.floor(data.length / SAMPLES)) | 1;
  let total = 0;
  let brightest = 0;
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    tally[v] += 1;
    total += 1;
    if (v > brightest) brightest = v;
  }
  const top = Math.max(255, 2 ** Math.ceil(Math.log2(brightest + 1)) - 1);
  let lo = valueBelow(0.0001, total);
  let hi = valueBelow(0.9999, total);
  const low = valueBelow(AUTO_LOW, total);
  const auto = [low, Math.max(valueBelow(AUTO_HIGH, total), low + 8)];
  if (window && window[1] < top) {
    lo = Math.min(lo, window[0]);
    hi = Math.max(hi, window[1]);
  }
  const margin = Math.max(4, 0.1 * (hi - lo));
  const from = Math.max(0, Math.round(lo - margin));
  const to = Math.max(from + 8, Math.min(top, Math.round(hi + margin)));
  const counts = new Array(BINS).fill(0);
  const scale = BINS / (to - from);
  for (let v = 0; v <= brightest; v++) {
    if (tally[v]) {
      const bin = Math.floor((v - from) * scale);
      counts[Math.min(BINS - 1, Math.max(0, bin))] += tally[v];
    }
  }
  return { counts, from, to, top, auto };
}

/** [low, high] for "Auto" from a histogram; the server's has no `auto` of its own. */
export function autoLevels(histogram) {
  if (!histogram) return null;
  if (histogram.auto) return histogram.auto;
  const { counts, from, to } = histogram;
  const total = counts.reduce((a, b) => a + b, 0);
  if (!total) return null;
  const width = (to - from) / counts.length;
  const edge = (share) => {
    let seen = 0;
    for (let i = 0; i < counts.length; i++) {
      if (seen + counts[i] >= share * total) {
        return from + width * (i + (share * total - seen) / counts[i]);
      }
      seen += counts[i];
    }
    return to;
  };
  const low = Math.round(edge(AUTO_LOW));
  return [low, Math.max(Math.round(edge(AUTO_HIGH)), low + 8)];
}

/** The next levels when they follow the image: at once when the light changed, else smoothly. */
export function followLevels([low, high], [wantLow, wantHigh]) {
  const jump = Math.max(Math.abs(wantLow - low), Math.abs(wantHigh - high)) > 2 * (high - low);
  const lazy = (from, to) => (jump || Math.abs(to - from) < 1 ? to : from + 0.3 * (to - from));
  return [Math.round(lazy(low, wantLow)), Math.round(lazy(high, wantHigh))];
}
