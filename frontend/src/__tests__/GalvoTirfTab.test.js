/**
 * TIRF tab of the galvo app: ring illumination through the objective's back focal plane.
 *
 * The backend is a fake fetch that answers the TIRF endpoints like GalvoScannerController
 * (100x / 1.49 objective, 200 mm tube lens, 9.6 um per count: 208.3 counts per NA). The live
 * view is a stub with buttons that "click" fixed image pixels, and the camera switch is a stub;
 * the camera in view comes from the live view slice (BFPCamera or WidefieldCamera).
 */
/* act() flushes the fetch promises a click starts; waitFor alone would race the state update. */
/* eslint-disable testing-library/no-unnecessary-act */
import React from 'react';
import { render, screen, fireEvent, act, waitFor } from '@testing-library/react';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';

import galvoReducer, { setScannerNames } from '../state/slices/GalvoScannerSlice';
import liveStreamReducer from '../state/slices/LiveStreamSlice';
import liveViewReducer, { setDetectors, setActiveTab } from '../state/slices/LiveViewSlice';
import {
  describeNa,
  countsToBfpPx,
  calibrationSpots,
  sweepRadii,
} from '../components/GalvoTirfTab';

jest.mock('../axon/LiveViewControlWrapper', () => ({ onClick, overlayContent }) => (
  <div>
    <button data-testid="cam-a" onClick={() => onClick(100, 100, 640, 480)}>a</button>
    <button data-testid="cam-b" onClick={() => onClick(500, 100, 640, 480)}>b</button>
    <button data-testid="cam-c" onClick={() => onClick(300, 400, 640, 480)}>c</button>
    {overlayContent}
  </div>
));
jest.mock('../components/DetectorStreamToggle', () => () => <div data-testid="camera-switch" />);

const K = 2000 / 9.6; // counts per NA
const baseConfig = () => ({
  objective_magnification: 100, objective_na: 1.49, tube_lens_mm: 200, n_immersion: 1.518,
  n_sample: 1.33, wavelength_nm: 488, um_per_count: 9.6, centre_x: 2048, centre_y: 2048,
  bfp_detector: 'BFPCamera', pupil: null, bfp_affine: null, critical_counts: null,
  freq_hz: 200, points: 100, trigger_every: 0,
});
const derivedFor = (cfg) => ({
  f_objective_mm: 2, counts_per_na_x: K, counts_per_na_y: K, source: 'nominal',
  critical_counts_x: cfg.n_sample * K, critical_counts_y: cfg.n_sample * K,
  rim_counts_x: cfg.objective_na * K, rim_counts_y: cfg.objective_na * K,
  pupil_centre_counts: null, bfp_px_per_count_x: null, bfp_px_per_count_y: null,
  bfp_axes_angle_deg: null, ring_period_us: 5000, sample_us: 48,
});

// ----- the fake backend
let backend;
const reply = (extra = {}) => ({
  scannerName: 'galvo', config: backend.config, derived: derivedFor(backend.config),
  cameras: ['BFPCamera', 'WidefieldCamera'], state: backend.state, ...extra,
});
const baseHandlers = {
  getTirfConfig: () => reply(),
  setTirfConfig: (q) => {
    backend.config = { ...backend.config, ...JSON.parse(q.get('config')) };
    return reply();
  },
  startTirfRing: (q) => {
    const na = q.has('r') ? Number(q.get('r')) / K : Number(q.get('na'));
    backend.state = { mode: 'ring', na, ring: { cx: backend.config.centre_x, cy: backend.config.centre_y, rx: na * K, ry: na * K } };
    return { status: 'ring', describe: { na }, circle: {}, state: backend.state };
  },
  setTirfSpot: (q) => {
    const x = q.has('x') ? Number(q.get('x')) : backend.config.centre_x + Number(q.get('na')) * K;
    const y = q.has('y') ? Number(q.get('y')) : backend.config.centre_y;
    backend.state = { mode: 'spot', x, y, na: 0 };
    return { status: 'spot', x, y, state: backend.state };
  },
  stopTirf: () => {
    backend.state = { mode: 'off' };
    return { status: 'stopped', state: backend.state };
  },
  // BFP camera: the spot sits at px = (g - 1800) / 0.5 ; emission camera: the mean drops past r = 277
  getTirfFrameStats: (q) => {
    const cam = q.get('detectorName');
    if (cam === 'BFPCamera') {
      const s = backend.state;
      return { detectorName: cam, stats: { mean: 10 }, spot: s.mode === 'spot' ? { x: (s.x - 1800) / 0.5, y: (s.y - 1800) / 0.5 } : null };
    }
    const r = backend.state.mode === 'ring' ? backend.state.ring.rx : 0;
    return { detectorName: cam, stats: { mean: r > 277 ? 300 : 1000, p99: 1200, saturated_fraction: 0 }, spot: null };
  },
  setTirfPupil: (q) => {
    backend.config = { ...backend.config, pupil: { x: 300, y: 250, r: 200, rms_px: 0.1, n: 3 }, bfp_detector: q.get('detectorName') };
    return reply({ fit: backend.config.pupil });
  },
  setTirfBfpCalibration: () => {
    backend.config = { ...backend.config, bfp_affine: { a11: 0.5, a12: 0, tx: 1800, a21: 0, a22: 0.5, ty: 1800, rms_px: 0.01, n: 5 } };
    return reply({ fit: backend.config.bfp_affine });
  },
  analyzeTirfSweep: (q) => {
    const sweep = { critical_counts: 279, critical_na: 279 / K, plateau: 1000, floor: 300, reason: 'ok' };
    if (q.get('save') === 'true') backend.config = { ...backend.config, critical_counts: 279 };
    return reply({ sweep, saved: q.get('save') === 'true' });
  },
};

const calls = (name) => global.fetch.mock.calls
  .map(([u]) => new URL(String(u)))
  .filter((u) => u.pathname.endsWith(`/${name}`));
const lastQuery = (name) => calls(name).slice(-1)[0]?.searchParams;

const makeStore = () => configureStore({
  reducer: {
    galvoScannerState: galvoReducer,
    liveStreamState: liveStreamReducer,
    liveViewState: liveViewReducer,
    connectionSettingsState: () => ({ ip: 'http://10.0.0.5', apiPort: 8001 }),
  },
  middleware: (getDefault) => getDefault({ serializableCheck: false, immutableCheck: false }),
});

const mount = async ({ camera = 'BFPCamera' } = {}) => {
  const GalvoTirfTab = require('../components/GalvoTirfTab').default;
  const store = makeStore();
  store.dispatch(setScannerNames(['galvo']));
  store.dispatch(setDetectors(['BFPCamera', 'WidefieldCamera']));
  store.dispatch(setActiveTab(camera === 'BFPCamera' ? 0 : 1));
  await act(async () => {
    render(<Provider store={store}><GalvoTirfTab /></Provider>);
  });
  await screen.findByTestId('galvo-tirf-tab');
  return store;
};

const click = async (el) => { await act(async () => { fireEvent.click(el); }); };
const type = async (el, value) => { await act(async () => { fireEvent.change(el, { target: { value } }); }); };
const naInput = () => screen.getByTestId('tirf-na-input');

let handlers;
beforeEach(() => {
  handlers = { ...baseHandlers };
  backend = { config: baseConfig(), state: { mode: 'off' } };
  global.fetch = jest.fn((url) => {
    const u = new URL(String(url));
    const name = u.pathname.split('/').pop();
    const body = handlers[name] ? handlers[name](u.searchParams) : {};
    return Promise.resolve({ json: () => Promise.resolve(body) });
  });
});

describe('pure helpers', () => {
  const cfg = baseConfig();
  const derived = derivedFor(cfg);

  test('describeNa: regimes, angle, depth', () => {
    expect(describeNa(cfg, derived, 0).regime).toBe('epi');
    const oblique = describeNa(cfg, derived, 1.0);
    expect(oblique.regime).toBe('oblique');
    expect(oblique.thetaSampleDeg).toBeCloseTo((Math.asin(1 / 1.33) * 180) / Math.PI, 6);
    const t = describeNa(cfg, derived, 1.4);
    expect(t.regime).toBe('tirf');
    expect(t.thetaSampleDeg).toBeNull();
    expect(t.depthNm).toBeCloseTo(488 / (4 * Math.PI * Math.sqrt(1.4 ** 2 - 1.33 ** 2)), 6);
    expect(t.rx).toBeCloseTo(1.4 * K, 6);
    expect(describeNa(cfg, derived, 1.6).regime).toBe('outside');
  });

  test('countsToBfpPx inverts galvo = A * px + t', () => {
    const aff = { a11: 0.4, a12: -0.1, tx: 1700, a21: 0.15, a22: 0.55, ty: 1750 };
    const px = { x: 123, y: 456 };
    const g = { x: aff.a11 * px.x + aff.a12 * px.y + aff.tx, y: aff.a21 * px.x + aff.a22 * px.y + aff.ty };
    const back = countsToBfpPx(aff, g.x, g.y);
    expect(back.x).toBeCloseTo(123, 9);
    expect(back.y).toBeCloseTo(456, 9);
    expect(countsToBfpPx({ a11: 1, a12: 2, tx: 0, a21: 2, a22: 4, ty: 0 }, 1, 1)).toBeNull();
  });

  test('calibration spots: centre and half the pupil radius around it, inside the DAC range', () => {
    const spots = calibrationSpots({ ...cfg, centre_x: 4000 }, derived);
    const d = Math.round(0.5 * 1.49 * K);
    expect(spots[0]).toEqual({ x: 4000, y: 2048 });
    expect(spots[1]).toEqual({ x: 4095, y: 2048 }); // clipped
    expect(spots[2]).toEqual({ x: 4000, y: 2048 + d });
    expect(spots[3]).toEqual({ x: 4000 - d, y: 2048 });
  });

  test('sweep radii', () => {
    expect(sweepRadii(200, 210, 5)).toEqual([200, 205, 210]);
    expect(sweepRadii(200, 201, 0.5)).toEqual([200, 200.5, 201]);
    expect(() => sweepRadii(210, 200, 5)).toThrow();
    expect(() => sweepRadii(0, 1000, 1)).toThrow(/at most 400/);
  });
});

describe('TIRF tab', () => {
  test('an NA in the TIRF band: regime, depth, ring sent, state shown', async () => {
    await mount();
    expect(screen.getByTestId('tirf-regime')).toHaveTextContent('Epi');
    await type(naInput(), '1.40');
    expect(screen.getByTestId('tirf-regime')).toHaveTextContent('TIRF');
    expect(screen.getByTestId('tirf-describe')).toHaveTextContent('Penetration depth 89 nm');
    expect(calls('startTirfRing')).toHaveLength(0); // nothing runs yet, so nothing is sent

    await click(screen.getByRole('button', { name: /^Ring$/ }));
    await waitFor(() => expect(calls('startTirfRing')).toHaveLength(1));
    expect(lastQuery('startTirfRing').get('na')).toBe('1.4');
    expect(lastQuery('startTirfRing').get('scannerName')).toBe('galvo');
    await screen.findByText('RING NA 1.400');
  });

  test('Follow re-sends the ring while the NA changes; Stop ends it', async () => {
    await mount();
    await type(naInput(), '1.40');
    await click(screen.getByRole('button', { name: /^Ring$/ }));
    await screen.findByText('RING NA 1.400');
    await type(naInput(), '1.38');
    await waitFor(() => expect(lastQuery('startTirfRing').get('na')).toBe('1.38'));
    await click(screen.getByRole('button', { name: /^Stop$/ }));
    await waitFor(() => expect(calls('stopTirf')).toHaveLength(1));
    await screen.findByText('OFF');
  });

  test('a still spot at an NA and azimuth', async () => {
    await mount();
    await type(naInput(), '0.5');
    await type(screen.getByLabelText('Azimuth °'), '90');
    await click(screen.getByRole('button', { name: /^Spot$/ }));
    await waitFor(() => expect(calls('setTirfSpot')).toHaveLength(1));
    expect(lastQuery('setTirfSpot').get('na')).toBe('0.5');
    expect(lastQuery('setTirfSpot').get('azimuth_deg')).toBe('90');
  });

  test('moving the centre saves it and moves the running ring', async () => {
    await mount();
    await type(naInput(), '1.40');
    await click(screen.getByRole('button', { name: /^Ring$/ }));
    await screen.findByText('RING NA 1.400');
    await click(screen.getByRole('button', { name: 'centre right' }));
    await waitFor(() => expect(calls('setTirfConfig')).toHaveLength(1));
    expect(JSON.parse(lastQuery('setTirfConfig').get('config'))).toEqual({ centre_x: 2053, centre_y: 2048 });
    await waitFor(() => expect(calls('startTirfRing')).toHaveLength(2));
    expect(screen.getByTestId('tirf-centre')).toHaveTextContent('x 2053 · y 2048');
  });

  test('marking the pupil rim on the BFP camera sends the clicked sensor pixels', async () => {
    await mount();
    await click(screen.getByRole('button', { name: 'Mark pupil rim' }));
    expect(screen.getByText(/Click on the pupil rim \(0 points/)).toBeInTheDocument();
    for (const id of ['cam-a', 'cam-b', 'cam-c']) await click(screen.getByTestId(id));
    await click(screen.getByRole('button', { name: 'Fit pupil (3)' }));
    await waitFor(() => expect(calls('setTirfPupil')).toHaveLength(1));
    const q = lastQuery('setTirfPupil');
    expect(JSON.parse(q.get('points'))).toEqual([{ x: 100, y: 100 }, { x: 500, y: 100 }, { x: 300, y: 400 }]);
    expect(q.get('detectorName')).toBe('BFPCamera');
    await screen.findByText(/Pupil fitted: radius 200.0 px/);
    expect(screen.getByTestId('tirf-pupil-overlay')).toBeInTheDocument();
  });

  test('auto-calibration finds the spot at 5 positions and saves the mapping', async () => {
    await mount();
    await type(screen.getByLabelText('Settle per step (ms)'), '0');
    await click(screen.getByRole('button', { name: 'Auto-calibrate galvo → BFP' }));
    await waitFor(() => expect(calls('setTirfBfpCalibration')).toHaveLength(1));
    const pairs = JSON.parse(lastQuery('setTirfBfpCalibration').get('pairs'));
    expect(pairs).toHaveLength(5);
    expect(pairs[0]).toEqual({ gx: 2048, gy: 2048, px: 496, py: 496 });
    expect(calls('getTirfFrameStats').every((u) => u.searchParams.get('findSpot') === 'true')).toBe(true);
    await waitFor(() => expect(calls('stopTirf')).toHaveLength(1)); // the beam does not stay on the last spot
    await screen.findByText(/calibration saved: spot found at 5 of 5 positions/);
  });

  test('the BFP overlay shows the pupil and the ring only on the BFP camera', async () => {
    backend.config.pupil = { x: 496, y: 496, r: 600, rms_px: 0.2, n: 8 };
    backend.config.bfp_affine = { a11: 0.5, a12: 0, tx: 1800, a21: 0, a22: 0.5, ty: 1800, rms_px: 0.01, n: 5 };
    backend.state = { mode: 'ring', na: 1.4, ring: { cx: 2048, cy: 2048, rx: 291.7, ry: 291.7 } };
    const store = await mount();
    expect(screen.getByTestId('tirf-pupil-overlay')).toBeInTheDocument();
    expect(screen.getByTestId('tirf-ring-overlay')).toBeInTheDocument();
    await act(async () => { store.dispatch(setActiveTab(1)); });
    expect(screen.queryByTestId('tirf-pupil-overlay')).toBeNull();
    expect(screen.queryByTestId('tirf-ring-overlay')).toBeNull();
  });

  test('a radius sweep on the emission camera finds the critical radius and can be saved', async () => {
    await mount({ camera: 'WidefieldCamera' });
    await type(screen.getByLabelText('from (counts)'), '260');
    await type(screen.getByLabelText('to (counts)'), '300');
    await type(screen.getByLabelText('step (counts)'), '5');
    await type(screen.getByLabelText('Settle per step (ms)'), '0');
    await click(screen.getByRole('button', { name: 'Run sweep' }));
    await screen.findByTestId('tirf-sweep-result');
    expect(calls('startTirfRing').map((u) => u.searchParams.get('r'))).toEqual(
      ['260', '265', '270', '275', '280', '285', '290', '295', '300']);
    const sent = lastQuery('analyzeTirfSweep');
    expect(JSON.parse(sent.get('signal'))).toEqual([1000, 1000, 1000, 1000, 300, 300, 300, 300, 300]);
    expect(sent.get('save')).toBe('false');
    expect(screen.getByTestId('tirf-sweep-result')).toHaveTextContent('Critical radius 279.0 counts');
    expect(screen.getByTestId('tirf-sweep-plot')).toBeInTheDocument();
    await waitFor(() => expect(calls('stopTirf')).toHaveLength(1)); // nothing ran before the sweep

    await click(screen.getByRole('button', { name: 'Use as scale' }));
    await waitFor(() => expect(lastQuery('analyzeTirfSweep').get('save')).toBe('true'));
    await screen.findByText(/Critical radius 279.0 counts saved as the scale/);
  });

  test('with the BFP camera in view the sweep still reads the emission camera', async () => {
    await mount({ camera: 'BFPCamera' });
    await type(screen.getByLabelText('from (counts)'), '270');
    await type(screen.getByLabelText('to (counts)'), '290');
    await type(screen.getByLabelText('step (counts)'), '5');
    await type(screen.getByLabelText('Settle per step (ms)'), '0');
    await click(screen.getByRole('button', { name: 'Run sweep' }));
    await screen.findByTestId('tirf-sweep-result');
    const cams = calls('getTirfFrameStats').map((u) => u.searchParams.get('detectorName'));
    expect(cams.length).toBe(5);
    expect(new Set(cams)).toEqual(new Set(['WidefieldCamera']));
  });

  test('settings are saved as numbers; only the edited ones', async () => {
    await mount();
    await type(screen.getByLabelText('n sample'), '1.38');
    await click(screen.getByRole('button', { name: /^Save$/ }));
    await waitFor(() => expect(calls('setTirfConfig')).toHaveLength(1));
    expect(JSON.parse(lastQuery('setTirfConfig').get('config'))).toEqual({ n_sample: 1.38 });
    await screen.findByText('Settings saved');
  });

  test('backend errors are shown', async () => {
    handlers.startTirfRing = () => ({ error: 'ring leaves the galvo range in x' });
    await mount();
    await click(screen.getByRole('button', { name: /^Ring$/ }));
    await screen.findByText('ring leaves the galvo range in x');
  });
});
