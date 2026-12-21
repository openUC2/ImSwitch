import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import {
  Box,
  Button,
  Typography,
  Grid,
  Paper,
  TextField,
  Slider,
  Chip,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Alert,
  ToggleButton,
  ToggleButtonGroup,
  Tooltip,
  IconButton,
  Stack,
  LinearProgress,
  Switch,
  FormControlLabel,
} from '@mui/material';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import StopIcon from '@mui/icons-material/Stop';
import GpsFixedIcon from '@mui/icons-material/GpsFixed';
import ArrowUpwardIcon from '@mui/icons-material/ArrowUpward';
import ArrowDownwardIcon from '@mui/icons-material/ArrowDownward';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import ArrowForwardIcon from '@mui/icons-material/ArrowForward';
import CenterFocusStrongIcon from '@mui/icons-material/CenterFocusStrong';
import TimelineIcon from '@mui/icons-material/Timeline';
import SaveIcon from '@mui/icons-material/Save';
import { useSelector } from 'react-redux';
import { getConnectionSettingsState } from '../state/slices/ConnectionSettingsSlice';
import { getGalvoScannerState } from '../state/slices/GalvoScannerSlice';
import * as liveStreamSlice from '../state/slices/LiveStreamSlice';
import { selectedLiveDetector } from '../utils/liveDetector';
import LiveViewControlWrapper from '../axon/LiveViewControlWrapper';
import DetectorStreamToggle from './DetectorStreamToggle';
import {
  apiGetTirfConfig,
  apiSetTirfConfig,
  apiStartTirfRing,
  apiSetTirfSpot,
  apiStopTirf,
  apiGetTirfFrameStats,
  apiSetTirfPupil,
  apiSetTirfBfpCalibration,
  apiAnalyzeTirfSweep,
} from '../backendapi/apiGalvoScannerController';

// ========================
// Pure helpers (exported for the tests)
// ========================

export const REGIMES = {
  epi: { label: 'Epi', color: 'default' },
  oblique: { label: 'Oblique / HILO', color: 'info' },
  tirf: { label: 'TIRF', color: 'success' },
  outside: { label: 'Outside the pupil', color: 'error' },
};

/** What one illumination NA means (the frontend copy of model/tirf.describe). */
export const describeNa = (cfg, derived, na) => {
  const ns = cfg.n_sample;
  const deg = (v) => (v * 180) / Math.PI;
  let regime = 'epi';
  if (na > cfg.objective_na) regime = 'outside';
  else if (na > ns) regime = 'tirf';
  else if (na > 0) regime = 'oblique';
  return {
    na,
    regime,
    thetaSampleDeg: na <= ns ? deg(Math.asin(na / ns)) : null,
    thetaGlassDeg: na <= cfg.n_immersion ? deg(Math.asin(na / cfg.n_immersion)) : null,
    depthNm: na > ns ? cfg.wavelength_nm / (4 * Math.PI * Math.sqrt(na * na - ns * ns)) : null,
    rBfpMm: derived.f_objective_mm * na,
    rx: na * derived.counts_per_na_x,
    ry: na * derived.counts_per_na_y,
  };
};

/** Galvo counts -> BFP camera sensor pixels (inverse of galvo = A * px + t); null if A is singular. */
export const countsToBfpPx = (aff, gx, gy) => {
  const det = aff.a11 * aff.a22 - aff.a12 * aff.a21;
  if (Math.abs(det) < 1e-12) return null;
  const dx = gx - aff.tx;
  const dy = gy - aff.ty;
  return { x: (aff.a22 * dx - aff.a12 * dy) / det, y: (-aff.a21 * dx + aff.a11 * dy) / det };
};

const clampCount = (v) => Math.max(0, Math.min(4095, Math.round(v)));

/** Spot positions for the galvo -> BFP calibration: the ring centre and half the pupil
 *  radius along +x, +y, -x, -y (inside the pupil, so the spot stays visible). */
export const calibrationSpots = (cfg, derived) => {
  const dx = 0.5 * cfg.objective_na * derived.counts_per_na_x;
  const dy = 0.5 * cfg.objective_na * derived.counts_per_na_y;
  const cx = cfg.centre_x;
  const cy = cfg.centre_y;
  return [[cx, cy], [cx + dx, cy], [cx, cy + dy], [cx - dx, cy], [cx, cy - dy]]
    .map(([x, y]) => ({ x: clampCount(x), y: clampCount(y) }));
};

/** Radii of a sweep, from..to in steps (at most 400, like the backend). */
export const sweepRadii = (from, to, step) => {
  if (!(step > 0) || !(to > from)) throw new Error('the sweep needs from < to and a step > 0');
  const n = Math.floor((to - from) / step + 1e-9) + 1;
  if (n > 400) throw new Error(`${n} radii: use a larger step (at most 400)`);
  return Array.from({ length: n }, (_, i) => Math.round((from + i * step) * 100) / 100);
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const fmt = (v, digits = 1) => (v === null || v === undefined || Number.isNaN(v) ? '-' : Number(v).toFixed(digits));

// Settings edited in the "Objective & sample" and "Ring timing" cards
const SETTING_FIELDS = [
  { key: 'objective_magnification', label: 'Magnification', step: 1 },
  { key: 'objective_na', label: 'Objective NA', step: 0.01 },
  { key: 'tube_lens_mm', label: 'Tube lens (mm)', step: 1 },
  { key: 'n_immersion', label: 'n immersion', step: 0.001 },
  { key: 'n_sample', label: 'n sample', step: 0.01 },
  { key: 'wavelength_nm', label: 'Wavelength (nm)', step: 1 },
  { key: 'um_per_count', label: 'BFP µm per count (nominal)', step: 0.1 },
];
const TIMING_FIELDS = [
  { key: 'freq_hz', label: 'Rings per second', step: 10 },
  { key: 'points', label: 'Points per ring', step: 10 },
  { key: 'trigger_every', label: 'Camera trigger every n rings (0 = off)', step: 1 },
];

// Runs async jobs one at a time; a job queued while one runs replaces any queued before
// it, so a dragged slider sends its latest value and nothing piles up.
const useLatestRunner = (onError) => {
  const box = useRef({ running: false, next: null });
  return useCallback((job) => {
    const r = box.current;
    r.next = job;
    if (r.running) return;
    r.running = true;
    (async () => {
      while (r.next) {
        const run = r.next;
        r.next = null;
        try {
          await run();
        } catch (e) {
          onError(e);
        }
      }
      r.running = false;
    })();
  }, [onError]);
};

/**
 * GalvoTirfTab - ring TIRF with the galvo. The beam runs on a ring in the objective's back
 * focal plane (BFP); the ring radius sets the illumination NA: epi (centre) -> oblique ->
 * TIRF (beyond the sample's critical NA) -> clipped (beyond the pupil rim).
 *
 * - Illumination: NA slider with marks at the critical NA and the pupil rim, the angle and
 *   penetration depth that follow, ring / still spot / stop; "Follow" re-sends the ring
 *   while the slider moves.
 * - Camera: the live view with a camera switch. On the BFP camera the overlay shows the
 *   pupil rim, the critical ring and where the beam is; clicks mark the pupil rim or the
 *   laser spot. On the main camera the mean intensity is plotted live, and a radius sweep
 *   finds the critical radius from the drop of the background.
 * - Scale (counts per NA), best source first: BFP camera (pupil + galvo->BFP mapping),
 *   a radius sweep, the nominal relay (µm in the BFP per count).
 */
const GalvoTirfTab = () => {
  const connectionSettings = useSelector(getConnectionSettingsState);
  const hostIP = connectionSettings.ip;
  const hostPort = connectionSettings.apiPort;
  const galvoState = useSelector(getGalvoScannerState);
  const scanner = galvoState?.selectedScanner || '';
  const liveStream = useSelector(liveStreamSlice.getLiveStreamState);
  const liveCamera = useSelector(selectedLiveDetector);

  const [info, setInfo] = useState(null); // getTirfConfig reply: config, derived, cameras, state
  const [error, setError] = useState(null);
  const [message, setMessage] = useState('');
  const [na, setNa] = useState(0);
  const [follow, setFollow] = useState(true);
  const [band, setBand] = useState(false); // slider spans only the TIRF band
  const [azimuth, setAzimuth] = useState(0);
  const [depthInput, setDepthInput] = useState('100');
  const [nudge, setNudge] = useState(5);
  const [imageSize, setImageSize] = useState({ width: 640, height: 480 });
  const [clickMode, setClickMode] = useState(null); // 'pupil' | 'calib' | null
  const [rimPoints, setRimPoints] = useState([]); // sensor px
  const [calSpots, setCalSpots] = useState([]); // galvo positions of the click calibration
  const [calIndex, setCalIndex] = useState(0);
  const [calPairs, setCalPairs] = useState([]); // {gx, gy, px, py}
  const [busy, setBusy] = useState(null); // 'calib' | 'sweep' | null
  const abortRef = useRef(false);
  const [settleMs, setSettleMs] = useState(300);
  const [edits, setEdits] = useState({}); // setting key -> text being edited
  const [sweepRange, setSweepRange] = useState(null); // {from, to, step} as text
  const [sweepCamera, setSweepCamera] = useState('');
  const [sweepData, setSweepData] = useState({ radii: [], signal: [], result: null });
  const [monitor, setMonitor] = useState(false);
  const [trace, setTrace] = useState([]);
  const [lastStats, setLastStats] = useState(null);

  const cfg = info?.config || null;
  const derived = info?.derived || null;
  const mode = info?.state?.mode || 'off';
  const cameras = useMemo(() => info?.cameras || [], [info?.cameras]);
  const bfpCamera = cfg?.bfp_detector || '';

  // Latest values for the async loops
  const naRef = useRef(na);
  naRef.current = na;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const azimuthRef = useRef(azimuth);
  azimuthRef.current = azimuth;

  const showError = useCallback((e) => setError(e?.message || String(e)), []);
  const runLatest = useLatestRunner(showError);

  // One backend call: errors go to the alert, full replies replace `info`, others update the state
  const call = useCallback(async (fn, okMessage = null) => {
    try {
      const reply = await fn();
      if (!reply || reply.error) {
        setError(reply?.error || 'No answer from the backend');
        return null;
      }
      if (reply.config) setInfo(reply);
      else if (reply.state) setInfo((prev) => (prev ? { ...prev, state: reply.state } : prev));
      if (okMessage) setMessage(typeof okMessage === 'function' ? okMessage(reply) : okMessage);
      return reply;
    } catch (e) {
      showError(e);
      return null;
    }
  }, [showError]);

  // ---------- load
  const firstLoad = useRef(true);
  useEffect(() => {
    firstLoad.current = true;
    call(() => apiGetTirfConfig(hostIP, hostPort, scanner || null)).then((reply) => {
      const st = reply?.state;
      if (firstLoad.current && st && typeof st.na === 'number') setNa(st.na);
      firstLoad.current = false;
    });
  }, [call, hostIP, hostPort, scanner]);

  // The sweep range starts around the expected critical radius
  useEffect(() => {
    if (cfg && derived) {
      setSweepRange((prev) => prev || {
        from: String(Math.round(0.75 * derived.critical_counts_x)),
        to: String(Math.round(1.05 * derived.rim_counts_x)),
        step: '3',
      });
    }
  }, [cfg, derived]);

  // The emission camera for the sweep: the live one unless it is the BFP camera, until
  // the user picks one (waits for the camera list, which comes with the config)
  const sweepCameraPicked = useRef(false);
  useEffect(() => {
    if (!cameras.length) return;
    if (sweepCameraPicked.current && cameras.includes(sweepCamera)) return;
    const pick = (liveCamera && liveCamera !== bfpCamera) ? liveCamera
      : cameras.find((c) => c !== bfpCamera) || cameras[0];
    if (pick !== sweepCamera) setSweepCamera(pick);
  }, [cameras, liveCamera, bfpCamera, sweepCamera]);

  // ---------- coordinates of the streamed image
  const getSub = useCallback(() => {
    const fmtName = liveStream.streamSettings?.current_compression_algorithm || 'jpeg';
    if (fmtName === 'binary') return liveStream.streamSettings?.binary?.subsampling?.factor || 1;
    if (fmtName === 'webrtc') return liveStream.streamSettings?.webrtc?.subsampling_factor || 1;
    return 1;
  }, [liveStream.streamSettings]);

  // ---------- illumination
  const sendRing = useCallback(async (value) => {
    await call(() => apiStartTirfRing(hostIP, hostPort, scanner, { na: value }));
  }, [call, hostIP, hostPort, scanner]);

  const sendSpot = useCallback(async (value, az) => {
    await call(() => apiSetTirfSpot(hostIP, hostPort, scanner, { na: value, azimuth_deg: az }));
  }, [call, hostIP, hostPort, scanner]);

  // Re-send what runs now, e.g. after the centre moved
  const resendActive = useCallback(async () => {
    if (modeRef.current === 'ring') await sendRing(naRef.current);
    else if (modeRef.current === 'spot') await sendSpot(naRef.current, azimuthRef.current);
  }, [sendRing, sendSpot]);

  const handleNaChange = (raw) => {
    const value = Math.round(raw * 1000) / 1000;
    setNa(value);
    if (follow && modeRef.current === 'ring') runLatest(() => sendRing(value));
    if (follow && modeRef.current === 'spot') runLatest(() => sendSpot(value, azimuthRef.current));
  };

  const startRing = () => runLatest(() => sendRing(naRef.current));
  const startSpot = () => runLatest(() => sendSpot(naRef.current, azimuthRef.current));
  const stopAll = () => runLatest(async () => { await call(() => apiStopTirf(hostIP, hostPort, scanner)); });

  const ringAtDepth = () => runLatest(async () => {
    const depth = parseFloat(depthInput);
    const reply = await call(() => apiStartTirfRing(hostIP, hostPort, scanner, { depth_nm: depth }));
    if (reply?.describe) setNa(reply.describe.na);
  });

  // ---------- centre
  const setCentre = (x, y) => {
    const cx = clampCount(x);
    const cy = clampCount(y);
    setInfo((prev) => (prev ? { ...prev, config: { ...prev.config, centre_x: cx, centre_y: cy } } : prev));
    runLatest(async () => {
      const saved = await call(() => apiSetTirfConfig(hostIP, hostPort, scanner, { centre_x: cx, centre_y: cy }));
      if (saved) await resendActive();
    });
  };
  const moveCentre = (dx, dy) => cfg && setCentre(cfg.centre_x + dx, cfg.centre_y + dy);

  // ---------- settings
  const saveSettings = (fields) => {
    const update = {};
    for (const { key } of fields) {
      if (edits[key] === undefined) continue;
      const v = parseFloat(edits[key]);
      if (Number.isNaN(v)) {
        setError(`${key}: not a number`);
        return;
      }
      update[key] = v;
    }
    if (!Object.keys(update).length) return;
    runLatest(async () => {
      const saved = await call(() => apiSetTirfConfig(hostIP, hostPort, scanner, update), 'Settings saved');
      if (saved) {
        setEdits((prev) => {
          const left = { ...prev };
          Object.keys(update).forEach((key) => { delete left[key]; });
          return left;
        });
      }
    });
  };

  const clearCalibration = (key, text) => runLatest(() => call(
    () => apiSetTirfConfig(hostIP, hostPort, scanner, { [key]: null }), text));

  const setBfpCamera = (name) => runLatest(() => call(
    () => apiSetTirfConfig(hostIP, hostPort, scanner, { bfp_detector: name || null })));

  // ---------- pupil rim
  const fitPupil = async () => {
    const reply = await call(
      () => apiSetTirfPupil(hostIP, hostPort, scanner, rimPoints.map((p) => ({ x: p.x, y: p.y })), liveCamera),
      (r) => `Pupil fitted: radius ${fmt(r.fit.r)} px, rms ${fmt(r.fit.rms_px, 2)} px`,
    );
    if (reply) {
      setClickMode(null);
      setRimPoints([]);
    }
  };

  // ---------- galvo -> BFP calibration
  const finishClickCalibration = async (pairs) => {
    setClickMode(null);
    if (pairs.length < 3) {
      setError(`Only ${pairs.length} spots marked: the calibration needs 3 that are not on one line`);
    } else {
      await call(
        () => apiSetTirfBfpCalibration(hostIP, hostPort, scanner, pairs, liveCamera),
        (r) => `Galvo → BFP calibration saved: ${pairs.length} spots, rms ${fmt(r.fit.rms_px, 2)} px`,
      );
    }
    await call(() => apiStopTirf(hostIP, hostPort, scanner));
  };

  const advanceClickCalibration = async (pair) => {
    const pairs = pair ? [...calPairs, pair] : calPairs;
    setCalPairs(pairs);
    const next = calIndex + 1;
    if (next < calSpots.length) {
      setCalIndex(next);
      await call(() => apiSetTirfSpot(hostIP, hostPort, scanner, calSpots[next]));
    } else {
      await finishClickCalibration(pairs);
    }
  };

  const startClickCalibration = async () => {
    const spots = calibrationSpots(cfg, derived);
    setCalSpots(spots);
    setCalIndex(0);
    setCalPairs([]);
    setRimPoints([]);
    setClickMode('calib');
    await call(() => apiSetTirfSpot(hostIP, hostPort, scanner, spots[0]));
  };

  const autoCalibrate = async () => {
    const cam = bfpCamera || liveCamera;
    if (!cam) {
      setError('Choose the BFP camera first');
      return;
    }
    const spots = calibrationSpots(cfg, derived);
    abortRef.current = false;
    setBusy('calib');
    const pairs = [];
    try {
      for (const spot of spots) {
        if (abortRef.current) break;
        const moved = await call(() => apiSetTirfSpot(hostIP, hostPort, scanner, spot));
        if (!moved) break;
        await sleep(settleMs);
        const st = await apiGetTirfFrameStats(hostIP, hostPort, cam, true);
        if (st?.error) {
          setError(st.error);
          break;
        }
        if (st?.spot) pairs.push({ gx: spot.x, gy: spot.y, px: st.spot.x, py: st.spot.y });
      }
      if (!abortRef.current) {
        if (pairs.length >= 3) {
          await call(
            () => apiSetTirfBfpCalibration(hostIP, hostPort, scanner, pairs, cam),
            (r) => `Galvo → BFP calibration saved: spot found at ${pairs.length} of ${spots.length} positions, rms ${fmt(r.fit.rms_px, 2)} px`,
          );
        } else {
          setError(`The spot was found at ${pairs.length} of ${spots.length} positions. `
            + 'Check the BFP camera (exposure, focus on the BFP) or use Click-calibrate.');
        }
      }
    } finally {
      await call(() => apiStopTirf(hostIP, hostPort, scanner));
      setBusy(null);
    }
  };

  // ---------- radius sweep on the emission camera
  const runSweep = async () => {
    let radii;
    try {
      radii = sweepRadii(parseFloat(sweepRange.from), parseFloat(sweepRange.to), parseFloat(sweepRange.step));
    } catch (e) {
      showError(e);
      return;
    }
    if (!sweepCamera) {
      setError('Choose the camera that sees the fluorescence');
      return;
    }
    const before = { mode: modeRef.current, na: naRef.current };
    abortRef.current = false;
    setBusy('sweep');
    setSweepData({ radii: [], signal: [], result: null });
    const done = [];
    const signal = [];
    try {
      for (const r of radii) {
        if (abortRef.current) break;
        const ring = await call(() => apiStartTirfRing(hostIP, hostPort, scanner, { r }));
        if (!ring) break;
        await sleep(settleMs);
        const st = await apiGetTirfFrameStats(hostIP, hostPort, sweepCamera, false);
        if (!st || st.error) {
          setError(st?.error || 'No frame');
          break;
        }
        done.push(r);
        signal.push(st.stats.mean);
        setSweepData({ radii: [...done], signal: [...signal], result: null });
      }
      if (done.length >= 5) {
        const reply = await call(() => apiAnalyzeTirfSweep(hostIP, hostPort, scanner, done, signal, false));
        if (reply?.sweep) setSweepData({ radii: done, signal, result: reply.sweep });
      }
    } finally {
      if (before.mode === 'ring') await sendRing(before.na);
      else await call(() => apiStopTirf(hostIP, hostPort, scanner));
      setBusy(null);
    }
  };

  const saveSweep = () => runLatest(() => call(
    () => apiAnalyzeTirfSweep(hostIP, hostPort, scanner, sweepData.radii, sweepData.signal, true),
    (r) => `Critical radius ${fmt(r.sweep.critical_counts)} counts saved as the scale`,
  ));

  // ---------- live intensity of the camera in view
  useEffect(() => {
    setTrace([]);
    setLastStats(null);
  }, [liveCamera]);

  useEffect(() => {
    if (!monitor || !liveCamera || busy) return undefined;
    let stopped = false;
    (async () => {
      while (!stopped) {
        try {
          const st = await apiGetTirfFrameStats(hostIP, hostPort, liveCamera, false);
          if (!stopped && st?.stats) {
            setLastStats(st.stats);
            setTrace((prev) => [...prev.slice(-119), st.stats.mean]);
          }
        } catch (e) {
          // keep polling: the camera may be switching
        }
        await sleep(500);
      }
    })();
    return () => { stopped = true; };
  }, [monitor, liveCamera, busy, hostIP, hostPort]);

  // ---------- clicks on the live view (sensor pixels = streamed pixels x subsampling)
  const handleLiveViewClick = (pixelX, pixelY) => {
    const sub = getSub();
    const p = { x: pixelX * sub, y: pixelY * sub };
    if (clickMode === 'pupil') {
      setRimPoints((prev) => [...prev, p]);
    } else if (clickMode === 'calib' && calSpots[calIndex]) {
      const s = calSpots[calIndex];
      advanceClickCalibration({ gx: s.x, gy: s.y, px: p.x, py: p.y });
    }
  };

  // ---------- overlay on the BFP camera
  const onBfpView = !!cfg && (clickMode !== null || (!!bfpCamera && liveCamera === bfpCamera));

  const overlayContent = useMemo(() => {
    if (!cfg || !onBfpView) return null;
    const sub = getSub();
    const { width: w, height: h } = imageSize;
    const items = [];
    const pupil = cfg.pupil;
    if (pupil) {
      const px = pupil.x / sub;
      const py = pupil.y / sub;
      const rCrit = (pupil.r * cfg.n_sample) / cfg.objective_na / sub;
      items.push(
        <g key="pupil" data-testid="tirf-pupil-overlay">
          <circle cx={px} cy={py} r={pupil.r / sub} fill="none" stroke="#00e5ff" strokeWidth={1.5} />
          <text x={px + pupil.r / sub * 0.72} y={py - pupil.r / sub * 0.72} fontSize={12} fill="#00e5ff">
            NA {fmt(cfg.objective_na, 2)}
          </text>
          {cfg.n_sample < cfg.objective_na && (
            <>
              <circle cx={px} cy={py} r={rCrit} fill="none" stroke="#ffa726" strokeWidth={1.5} strokeDasharray="6 4" />
              <text x={px - rCrit * 0.72} y={py + rCrit * 0.72 + 14} fontSize={12} fill="#ffa726">
                TIR (n {fmt(cfg.n_sample, 2)})
              </text>
            </>
          )}
          <line x1={px - 8} y1={py} x2={px + 8} y2={py} stroke="#00e5ff" strokeWidth={1} />
          <line x1={px} y1={py - 8} x2={px} y2={py + 8} stroke="#00e5ff" strokeWidth={1} />
        </g>,
      );
    }
    const aff = cfg.bfp_affine;
    const st = info?.state || {};
    if (aff && mode === 'ring' && st.ring) {
      const pts = [];
      for (let i = 0; i <= 96; i += 1) {
        const t = (2 * Math.PI * i) / 96;
        const p = countsToBfpPx(aff, st.ring.cx + st.ring.rx * Math.cos(t), st.ring.cy + st.ring.ry * Math.sin(t));
        if (p) pts.push(`${p.x / sub},${p.y / sub}`);
      }
      items.push(<polyline key="ring" data-testid="tirf-ring-overlay" points={pts.join(' ')} fill="none" stroke="#ff1744" strokeWidth={2} />);
    }
    if (aff && mode === 'spot' && typeof st.x === 'number') {
      const p = countsToBfpPx(aff, st.x, st.y);
      if (p) {
        items.push(
          <g key="spot" data-testid="tirf-spot-overlay">
            <circle cx={p.x / sub} cy={p.y / sub} r={9} fill="none" stroke="#ff1744" strokeWidth={2} />
            <circle cx={p.x / sub} cy={p.y / sub} r={2} fill="#ff1744" />
          </g>,
        );
      }
    }
    rimPoints.forEach((p, i) => items.push(
      <circle key={`rim-${i}`} cx={p.x / sub} cy={p.y / sub} r={4} fill="#ffeb3b" stroke="#000" strokeWidth={0.5} />,
    ));
    calPairs.forEach((p, i) => items.push(
      <g key={`cal-${i}`}>
        <circle cx={p.px / sub} cy={p.py / sub} r={7} fill="none" stroke="#00e676" strokeWidth={2} />
        <text x={p.px / sub + 9} y={p.py / sub + 4} fontSize={11} fill="#00e676">{i + 1}</text>
      </g>,
    ));
    let banner = null;
    if (clickMode === 'pupil') banner = `Click on the pupil rim (${rimPoints.length} points, at least 3)`;
    if (clickMode === 'calib') banner = `Click on the laser spot (${calIndex + 1}/${calSpots.length})`;
    return (
      <svg
        style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="xMidYMid meet"
      >
        {items}
        {banner && <text x={10} y={22} fontSize={14} fill="#ffff00" fontWeight="bold">{banner}</text>}
      </svg>
    );
  }, [cfg, onBfpView, getSub, imageSize, info, mode, rimPoints, calPairs, clickMode, calIndex, calSpots]);

  // ========================
  // Render
  // ========================
  if (!scanner) {
    return <Alert severity="info">No galvo scanner configured.</Alert>;
  }
  if (!cfg || !derived) {
    return (
      <Box>
        {error && <Alert severity="error" onClose={() => setError(null)}>{error}</Alert>}
        <LinearProgress sx={{ mt: 2 }} />
      </Box>
    );
  }

  const now = describeNa(cfg, derived, na);
  const regime = REGIMES[now.regime];
  const sliderMax = Math.round(cfg.objective_na * 1000) / 1000;
  const hasTirf = cfg.n_sample < cfg.objective_na;
  // "TIRF band": from a bit below the critical NA to the rim, ~10x finer than the full range
  const sliderMin = band && hasTirf ? Math.max(0, Math.floor((cfg.n_sample - 0.12) * 100) / 100) : 0;
  const shifted = (text, dx) => <span style={{ display: 'inline-block', transform: `translateX(${dx})` }}>{text}</span>;
  const marks = [
    { value: sliderMin, label: sliderMin ? fmt(sliderMin, 2) : 'epi' },
    { value: sliderMax, label: band ? shifted(`rim ${fmt(sliderMax, 2)}`, '-35%') : fmt(sliderMax, 2) },
  ];
  if (hasTirf) {
    marks.push({ value: cfg.n_sample, label: band ? `TIR ${fmt(cfg.n_sample, 2)}` : shifted(`TIR ${fmt(cfg.n_sample, 2)}`, '-50%') });
  }
  const sourceLabel = { bfp: 'BFP camera', sweep: 'radius sweep', nominal: 'nominal relay' }[derived.source] || derived.source;
  const editValue = (key) => (edits[key] !== undefined ? edits[key] : String(cfg[key]));
  const modeChip = {
    off: <Chip size="small" label="OFF" />,
    ring: <Chip size="small" color="success" label={`RING NA ${fmt(info.state.na, 3)}`} />,
    spot: <Chip size="small" color="warning" label={`SPOT NA ${fmt(info.state.na, 3)}`} />,
  }[mode] || <Chip size="small" label={mode} />;

  return (
    <Box data-testid="galvo-tirf-tab">
      {message && <Alert severity="success" sx={{ mb: 1 }} onClose={() => setMessage('')}>{message}</Alert>}
      {error && <Alert severity="error" sx={{ mb: 1 }} onClose={() => setError(null)}>{error}</Alert>}

      <Grid container spacing={2}>
        {/* ---------- Left: camera ---------- */}
        <Grid item xs={12} md={7}>
          <Paper sx={{ p: 2, position: { md: 'sticky' }, top: { md: 16 } }}>
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1, flexWrap: 'wrap' }}>
              <DetectorStreamToggle label="Camera" />
              {liveCamera && (
                <Chip
                  size="small"
                  variant="outlined"
                  color={onBfpView ? 'info' : 'default'}
                  label={liveCamera === bfpCamera ? 'BFP reference' : 'emission'}
                />
              )}
            </Stack>
            <Box
              sx={{
                border: clickMode ? '2px solid #ffff00' : '1px solid #444',
                borderRadius: 1,
                overflow: 'hidden',
                cursor: clickMode ? 'crosshair' : 'default',
              }}
            >
              <LiveViewControlWrapper
                onClick={handleLiveViewClick}
                onImageLoad={(w, h) => setImageSize({ width: w, height: h })}
                overlayContent={overlayContent}
                enableStageMovement={false}
              />
            </Box>

            {/* Live intensity of the camera in view */}
            <Stack direction="row" spacing={2} alignItems="center" sx={{ mt: 1 }}>
              <FormControlLabel
                control={<Switch size="small" checked={monitor} onChange={(e) => setMonitor(e.target.checked)} />}
                label="Live intensity"
              />
              {lastStats && (
                <Typography variant="body2" data-testid="tirf-live-stats">
                  mean {fmt(lastStats.mean)} · p99 {fmt(lastStats.p99)} · saturated {fmt(100 * lastStats.saturated_fraction, 2)} %
                </Typography>
              )}
            </Stack>
            {trace.length > 1 && <Sparkline values={trace} />}
          </Paper>
        </Grid>

        {/* ---------- Right: controls ---------- */}
        <Grid item xs={12} md={5}>
          {/* Illumination */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <Typography variant="subtitle1" sx={{ flexGrow: 1 }}>Illumination</Typography>
              {modeChip}
            </Stack>
            {cfg.n_sample >= cfg.objective_na && (
              <Alert severity="warning" sx={{ mb: 1 }}>
                The objective NA ({cfg.objective_na}) is not above the sample index ({cfg.n_sample}): no TIRF with this objective.
              </Alert>
            )}
            <Box sx={{ px: 1 }}>
              <Slider
                value={Math.max(sliderMin, Math.min(na, sliderMax))}
                min={sliderMin}
                max={sliderMax}
                step={0.001}
                marks={marks}
                onChange={(e, v) => handleNaChange(v)}
                valueLabelDisplay="auto"
                aria-label="Illumination NA"
                data-testid="tirf-na-slider"
              />
            </Box>
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <TextField
                label="NA"
                size="small"
                type="number"
                value={na}
                inputProps={{ step: 0.005, min: 0, max: sliderMax, 'data-testid': 'tirf-na-input' }}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (!Number.isNaN(v)) handleNaChange(Math.max(0, v));
                }}
                sx={{ width: 110 }}
              />
              <Chip label={regime.label} color={regime.color} size="small" data-testid="tirf-regime" />
              <Tooltip title="Re-send the running ring or spot while the NA changes">
                <FormControlLabel
                  control={<Switch size="small" checked={follow} onChange={(e) => setFollow(e.target.checked)} />}
                  label="Follow"
                />
              </Tooltip>
              {hasTirf && (
                <Tooltip title="Slider over the TIRF band only (finer steps)">
                  <FormControlLabel
                    control={<Switch size="small" checked={band} onChange={(e) => setBand(e.target.checked)} />}
                    label="TIRF band"
                  />
                </Tooltip>
              )}
            </Stack>
            <Typography variant="body2" data-testid="tirf-describe">
              {now.thetaSampleDeg !== null
                ? `Angle in the sample ${fmt(now.thetaSampleDeg)}°`
                : `Penetration depth ${fmt(now.depthNm, 0)} nm`}
              {now.thetaGlassDeg !== null && ` · in the glass ${fmt(now.thetaGlassDeg)}°`}
              {` · BFP radius ${fmt(now.rBfpMm, 2)} mm`}
            </Typography>
            <Typography variant="caption" color="text.secondary" component="div" sx={{ mb: 1 }}>
              Ring radius {fmt(now.rx)} × {fmt(now.ry)} counts · scale from the {sourceLabel}
            </Typography>
            <Stack direction="row" spacing={1} sx={{ mb: 1, flexWrap: 'wrap' }}>
              <Button variant="contained" color="success" size="small" startIcon={<PlayArrowIcon />} onClick={startRing} disabled={!!busy}>
                Ring
              </Button>
              <Tooltip title="Hold the beam still at this NA, along the azimuth (0° = +x). NA 0 = epi on the axis.">
                <span>
                  <Button variant="outlined" size="small" startIcon={<GpsFixedIcon />} onClick={startSpot} disabled={!!busy}>
                    Spot
                  </Button>
                </span>
              </Tooltip>
              <TextField
                label="Azimuth °"
                size="small"
                type="number"
                value={azimuth}
                onChange={(e) => setAzimuth(parseFloat(e.target.value) || 0)}
                sx={{ width: 100 }}
              />
              <Button variant="contained" color="error" size="small" startIcon={<StopIcon />} onClick={stopAll}>
                Stop
              </Button>
            </Stack>
            <Stack direction="row" spacing={1} alignItems="center">
              <TextField
                label="Depth (nm)"
                size="small"
                type="number"
                value={depthInput}
                onChange={(e) => setDepthInput(e.target.value)}
                sx={{ width: 120 }}
              />
              <Button size="small" variant="outlined" onClick={ringAtDepth} disabled={!!busy || cfg.n_sample >= cfg.objective_na}>
                Ring at this depth
              </Button>
            </Stack>
          </Paper>

          {/* Centre */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="subtitle1" gutterBottom>Ring centre (galvo counts)</Typography>
            <Stack direction="row" spacing={2} alignItems="center">
              <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, 36px)', gap: 0.5 }}>
                <span />
                <IconButton size="small" aria-label="centre up" onClick={() => moveCentre(0, -nudge)}><ArrowUpwardIcon fontSize="small" /></IconButton>
                <span />
                <IconButton size="small" aria-label="centre left" onClick={() => moveCentre(-nudge, 0)}><ArrowBackIcon fontSize="small" /></IconButton>
                <span />
                <IconButton size="small" aria-label="centre right" onClick={() => moveCentre(nudge, 0)}><ArrowForwardIcon fontSize="small" /></IconButton>
                <span />
                <IconButton size="small" aria-label="centre down" onClick={() => moveCentre(0, nudge)}><ArrowDownwardIcon fontSize="small" /></IconButton>
                <span />
              </Box>
              <Box>
                <Typography variant="body2" data-testid="tirf-centre">x {cfg.centre_x} · y {cfg.centre_y}</Typography>
                <ToggleButtonGroup size="small" exclusive value={nudge} onChange={(e, v) => v && setNudge(v)} sx={{ mt: 0.5 }}>
                  {[1, 5, 20, 50].map((s) => <ToggleButton key={s} value={s}>{s}</ToggleButton>)}
                </ToggleButtonGroup>
              </Box>
            </Stack>
            <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
              <Tooltip title="Centre the ring on the pupil centre found with the BFP camera">
                <span>
                  <Button
                    size="small"
                    startIcon={<CenterFocusStrongIcon />}
                    disabled={!derived.pupil_centre_counts}
                    onClick={() => setCentre(derived.pupil_centre_counts.x, derived.pupil_centre_counts.y)}
                  >
                    Centre on pupil
                  </Button>
                </span>
              </Tooltip>
              <Button size="small" onClick={() => setCentre(2048, 2048)}>Reset 2048</Button>
            </Stack>
          </Paper>

          {/* BFP reference */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="subtitle1" gutterBottom>BFP reference camera</Typography>
            <FormControl size="small" fullWidth sx={{ mb: 1 }}>
              <InputLabel id="tirf-bfp-camera">BFP camera</InputLabel>
              <Select
                labelId="tirf-bfp-camera"
                label="BFP camera"
                value={cameras.includes(bfpCamera) ? bfpCamera : ''}
                onChange={(e) => setBfpCamera(e.target.value)}
              >
                <MenuItem value=""><em>none</em></MenuItem>
                {cameras.map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
              </Select>
            </FormControl>
            <Typography variant="body2">
              Pupil: {cfg.pupil ? `r ${fmt(cfg.pupil.r)} px at (${fmt(cfg.pupil.x)}, ${fmt(cfg.pupil.y)}), rms ${fmt(cfg.pupil.rms_px, 2)} px` : 'not marked'}
            </Typography>
            <Typography variant="body2">
              Galvo → BFP: {cfg.bfp_affine
                ? `rms ${fmt(cfg.bfp_affine.rms_px, 2)} px, ${fmt(derived.bfp_px_per_count_x, 3)} / ${fmt(derived.bfp_px_per_count_y, 3)} px per count, axes ${fmt(derived.bfp_axes_angle_deg)}°`
                : 'not calibrated'}
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              Scale: <b>{fmt(derived.counts_per_na_x)} × {fmt(derived.counts_per_na_y)} counts per NA</b> ({sourceLabel}) ·
              critical {fmt(derived.critical_counts_x)} · rim {fmt(derived.rim_counts_x)} counts
            </Typography>

            {clickMode === 'pupil' ? (
              <Stack direction="row" spacing={1}>
                <Button size="small" variant="contained" disabled={rimPoints.length < 3} onClick={fitPupil}>
                  Fit pupil ({rimPoints.length})
                </Button>
                <Button size="small" onClick={() => setRimPoints((p) => p.slice(0, -1))} disabled={!rimPoints.length}>Undo</Button>
                <Button size="small" onClick={() => { setClickMode(null); setRimPoints([]); }}>Cancel</Button>
              </Stack>
            ) : clickMode === 'calib' ? (
              <Stack direction="row" spacing={1}>
                <Typography variant="body2" sx={{ alignSelf: 'center' }}>
                  Spot {calIndex + 1}/{calSpots.length}: click on it
                </Typography>
                <Button size="small" onClick={() => advanceClickCalibration(null)}>Not visible</Button>
                <Button size="small" disabled={calPairs.length < 3} onClick={() => finishClickCalibration(calPairs)}>Finish</Button>
                <Button size="small" onClick={() => { setClickMode(null); setCalPairs([]); stopAll(); }}>Cancel</Button>
              </Stack>
            ) : (
              <Stack direction="row" spacing={1} sx={{ flexWrap: 'wrap', gap: 1 }}>
                <Tooltip title="Click 3 or more points on the pupil edge in the BFP image. A fluorescent layer on the coverslip shows a bright ring between the critical NA and the rim (supercritical-angle fluorescence); its outer edge is the rim.">
                  <span>
                    <Button size="small" variant="outlined" disabled={!liveCamera || !!busy} onClick={() => { setRimPoints([]); setClickMode('pupil'); }}>
                      Mark pupil rim
                    </Button>
                  </span>
                </Tooltip>
                <Tooltip title="Holds the beam still at 5 positions inside the pupil and finds the laser spot on the BFP camera">
                  <span>
                    <Button size="small" variant="outlined" disabled={!(bfpCamera || liveCamera) || !!busy} onClick={autoCalibrate}>
                      Auto-calibrate galvo → BFP
                    </Button>
                  </span>
                </Tooltip>
                <Tooltip title="The same 5 spots, but you click on each one">
                  <span>
                    <Button size="small" disabled={!liveCamera || !!busy} onClick={startClickCalibration}>Click-calibrate</Button>
                  </span>
                </Tooltip>
              </Stack>
            )}
            {busy === 'calib' && (
              <Stack direction="row" spacing={1} alignItems="center" sx={{ mt: 1 }}>
                <LinearProgress sx={{ flexGrow: 1 }} />
                <Button size="small" onClick={() => { abortRef.current = true; }}>Abort</Button>
              </Stack>
            )}
            <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
              <Button size="small" color="inherit" disabled={!cfg.pupil} onClick={() => clearCalibration('pupil', 'Pupil cleared')}>Clear pupil</Button>
              <Button size="small" color="inherit" disabled={!cfg.bfp_affine} onClick={() => clearCalibration('bfp_affine', 'Galvo → BFP calibration cleared')}>Clear mapping</Button>
              <Button size="small" color="inherit" disabled={cfg.critical_counts === null || cfg.critical_counts === undefined} onClick={() => clearCalibration('critical_counts', 'Sweep value cleared')}>Clear sweep value</Button>
            </Stack>
          </Paper>

          {/* Radius sweep */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="subtitle1" gutterBottom>
              <TimelineIcon sx={{ mr: 1, verticalAlign: 'middle', fontSize: 20 }} />
              Radius sweep (critical angle)
            </Typography>
            <Typography variant="caption" color="text.secondary" component="div" sx={{ mb: 1 }}>
              Steps the ring radius and records the mean intensity of the emission camera. The background
              drops where the beam passes the critical angle; that radius is the sample index in NA.
            </Typography>
            {sweepRange && (
              <Grid container spacing={1} sx={{ mb: 1 }}>
                {['from', 'to', 'step'].map((k) => (
                  <Grid item xs={4} key={k}>
                    <TextField
                      label={`${k} (counts)`}
                      size="small"
                      type="number"
                      value={sweepRange[k]}
                      onChange={(e) => setSweepRange((prev) => ({ ...prev, [k]: e.target.value }))}
                      fullWidth
                    />
                  </Grid>
                ))}
                <Grid item xs={6}>
                  <FormControl size="small" fullWidth>
                    <InputLabel id="tirf-sweep-camera">Camera</InputLabel>
                    <Select labelId="tirf-sweep-camera" label="Camera" value={cameras.includes(sweepCamera) ? sweepCamera : ''} onChange={(e) => { sweepCameraPicked.current = true; setSweepCamera(e.target.value); }}>
                      {cameras.map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
                    </Select>
                  </FormControl>
                </Grid>
                <Grid item xs={6}>
                  <TextField
                    label="Settle per step (ms)"
                    size="small"
                    type="number"
                    value={settleMs}
                    onChange={(e) => setSettleMs(Math.max(0, parseInt(e.target.value, 10) || 0))}
                    helperText="≥ 2 exposures"
                    fullWidth
                  />
                </Grid>
              </Grid>
            )}
            <Stack direction="row" spacing={1}>
              {busy === 'sweep' ? (
                <Button size="small" variant="contained" color="error" onClick={() => { abortRef.current = true; }}>Abort sweep</Button>
              ) : (
                <Button size="small" variant="contained" onClick={runSweep} disabled={!!busy || !sweepRange}>Run sweep</Button>
              )}
              <Button
                size="small"
                startIcon={<SaveIcon />}
                disabled={!!busy || sweepData.result?.critical_counts === null || sweepData.result?.critical_counts === undefined}
                onClick={saveSweep}
              >
                Use as scale
              </Button>
            </Stack>
            {busy === 'sweep' && <LinearProgress sx={{ mt: 1 }} />}
            {sweepData.radii.length > 1 && (
              <SweepPlot
                radii={sweepData.radii}
                signal={sweepData.signal}
                critical={sweepData.result?.critical_counts}
                expected={derived.critical_counts_x}
              />
            )}
            {sweepData.result && (
              <Typography variant="body2" data-testid="tirf-sweep-result">
                {sweepData.result.critical_counts !== null && sweepData.result.critical_counts !== undefined
                  ? `Critical radius ${fmt(sweepData.result.critical_counts)} counts (NA ${fmt(sweepData.result.critical_na, 3)} on the current scale)`
                  : `No critical radius: ${sweepData.result.reason}`}
              </Typography>
            )}
          </Paper>

          {/* Objective, sample, timing */}
          <Paper sx={{ p: 2 }}>
            <Typography variant="subtitle1" gutterBottom>Objective & sample</Typography>
            <Grid container spacing={1}>
              {SETTING_FIELDS.map(({ key, label, step }) => (
                <Grid item xs={6} key={key}>
                  <TextField
                    label={label}
                    size="small"
                    type="number"
                    value={editValue(key)}
                    inputProps={{ step }}
                    onChange={(e) => setEdits((prev) => ({ ...prev, [key]: e.target.value }))}
                    fullWidth
                  />
                </Grid>
              ))}
            </Grid>
            <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5 }}>
              f objective {fmt(derived.f_objective_mm, 3)} mm · pupil radius {fmt(derived.f_objective_mm * cfg.objective_na, 2)} mm
            </Typography>
            <Button size="small" startIcon={<SaveIcon />} sx={{ mt: 1 }} onClick={() => saveSettings(SETTING_FIELDS)}>
              Save
            </Button>

            <Typography variant="subtitle1" gutterBottom sx={{ mt: 2 }}>Ring timing</Typography>
            <Grid container spacing={1}>
              {TIMING_FIELDS.map(({ key, label, step }) => (
                <Grid item xs={key === 'trigger_every' ? 12 : 6} key={key}>
                  <TextField
                    label={label}
                    size="small"
                    type="number"
                    value={editValue(key)}
                    inputProps={{ step }}
                    onChange={(e) => setEdits((prev) => ({ ...prev, [key]: e.target.value }))}
                    fullWidth
                  />
                </Grid>
              ))}
            </Grid>
            <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5 }}>
              One ring every {fmt(derived.ring_period_us / 1000, 2)} ms, {fmt(derived.sample_us)} µs per point.
              Set the camera exposure to a whole number of rings so every frame sees full rings.
            </Typography>
            <Button size="small" startIcon={<SaveIcon />} sx={{ mt: 1 }} onClick={() => saveSettings(TIMING_FIELDS)}>
              Save timing
            </Button>
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

// Small line plot of the recent mean intensity
const Sparkline = ({ values }) => {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * 300},${55 - ((v - lo) / span) * 50}`).join(' ');
  return (
    <Box sx={{ mt: 0.5 }}>
      <svg viewBox="0 0 300 60" preserveAspectRatio="none" style={{ width: '100%', height: 60 }} data-testid="tirf-sparkline">
        <polyline points={pts} fill="none" stroke="#4fc3f7" strokeWidth={1.5} />
      </svg>
      <Typography variant="caption" color="text.secondary">{fmt(lo)} … {fmt(hi)}</Typography>
    </Box>
  );
};

// Signal against ring radius, with the critical radius found and the one expected
const SweepPlot = ({ radii, signal, critical, expected }) => {
  const W = 320;
  const H = 150;
  const pad = 28;
  const x0 = Math.min(...radii);
  const x1 = Math.max(...radii);
  const y0 = Math.min(...signal);
  const y1 = Math.max(...signal);
  const sx = (x) => pad + ((x - x0) / ((x1 - x0) || 1)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - y0) / ((y1 - y0) || 1)) * (H - 2 * pad);
  const pts = radii.map((r, i) => `${sx(r)},${sy(signal[i])}`).join(' ');
  const inRange = (v) => typeof v === 'number' && v >= x0 && v <= x1;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', marginTop: 8 }} data-testid="tirf-sweep-plot">
      <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="#888" />
      <line x1={pad} y1={pad} x2={pad} y2={H - pad} stroke="#888" />
      <polyline points={pts} fill="none" stroke="#4fc3f7" strokeWidth={1.5} />
      {inRange(expected) && (
        <line x1={sx(expected)} y1={pad} x2={sx(expected)} y2={H - pad} stroke="#ffa726" strokeDasharray="4 3" />
      )}
      {inRange(critical) && (
        <line x1={sx(critical)} y1={pad} x2={sx(critical)} y2={H - pad} stroke="#ff1744" strokeWidth={2} />
      )}
      <text x={pad} y={H - 8} fontSize={10} fill="#aaa">{fmt(x0, 0)}</text>
      <text x={W - pad} y={H - 8} fontSize={10} fill="#aaa" textAnchor="end">{fmt(x1, 0)} counts</text>
      <text x={2} y={pad - 6} fontSize={10} fill="#aaa">mean {fmt(y1, 0)}</text>
    </svg>
  );
};

export default GalvoTirfTab;
