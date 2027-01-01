// Telescope (docs/TELESCOPE.md): a DWARFLAB DWARF 3 smart telescope, or the simulated mount.
// The pictures of its tele and wide camera, a pad that moves the mount for as long as it is
// held, focus, and GoTo: the telescope turns to a place in the sky and follows it.
//
// A jog lives from being asked for again: the pad repeats it three times per holdS, and the
// backend stops the mount when the calls stop coming (a closed tab, a lost connection).
// The way the pad reads a direction is Dwarfium's (CameraJoystick.tsx): the angle of the
// drag, counter-clockwise from the right, and its length as the speed.
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  Grid,
  MenuItem,
  Paper,
  Slider,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import { useSelector } from "react-redux";

import * as connectionSettingsSlice from "../state/slices/ConnectionSettingsSlice.js";
import apiSettingsControllerGetDetectorNames from "../backendapi/apiSettingsControllerGetDetectorNames";
import {
  apiTelescopeFocus,
  apiTelescopeGetStatus,
  apiTelescopeGoto,
  apiTelescopeJog,
  apiTelescopeStop,
  apiTelescopeStopGoto,
} from "../backendapi/apiTelescopeController";

// A few bright targets to start with: [name, right ascension in hours, declination in
// degrees] (J2000). Dwarfium's catalogues are the place to take a full list from.
const TARGETS = [
  ["Polaris", 2.5303, 89.264],
  ["Vega", 18.6156, 38.784],
  ["Arcturus", 14.261, 19.182],
  ["Capella", 5.2782, 45.998],
  ["M31 Andromeda Galaxy", 0.7123, 41.269],
  ["M33 Triangulum Galaxy", 1.5641, 30.66],
  ["M45 Pleiades", 3.79, 24.117],
  ["M42 Orion Nebula", 5.5881, -5.391],
  ["M81 Bode's Galaxy", 9.9259, 69.065],
  ["M51 Whirlpool Galaxy", 13.498, 47.195],
  ["M13 Hercules Cluster", 16.6948, 36.46],
  ["M8 Lagoon Nebula", 18.0603, -24.387],
  ["M57 Ring Nebula", 18.8931, 33.029],
  ["M27 Dumbbell Nebula", 19.9934, 22.721],
];
const PAD_RADIUS = 70; // px
const PAD_DEAD = 0.15; // of the radius: nothing moves this close to the middle
const PAD_EVERY_MS = 150; // a new direction reaches the mount this fast
const PLACE_KEY = "imswitch.telescope.place";

const errorText = (e) => {
  const detail = e?.response?.data?.detail;
  return detail?.message || (typeof detail === "string" ? detail : null) || e?.message || String(e);
};

// begin(fn) calls fn now and then every everyMs until end(); never two calls at once.
function useRepeat(everyMs) {
  const timer = useRef(null);
  const busy = useRef(false);
  const end = useCallback(() => {
    clearInterval(timer.current);
    timer.current = null;
  }, []);
  const begin = useCallback(
    (fn) => {
      const call = async () => {
        if (busy.current) return;
        busy.current = true;
        try {
          await fn();
        } finally {
          busy.current = false;
        }
      };
      end();
      call();
      timer.current = setInterval(call, everyMs);
    },
    [everyMs, end],
  );
  useEffect(() => end, [end]);
  return [begin, end];
}

// Where the pad is held, in px from its middle (y up), as what to ask of the mount: the
// angle in degrees counter-clockwise from the right, and the speed, 0 in the middle.
export function padVector(x, y, maxSpeed) {
  const length = Math.min(1, Math.hypot(x, y) / PAD_RADIUS);
  const radians = Math.atan2(y, x);
  return {
    length,
    radians,
    angle: ((radians * 180) / Math.PI + 360) % 360,
    speed: length < PAD_DEAD
      ? 0 : Math.max(0.02, ((length - PAD_DEAD) / (1 - PAD_DEAD)) * maxSpeed),
  };
}

const capture = (e) => {
  try {
    e.currentTarget.setPointerCapture(e.pointerId); // letting go outside still arrives
  } catch {
    // a pointer the browser does not know: the pad works without the capture
  }
};

// Round pad: drag from the middle, the mount moves that way; let go, it stops.
function JogPad({ maxSpeed, everyMs, onJog, onStop, disabled }) {
  const pad = useRef(null);
  const vector = useRef(null); // {angle, speed} while the pad is held; speed 0 in the middle
  const moving = useRef(false);
  const [knob, setKnob] = useState({ x: 0, y: 0 });
  const [begin, end] = useRepeat(Math.min(everyMs, PAD_EVERY_MS));

  const read = (e) => {
    const box = pad.current.getBoundingClientRect();
    const held = padVector(
      e.clientX - (box.left + box.width / 2),
      box.top + box.height / 2 - e.clientY, // up is positive
      maxSpeed,
    );
    const reach = held.length * PAD_RADIUS;
    setKnob({ x: Math.cos(held.radians) * reach, y: -Math.sin(held.radians) * reach });
    vector.current = held;
  };
  const send = () => {
    const now = vector.current;
    if (now?.speed) {
      moving.current = true;
      return onJog(now.angle, now.speed);
    }
    if (moving.current) {
      moving.current = false;
      return onStop(); // back in the middle while still held
    }
    return undefined;
  };
  const press = (e) => {
    if (disabled) return;
    capture(e);
    read(e);
    begin(send);
  };
  const release = () => {
    if (!vector.current) return;
    vector.current = null;
    end();
    setKnob({ x: 0, y: 0 });
    if (moving.current) onStop();
    moving.current = false;
  };
  // leaving the page while the pad is held
  useEffect(() => () => moving.current && onStop(), [onStop]);

  return (
    <Box
      ref={pad}
      role="application"
      aria-label="Jog pad: drag to move the mount"
      onPointerDown={press}
      onPointerMove={(e) => vector.current && read(e)}
      onPointerUp={release}
      onPointerCancel={release}
      sx={{
        width: 2 * PAD_RADIUS + 40, height: 2 * PAD_RADIUS + 40, borderRadius: "50%",
        border: 2, borderColor: "divider", bgcolor: "action.hover", position: "relative",
        touchAction: "none", userSelect: "none", cursor: disabled ? "not-allowed" : "grab",
        opacity: disabled ? 0.5 : 1, flexShrink: 0,
      }}
    >
      <Box
        sx={{
          width: 40, height: 40, borderRadius: "50%", bgcolor: "primary.main",
          position: "absolute", left: "50%", top: "50%", pointerEvents: "none",
          transform: `translate(calc(-50% + ${knob.x}px), calc(-50% + ${knob.y}px))`,
        }}
      />
    </Box>
  );
}

// A button for as long as it is held: onHold now and every everyMs, onRelease once.
function HoldButton({ everyMs, onHold, onRelease, children, ...props }) {
  const held = useRef(false);
  const [begin, end] = useRepeat(everyMs);
  const release = () => {
    if (!held.current) return;
    held.current = false;
    end();
    onRelease();
  };
  useEffect(() => () => held.current && onRelease(), [onRelease]);
  return (
    <Button {...props} sx={{ touchAction: "none" }}
      onPointerDown={(e) => {
        capture(e);
        held.current = true;
        begin(onHold);
      }}
      onPointerUp={release} onPointerCancel={release}>
      {children}
    </Button>
  );
}

const savedPlace = () => {
  try {
    return JSON.parse(localStorage.getItem(PLACE_KEY)) || {};
  } catch {
    return {};
  }
};

export default function TelescopeController() {
  const connection = useSelector(connectionSettingsSlice.getConnectionSettingsState);
  const [status, setStatus] = useState(null);
  const [missing, setMissing] = useState(false); // the setup has no telescope block
  const [error, setError] = useState("");
  const [cameras, setCameras] = useState([]);
  const [camera, setCamera] = useState("");
  const [crosshair, setCrosshair] = useState(true);
  const [maxSpeed, setMaxSpeed] = useState(0.3);
  const [target, setTarget] = useState(TARGETS[0][0]);
  const [ra, setRa] = useState(String(TARGETS[0][1]));
  const [dec, setDec] = useState(String(TARGETS[0][2]));
  const [place, setPlace] = useState(savedPlace);
  const [nearSun, setNearSun] = useState(false);

  const holdMs = Math.max(450, 1000 * (status?.holdS || 1));

  // every call answers the status; an error is shown until the next call that works
  const run = useCallback(async (call) => {
    try {
      setStatus(await call());
      setError("");
    } catch (e) {
      setError(errorText(e));
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const now = await apiTelescopeGetStatus();
        if (alive) setStatus(now);
      } catch (e) {
        if (alive && e?.response?.status === 404) setMissing(true);
      }
    };
    poll();
    const timer = setInterval(poll, 1000);
    apiSettingsControllerGetDetectorNames()
      .then((names) => {
        if (!alive || !Array.isArray(names)) return;
        setCameras(names);
        setCamera((current) => current || names[0] || "");
      })
      .catch(() => {});
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  // the place of the setup, until one was typed here
  useEffect(() => {
    if (status?.location && place.lon === undefined && place.lat === undefined)
      setPlace({ lon: String(status.location.lon), lat: String(status.location.lat) });
  }, [status?.location, place.lon, place.lat]);

  const changePlace = (key) => (e) => {
    const next = { ...place, [key]: e.target.value };
    setPlace(next);
    localStorage.setItem(PLACE_KEY, JSON.stringify(next));
  };
  const chooseTarget = (e) => {
    setTarget(e.target.value);
    const found = TARGETS.find(([name]) => name === e.target.value);
    if (found) {
      setRa(String(found[1]));
      setDec(String(found[2]));
    }
  };
  const goTo = () =>
    run(() =>
      apiTelescopeGoto({
        ra: Number(ra), dec: Number(dec), name: target === "custom" ? "" : target,
        lon: place.lon === "" ? undefined : place.lon, lat: place.lat === "" ? undefined : place.lat,
        nearSun,
      }),
    );
  const stop = useCallback(() => run(apiTelescopeStop), [run]);
  const jog = useCallback((angle, speed) => run(() => apiTelescopeJog(angle, speed)), [run]);

  if (missing)
    return (
      <Alert severity="info" sx={{ m: 2 }}>
        This setup has no telescope. Add a "telescope" block to the setup file
        (docs/TELESCOPE.md; example_dwarf3_telescope.json).
      </Alert>
    );

  const connected = Boolean(status?.connected);
  const stream = camera
    ? `${connection.ip}:${connection.apiPort}/imswitch/api/LiveViewController/mjpeg_stream` +
      `?startStream=true&detectorName=${encodeURIComponent(camera)}`
    : null;
  const sky = status?.sky;
  const line = { position: "absolute", bgcolor: "rgba(255, 80, 80, 0.8)", pointerEvents: "none" };

  return (
    <Grid container spacing={2} sx={{ p: 2 }}>
      <Grid item xs={12} md={8}>
        <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }} flexWrap="wrap">
          <ToggleButtonGroup size="small" exclusive value={camera}
            onChange={(_, name) => name && setCamera(name)} aria-label="Camera">
            {cameras.map((name) => <ToggleButton key={name} value={name}>{name}</ToggleButton>)}
          </ToggleButtonGroup>
          <ToggleButton size="small" value="crosshair" selected={crosshair}
            onChange={() => setCrosshair(!crosshair)}>Crosshair</ToggleButton>
        </Stack>
        <Box sx={{ position: "relative", bgcolor: "#000", aspectRatio: "16 / 9", width: "100%" }}>
          {stream && (
            <img key={stream} src={stream} alt={`Live picture of ${camera}`}
              style={{ width: "100%", height: "100%", objectFit: "contain", display: "block" }} />
          )}
          {crosshair && (
            <>
              <Box sx={{ ...line, left: "50%", top: "40%", width: "1px", height: "20%" }} />
              <Box sx={{ ...line, top: "50%", left: "44%", height: "1px", width: "12%" }} />
            </>
          )}
        </Box>
      </Grid>

      <Grid item xs={12} md={4}>
        <Stack spacing={2}>
          <Paper variant="outlined" sx={{ p: 2 }}>
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
              <Chip size="small" color={connected ? "success" : "error"}
                label={connected ? "Connected" : "Not connected"} />
              {status?.driver === "mock" && <Chip size="small" label="Simulated mount" />}
              {status?.control === false && (
                <Chip size="small" color="warning" label="Another app has control" />
              )}
              {status?.moving && <Chip size="small" color="primary" label="Moving" />}
              {status?.focusing && <Chip size="small" color="primary" label="Focusing" />}
              {sky && (
                <Chip size="small" color={sky.phase === "tracking" ? "success" : "primary"}
                  label={`${sky.target || "Target"}: ${sky.phase}, ${sky.state}`} />
              )}
            </Stack>
            {status?.position && (
              <Typography variant="body2" sx={{ mt: 1 }}>
                Azimuth {status.position.az.toFixed(2)}°, altitude {status.position.alt.toFixed(2)}°
              </Typography>
            )}
            {!connected && status?.error && (
              <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                {status.error}
              </Typography>
            )}
            {error && <Alert severity="error" sx={{ mt: 1 }} onClose={() => setError("")}>{error}</Alert>}
          </Paper>

          <Paper variant="outlined" sx={{ p: 2 }}>
            <Typography variant="subtitle2" gutterBottom>Move</Typography>
            <Stack direction="row" spacing={2} alignItems="center">
              <JogPad maxSpeed={maxSpeed} everyMs={holdMs / 3} onJog={jog} onStop={stop}
                disabled={!connected} />
              <Stack spacing={1} sx={{ flex: 1, minWidth: 0 }}>
                <Typography variant="body2">Fastest: {Math.round(maxSpeed * 100)} %</Typography>
                <Slider value={maxSpeed} min={0.05} max={1} step={0.05} aria-label="Fastest speed"
                  onChange={(_, value) => setMaxSpeed(value)} />
                <Button variant="contained" color="error" onClick={stop}>Stop</Button>
              </Stack>
            </Stack>
            <Typography variant="caption" color="text.secondary">
              Drag the pad and hold: the mount moves that way and stops when you let go. Never
              point at the Sun without the solar filters.
            </Typography>
          </Paper>

          <Paper variant="outlined" sx={{ p: 2 }}>
            <Typography variant="subtitle2" gutterBottom>
              Focus{status?.focus != null ? `: ${status.focus}` : ""}
            </Typography>
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
              {[0, 1].map((direction) => (
                <Button key={`step${direction}`} variant="outlined" disabled={!connected}
                  onClick={() => run(() => apiTelescopeFocus(direction))}>
                  Step {direction ? "+" : "−"}
                </Button>
              ))}
              {[0, 1].map((direction) => (
                <HoldButton key={`run${direction}`} variant="outlined" disabled={!connected}
                  everyMs={holdMs / 3} onRelease={stop}
                  onHold={() => run(() => apiTelescopeFocus(direction, true))}>
                  Hold {direction ? "+" : "−"}
                </HoldButton>
              ))}
            </Stack>
          </Paper>

          <Paper variant="outlined" sx={{ p: 2 }}>
            <Typography variant="subtitle2" gutterBottom>GoTo and follow</Typography>
            <Stack spacing={1.5}>
              <TextField select size="small" label="Target" value={target} onChange={chooseTarget}>
                {TARGETS.map(([name]) => <MenuItem key={name} value={name}>{name}</MenuItem>)}
                <MenuItem value="custom">Other place</MenuItem>
              </TextField>
              <Stack direction="row" spacing={1}>
                <TextField size="small" label="RA (hours)" value={ra}
                  onChange={(e) => { setRa(e.target.value); setTarget("custom"); }} />
                <TextField size="small" label="Dec (degrees)" value={dec}
                  onChange={(e) => { setDec(e.target.value); setTarget("custom"); }} />
              </Stack>
              <Stack direction="row" spacing={1}>
                <TextField size="small" label="Longitude (° east)" value={place.lon ?? ""}
                  onChange={changePlace("lon")} />
                <TextField size="small" label="Latitude (° north)" value={place.lat ?? ""}
                  onChange={changePlace("lat")} />
              </Stack>
              <FormControlLabel
                control={<Checkbox size="small" checked={nearSun}
                  onChange={(e) => setNearSun(e.target.checked)} />}
                label="Solar filters are on (allow places near the Sun)" />
              <Stack direction="row" spacing={1}>
                <Button variant="contained" disabled={!connected} onClick={goTo}>GoTo</Button>
                <Button variant="outlined" disabled={!connected || !sky}
                  onClick={() => run(apiTelescopeStopGoto)}>Stop following</Button>
              </Stack>
              <Typography variant="caption" color="text.secondary">
                The telescope focuses and calibrates itself first if it has to (minutes, and it
                turns all around), then turns to the target and follows it.
              </Typography>
            </Stack>
          </Paper>
        </Stack>
      </Grid>
    </Grid>
  );
}
