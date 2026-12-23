// ./components/ExtendedLEDMatrixController.jsx
import {
  Alert,
  Box,
  Button,
  FormControl,
  Grid,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Slider,
  Switch,
  Tab,
  Tabs,
  Tooltip,
  Typography,
} from "@mui/material";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import { useEffect, useState } from "react";
import { useDispatch, useSelector } from "react-redux";

import {
  getLEDMatrixState,
  setCircleRadius,
  setDirection,
  setIntensity,
  setIsOn,
  setMode,
  setRingRadius,
} from "../state/slices/LEDMatrixSlice";
import { setNotification } from "../state/slices/NotificationSlice";

import apiLEDMatrixControllerGetLEDMatrices from "../backendapi/apiLEDMatrixControllerGetLEDMatrices";
import apiLEDMatrixControllerSetAllLED from "../backendapi/apiLEDMatrixControllerSetAllLED";
import apiLEDMatrixControllerSetCircle from "../backendapi/apiLEDMatrixControllerSetCircle";
import apiLEDMatrixControllerSetHalves from "../backendapi/apiLEDMatrixControllerSetHalves";
import apiLEDMatrixControllerSetRing from "../backendapi/apiLEDMatrixControllerSetRing";
import { useT } from "../i18n";

// Full-scale per-channel LED value and the overheating guard threshold.
// Above 70 % of full power the matrix firmware auto-switches off after 60 s
// to protect the LEDs, so we surface a warning as soon as any channel crosses
// this line.
const LED_FULL_SCALE = 255;
const OVERHEAT_FRACTION = 0.7;
const OVERHEAT_THRESHOLD = Math.round(LED_FULL_SCALE * OVERHEAT_FRACTION); // 179

/**
 * Reusable RGB illumination controls: a master "white" slider that drives all
 * three channels together, plus individual R / G / B sliders — mirroring the
 * LED-matrix Ring / DPC controls in the Experiment Designer. Also renders the
 * overheating warning when any channel exceeds 70 % of full power, unless the
 * LEDs have no such switch-off. `onCommit` gets the colour when a slider is let go.
 */
const RgbIntensityControls = ({ rgb, onChange, onCommit, switchesOff = true }) => {
  const t = useT();
  const { r, g, b } = rgb;
  const maxChannel = Math.max(r, g, b);
  const overheating = switchesOff && maxChannel > OVERHEAT_THRESHOLD;
  const percent = Math.round((maxChannel / LED_FULL_SCALE) * 100);

  const channels = [
    { key: "r", label: "R", color: "#e53935" },
    { key: "g", label: "G", color: "#43a047" },
    { key: "b", label: "B", color: "#1e88e5" },
  ];

  return (
    <Box sx={{ mb: 1 }}>
      {/* Master white / brightness slider — moves R, G and B together */}
      <Box sx={{ display: "flex", alignItems: "center", mb: 0.5 }}>
        <Typography variant="caption" sx={{ fontWeight: 500 }}>
          {t("Brightness (white) — {percent}%", { percent })}
        </Typography>
        <Tooltip
          title={t("Drives all three channels together for neutral white illumination. Use the individual R/G/B sliders below to tint the illumination.")}
          arrow
        >
          <InfoOutlinedIcon
            sx={{ fontSize: 14, ml: 0.5, color: "text.disabled", cursor: "help" }}
          />
        </Tooltip>
      </Box>
      <Slider
        value={maxChannel}
        min={0}
        max={LED_FULL_SCALE}
        step={1}
        onChange={(e, val) => onChange({ r: val, g: val, b: val })}
        onChangeCommitted={(e, val) => onCommit?.({ r: val, g: val, b: val })}
        sx={{ mb: 1.5 }}
      />

      {/* Per-channel RGB sliders */}
      <Typography variant="caption" sx={{ fontWeight: 500, display: "block", mb: 0.5 }}>
        {t("RGB Intensity (0–{ledFullScale})", { ledFullScale: LED_FULL_SCALE })}
      </Typography>
      {channels.map(({ key, label, color }) => (
        <Box
          key={key}
          sx={{ display: "flex", alignItems: "center", gap: 1.5, mb: 0.5 }}
        >
          <Typography sx={{ width: 18, fontWeight: 700, color }}>{label}</Typography>
          <Slider
            value={rgb[key]}
            min={0}
            max={LED_FULL_SCALE}
            step={1}
            onChange={(e, val) => onChange({ ...rgb, [key]: val })}
            onChangeCommitted={(e, val) => onCommit?.({ ...rgb, [key]: val })}
            sx={{ flex: 1, color }}
          />
          <Typography
            variant="body2"
            sx={{ minWidth: "44px", textAlign: "right", fontWeight: 500 }}
          >
            {rgb[key]}
          </Typography>
        </Box>
      ))}

      {overheating && (
        <Alert severity="warning" sx={{ mt: 1.5 }}>
          {t("Above {overheatFraction}% of full power ({overheatThreshold}/{ledFullScale}) the LED matrix automatically switches off after 60 s to prevent overheating. Lower the intensity for continuous illumination.", { overheatFraction: Math.round(OVERHEAT_FRACTION * 100), overheatThreshold: OVERHEAT_THRESHOLD, ledFullScale: LED_FULL_SCALE })}
        </Alert>
      )}
    </Box>
  );
};

/** A light strip, e.g. the one of the overview camera: on or off, in one colour. */
const LightStripPanel = ({ strip }) => {
  const dispatch = useDispatch();
  const lit = !!strip.rgb?.some((v) => v > 0);
  const [on, setOn] = useState(lit);
  const [rgb, setRgb] = useState(() => {
    const [r, g, b] = lit ? strip.rgb : [LED_FULL_SCALE, LED_FULL_SCALE, LED_FULL_SCALE];
    return { r, g, b };
  });

  const send = (nextOn, { r, g, b }) =>
    apiLEDMatrixControllerSetAllLED({
      state: nextOn ? 1 : 0,
      intensity_r: nextOn ? r : 0,
      intensity_g: nextOn ? g : 0,
      intensity_b: nextOn ? b : 0,
      getReturn: true,
      ledMatrixName: strip.name,
    })
      .then(() => setOn(nextOn))
      .catch((e) =>
        dispatch(
          setNotification({
            message: e?.response?.data?.detail || `${strip.name}: ${e?.message}`,
            type: "error",
          })
        )
      );

  return (
    <Paper style={{ padding: "20px", marginTop: "20px" }}>
      <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", mb: 1 }}>
        <Typography variant="h6">{strip.name}</Typography>
        <Switch
          checked={on}
          onChange={(e) => send(e.target.checked, rgb)}
          inputProps={{ "aria-label": `${strip.name} on` }}
        />
      </Box>
      <RgbIntensityControls
        rgb={rgb}
        onChange={setRgb}
        onCommit={(next) => on && send(true, next)}
        switchesOff={false}
      />
    </Paper>
  );
};

const LEDMatrixPanel = ({ name, title }) => {
  const t = useT();
  const dispatch = useDispatch();
  const LEDMatrixState = useSelector(getLEDMatrixState);

  const [activeTab, setActiveTab] = useState(0);
  const handleTabChange = (event, newValue) => {
    setActiveTab(newValue);
  };

  // Shared RGB illumination colour (the matrix emits one physical colour at a
  // time, so a single triplet is reused across every pattern). Seeded from the
  // legacy scalar intensity so existing behaviour (neutral white) is preserved.
  const initialLevel = LEDMatrixState.intensity ?? LED_FULL_SCALE;
  const [rgb, setRgb] = useState({
    r: initialLevel,
    g: initialLevel,
    b: initialLevel,
  });

  // Pattern-specific parameters
  const [halvesDirection, setHalvesDirection] = useState(LEDMatrixState.direction);
  const [ringRadius, setLocalRingRadius] = useState(LEDMatrixState.ringRadius);
  const [circleRadius, setLocalCircleRadius] = useState(LEDMatrixState.circleRadius);
  const [allState, setAllState] = useState(LEDMatrixState.isOn ? 1 : 0);

  // Effective scalar intensity (kept in sync with Redux for compatibility with
  // consumers that still read the single-value intensity).
  const scalarIntensity = Math.max(rgb.r, rgb.g, rgb.b);

  const handleRgbChange = (next) => {
    setRgb(next);
    dispatch(setIntensity(Math.max(next.r, next.g, next.b)));
  };

  // Common RGB payload forwarded to every pattern endpoint.
  const rgbPayload = () => ({
    ledMatrixName: name,
    intensity: scalarIntensity,
    intensity_r: rgb.r,
    intensity_g: rgb.g,
    intensity_b: rgb.b,
  });

  // Button handlers
  const handleSetHalves = () => {
    dispatch(setMode("halves"));
    dispatch(setDirection(halvesDirection));

    apiLEDMatrixControllerSetHalves({ ...rgbPayload(), direction: halvesDirection })
      .then((data) => console.log("Halves set", data))
      .catch((error) => console.error("Error setting halves:", error));
  };

  const handleSetRing = () => {
    dispatch(setMode("ring"));
    dispatch(setRingRadius(ringRadius));

    apiLEDMatrixControllerSetRing({ ...rgbPayload(), ringRadius })
      .then((data) => console.log("Ring set", data))
      .catch((error) => console.error("Error setting ring:", error));
  };

  const handleSetCircle = () => {
    dispatch(setMode("circle"));
    dispatch(setCircleRadius(circleRadius));

    apiLEDMatrixControllerSetCircle({ ...rgbPayload(), circleRadius })
      .then((data) => console.log("Circle set", data))
      .catch((error) => console.error("Error setting circle:", error));
  };

  const handleSetAll = () => {
    dispatch(setMode("all"));
    dispatch(setIsOn(allState === 1));

    apiLEDMatrixControllerSetAllLED({
      ...rgbPayload(),
      ...(allState === 1 ? {} : { intensity: 0, intensity_r: 0, intensity_g: 0, intensity_b: 0 }),
      state: allState,
      getReturn: true,
    })
      .then((data) => console.log("All LED set", data))
      .catch((error) => console.error("Error setting all LED:", error));
  };

  return (
    <Paper style={{ padding: "20px", marginTop: "20px" }}>
      <Typography variant="h6">{title}</Typography>
      <Tabs
        value={activeTab}
        onChange={handleTabChange}
        style={{ marginBottom: "20px" }}
      >
        <Tab label={t("Halves")} />
        <Tab label={t("Ring")} />
        <Tab label={t("Circle")} />
        <Tab label={t("All")} />
      </Tabs>

      {activeTab === 0 && (
        <Grid container spacing={2}>
          <Grid item xs={12}>
            <img
              src={`${process.env.PUBLIC_URL}/assets/illumination_halves.png`}
              alt={t("Halves")}
              style={{ maxHeight: "180px" }}
            />
          </Grid>
          <Grid item xs={12} sm={6}>
            <FormControl fullWidth>
              <InputLabel>{t("Direction")}</InputLabel>
              <Select
                value={halvesDirection}
                label={t("Direction")}
                onChange={(e) => setHalvesDirection(e.target.value)}
              >
                <MenuItem value="top">{t("Top")}</MenuItem>
                <MenuItem value="bottom">{t("Bottom")}</MenuItem>
                <MenuItem value="left">{t("Left side")}</MenuItem>
                <MenuItem value="right">{t("Right side")}</MenuItem>
              </Select>
            </FormControl>
          </Grid>
          <Grid item xs={12}>
            <RgbIntensityControls rgb={rgb} onChange={handleRgbChange} />
          </Grid>
          <Grid item xs={12}>
            <Button variant="contained" onClick={handleSetHalves} fullWidth>
              {t("Set Halves")}
            </Button>
          </Grid>
        </Grid>
      )}

      {activeTab === 1 && (
        <Grid container spacing={2}>
          <Grid item xs={12}>
            <img
              src={`${process.env.PUBLIC_URL}/assets/illumination_ring.png`}
              alt={t("Ring")}
              style={{ maxHeight: "180px" }}
            />
          </Grid>
          <Grid item xs={12} sm={6}>
            <Typography variant="caption" sx={{ fontWeight: 500 }}>
              {t("Ring Radius")}
            </Typography>
            <Slider
              value={ringRadius}
              min={0}
              max={8}
              step={1}
              marks
              valueLabelDisplay="auto"
              onChange={(e, val) => setLocalRingRadius(val)}
            />
          </Grid>
          <Grid item xs={12}>
            <RgbIntensityControls rgb={rgb} onChange={handleRgbChange} />
          </Grid>
          <Grid item xs={12}>
            <Button variant="contained" onClick={handleSetRing} fullWidth>
              {t("Set Ring")}
            </Button>
          </Grid>
        </Grid>
      )}

      {activeTab === 2 && (
        <Grid container spacing={2}>
          <Grid item xs={12}>
            <img
              src={`${process.env.PUBLIC_URL}/assets/illumination_circle.png`}
              alt={t("Circle")}
              style={{ maxHeight: "180px" }}
            />
          </Grid>
          <Grid item xs={12} sm={6}>
            <Typography variant="caption" sx={{ fontWeight: 500 }}>
              {t("Circle Radius")}
            </Typography>
            <Slider
              value={circleRadius}
              min={0}
              max={8}
              step={1}
              marks
              valueLabelDisplay="auto"
              onChange={(e, val) => setLocalCircleRadius(val)}
            />
          </Grid>
          <Grid item xs={12}>
            <RgbIntensityControls rgb={rgb} onChange={handleRgbChange} />
          </Grid>
          <Grid item xs={12}>
            <Button variant="contained" onClick={handleSetCircle} fullWidth>
              {t("Set Circle")}
            </Button>
          </Grid>
        </Grid>
      )}

      {activeTab === 3 && (
        <Grid container spacing={2}>
          <Grid item xs={12}>
            <img
              src={`${process.env.PUBLIC_URL}/assets/illumination_circle.png`}
              alt={t("All")}
              style={{ maxHeight: "180px" }}
            />
          </Grid>
          <Grid item xs={12} sm={6}>
            <FormControl fullWidth>
              <InputLabel>{t("State")}</InputLabel>
              <Select
                value={allState}
                label={t("State")}
                onChange={(e) => setAllState(e.target.value)}
              >
                <MenuItem value={1}>{t("On")}</MenuItem>
                <MenuItem value={0}>{t("Off")}</MenuItem>
              </Select>
            </FormControl>
          </Grid>
          {allState === 1 && (
            <Grid item xs={12}>
              <RgbIntensityControls rgb={rgb} onChange={handleRgbChange} />
            </Grid>
          )}
          <Grid item xs={12}>
            <Button variant="contained" onClick={handleSetAll} fullWidth>
              {t("Set All")}
            </Button>
          </Grid>
        </Grid>
      )}
    </Paper>
  );
};

/** One panel per LED matrix of the setup. */
const ExtendedLEDMatrixController = () => {
  const t = useT();
  const [matrices, setMatrices] = useState([]);
  useEffect(() => {
    apiLEDMatrixControllerGetLEDMatrices()
      .then(setMatrices)
      .catch(() => setMatrices([{}])); // an older backend: its one matrix, without a name
  }, []);

  return matrices.map((m) =>
    m.isStrip ? (
      <LightStripPanel key={m.name} strip={m} />
    ) : (
      <LEDMatrixPanel
        key={m.name || "lamp"}
        name={m.name}
        title={matrices.length > 1 ? m.name : t("LED Matrix Controller")}
      />
    )
  );
};

export default ExtendedLEDMatrixController;
