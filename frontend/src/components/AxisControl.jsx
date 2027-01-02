import React, { useState } from "react";
import useMotorSteps, { formatUm } from "../hooks/useMotorSteps";
import {
  Card,
  CardContent,
  Typography,
  TextField,
  Button,
  Grid,
  Box,
  Chip,
  Stack,
  Divider,
  Paper,
  Tooltip,
  IconButton,
  Alert,
} from "@mui/material";
import {
  Add,
  Remove,
  Home,
  Stop,
  Speed,
  Edit,
  Check,
  Close,
} from "@mui/icons-material";
import * as positionSlice from "../state/slices/PositionSlice.js";
import { useSelector, useDispatch, useStore } from "react-redux";
import useStageAxes from "../hooks/useStageAxes";
import SpeedField from "./SpeedField";
import { speedText } from "../utils/motorSpeed.js";
import { useT } from "../i18n";

// Unsafe motor-speed band (steps/s): in this range the stepper tends to lose
// steps on the FRAME stage. Speeds at/below SPEED_WARN_MIN or at/above
// SPEED_WARN_MAX run cleanly. The value stays editable - we only warn.
const SPEED_WARN_MIN = 20000;
const SPEED_WARN_MAX = 75000;

/** Where an axis stands, as text. By itself: while the stage moves, only this is drawn again. */
const AxisPosition = ({ axis }) => {
  const position = useSelector((state) => positionSlice.getPositionState(state)[axis.toLowerCase()]);
  return (position || 0).toFixed(2); // a motor step is a fraction of a µm
};

/**
 * ImprovedAxisControl - Consolidated position display with multi-purpose editing
 */
const ImprovedAxisControl = ({ hostIP, hostPort }) => {
  const t = useT();
  const dispatch = useDispatch();
  const { name: positionerName, axes } = useStageAxes();
  // Kept in Redux (persisted): it used to be 20000 again after leaving the page.
  // A browser that stored the positions before this existed has none yet.
  const globalSpeed =
    useSelector((state) => positionSlice.getPositionState(state).globalSpeed) ?? positionSlice.DEFAULT_SPEED;
  const [editingAxis, setEditingAxis] = useState(null); // Which axis position is being edited
  const [tempPositions, setTempPositions] = useState({}); // Temporary values during editing

  const store = useStore();

  // Get step sizes from Redux (persisted)
  const stepSizes = useSelector((state) => positionSlice.getPositionState(state).stepSizes) || {
    X: 100,
    Y: 100,
    Z: 10,
    A: 10,
  };

  // Quick step sizes options
  const { motorSteps } = useMotorSteps();
  // One speed in motor steps/s for all axes, shown in mm/s of the first. An axis with another step is
  // faster or slower then, and says so.
  const stepUm = motorSteps[axes[0]];
  const otherSpeeds = axes
    .filter((axis) => stepUm && motorSteps[axis] && motorSteps[axis] !== stepUm)
    .map((axis) => `${axis}: ${speedText(t, globalSpeed, motorSteps[axis])}`)
    .join(", ");
  const stepOptions = (axis) => {
    const smallest = motorSteps[axis]; // one step of the motor
    return [
      ...(smallest ? [{ value: smallest, label: `${formatUm(smallest)}µm`, color: "info" }] : []),
      { value: 1, label: "1µm", color: "info" },
      { value: 10, label: "10µm", color: "primary" },
      { value: 100, label: "100µm", color: "secondary" },
      { value: 1000, label: "1000µm", color: "success" },
      { value: 10000, label: "10000µm", color: "warning" },
    ].filter(({ value }, i) => i === 0 || !smallest || value > 1.5 * smallest);
  };

  // Update step size for a specific axis (persisted in Redux)
  const setStepSize = (axis, value) => {
    dispatch(positionSlice.setStepSize({ axis, value }));
  };

  const call = async (url) => {
    try {
      await fetch(url);
    } catch (e) {
      console.error(e);
    }
  };

  const base = `${hostIP}:${hostPort}/imswitch/api/PositionerController`;

  const moveAxis = (axis, distance) =>
    call(
      `${base}/movePositioner?positionerName=${positionerName}` +
        `&axis=${axis}&dist=${distance}&isAbsolute=false&isBlocking=false&speed=${globalSpeed}`,
    );

  const moveAxisAbs = (axis, target) =>
    call(
      `${base}/movePositioner?positionerName=${positionerName}` +
        `&axis=${axis}&dist=${target}&isAbsolute=true&isBlocking=false&speed=${globalSpeed}`,
    );

  const homeAxis = (axis) =>
    call(
      `${base}/homeAxis?positionerName=${positionerName}` +
        `&axis=${axis}&isBlocking=false`,
    );

  const stopAxis = (axis) =>
    call(`${base}/stopAxis?positionerName=${positionerName}&axis=${axis}`);

  // HOME ALL runs the collision-safe global homing procedure (Z first, lift Z
  // clear of the bottom, then X/Y, then restore Z) instead of homing each axis
  // in arbitrary order. Progress is visible in FRAME Settings > Frame Homing.
  const homeAll = () =>
    call(
      `${base}/startFrameHoming?positionerName=${positionerName}&isBlocking=false`,
    );

  const stopAll = () => call(`${base}/stopAllAxes`); // of the first stage, the one shown here

  // Position editing functions
  const startEditing = (axis) => {
    setEditingAxis(axis);
    const position = positionSlice.getPositionState(store.getState())[axis.toLowerCase()];
    setTempPositions({ ...tempPositions, [axis]: position || 0 });
  };

  const cancelEditing = () => {
    setEditingAxis(null);
    setTempPositions({});
  };

  const confirmMove = () => {
    if (editingAxis && tempPositions[editingAxis] !== undefined) {
      moveAxisAbs(editingAxis, tempPositions[editingAxis]);
      setEditingAxis(null);
      setTempPositions({});
    }
  };

  const updateTempPosition = (axis, value) => {
    setTempPositions({ ...tempPositions, [axis]: value });
  };

  return (
    <Card sx={{ minWidth: 300 }}>
      <CardContent>
        {/* Consolidated Position Display with Multi-Purpose Editing */}
        <Paper
          sx={{
            p: 2,
            mb: 2,
            bgcolor: (theme) =>
              theme.palette.mode === "dark" ? "grey.800" : "grey.100",
            color: (theme) =>
              theme.palette.mode === "dark" ? "common.white" : "text.primary",
          }}
        >
          <Typography
            variant="subtitle2"
            sx={{
              mb: 1,
              color: (theme) =>
                theme.palette.mode === "dark"
                  ? "success.light"
                  : "success.dark",
            }}
          >
            {t("POSITION CONTROL (µm) - Click to Edit Target")}
          </Typography>
          {/* as many side by side as have room for a whole position ("-127000.00") */}
          <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(7.5rem, 1fr))", gap: 2 }}>
            {axes.map((axis) => (
              <Box key={axis} sx={{ textAlign: "center" }}>
                <Typography
                  variant="caption"
                  sx={{
                    color: (theme) =>
                      theme.palette.mode === "dark"
                        ? "grey.400"
                        : "text.secondary",
                    mb: 1,
                    display: "block",
                  }}
                >
                  {t("{axis}-AXIS", { axis })}
                </Typography>

                {editingAxis === axis ? (
                  // Edit Mode
                  <Box
                    sx={{ display: "flex", flexDirection: "column", gap: 1 }}
                  >
                    <TextField
                      size="small"
                      type="number"
                      value={tempPositions[axis] || 0}
                      onChange={(e) =>
                        updateTempPosition(axis, Number(e.target.value))
                      }
                      sx={{
                        "& .MuiInputBase-root": {
                          color: "white",
                          fontFamily: "monospace",
                          fontSize: "0.9rem",
                        },
                        "& .MuiOutlinedInput-notchedOutline": {
                          borderColor: "success.light",
                        },
                      }}
                    />
                    <Box
                      sx={{
                        display: "flex",
                        gap: 0.5,
                        justifyContent: "center",
                      }}
                    >
                      <IconButton
                        size="small"
                        onClick={confirmMove}
                        sx={{ color: "success.light" }}
                      >
                        <Check fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        onClick={cancelEditing}
                        sx={{ color: "error.light" }}
                      >
                        <Close fontSize="small" />
                      </IconButton>
                    </Box>
                  </Box>
                ) : (
                  // Display Mode
                  <Box
                    sx={{ cursor: "pointer" }}
                    onClick={() => startEditing(axis)}
                  >
                    <Typography
                      variant="h6"
                      sx={{
                        fontFamily: "monospace",
                        color: "success.light",
                        fontWeight: "bold",
                        "&:hover": { color: "warning.light" },
                      }}
                    >
                      <AxisPosition axis={axis} />
                    </Typography>
                    <Edit
                      fontSize="small"
                      sx={{ color: "grey.500", mt: 0.5 }}
                    />
                  </Box>
                )}
              </Box>
            ))}
          </Box>
        </Paper>

        <Grid container spacing={1.5}>
          {axes.map((axis) => (
            <Grid item xs={6} xl={12 / axes.length} key={axis}>
              <Paper
                sx={{
                  p: 1.5,
                  bgcolor: "background.paper",
                  border: 1,
                  borderColor: "divider",
                }}
              >
                <Typography
                  variant="subtitle2"
                  sx={{
                    textAlign: "center",
                    fontWeight: "bold",
                    mb: 1,
                    color: "primary.main",
                  }}
                >
                  {t("{axis} Axis", { axis })}
                </Typography>

                {/* Relative Movement */}
                <Stack direction="row" spacing={0.5} sx={{ mb: 1 }}>
                  <Tooltip title={`-${stepSizes[axis]}µm`}>
                    <IconButton
                      color="error"
                      size="small"
                      onClick={() => moveAxis(axis, -stepSizes[axis])}
                      sx={{
                        flex: 1,
                        border: 1,
                        borderColor: "error.main",
                        borderRadius: 1,
                        "&:hover": { bgcolor: "error.light" },
                      }}
                    >
                      <Remove fontSize="small" />
                    </IconButton>
                  </Tooltip>
                  <Tooltip title={`+${stepSizes[axis]}µm`}>
                    <IconButton
                      color="success"
                      size="small"
                      onClick={() => moveAxis(axis, +stepSizes[axis])}
                      sx={{
                        flex: 1,
                        border: 1,
                        borderColor: "success.main",
                        borderRadius: 1,
                        "&:hover": { bgcolor: "success.light" },
                      }}
                    >
                      <Add fontSize="small" />
                    </IconButton>
                  </Tooltip>
                </Stack>

                {/* Control Buttons */}
                <Stack direction="column" spacing={0.5} sx={{ mb: 1 }}>
                  <Tooltip title={t("Home axis")}>
                    <Button
                      variant="outlined"
                      color="secondary"
                      size="small"
                      onClick={() => homeAxis(axis)}
                      sx={{ fontSize: "0.7rem", py: 0.5, minHeight: 28 }}
                      startIcon={<Home sx={{ fontSize: "1rem" }} />}
                    >
                      {t("HOME")}
                    </Button>
                  </Tooltip>
                  <Tooltip title={t("Stop axis")}>
                    <Button
                      variant="outlined"
                      color="error"
                      size="small"
                      onClick={() => stopAxis(axis)}
                      sx={{ fontSize: "0.7rem", py: 0.5, minHeight: 28 }}
                      startIcon={<Stop sx={{ fontSize: "1rem" }} />}
                    >
                      {t("STOP")}
                    </Button>
                  </Tooltip>
                </Stack>

                {/* Step Size Selection */}
                <Box>
                  <Typography
                    variant="caption"
                    sx={{ mb: 0.5, display: "block", fontSize: "0.7rem" }}
                  >
                    {t("Step Size:")}
                  </Typography>
                  <Stack
                    direction="row"
                    spacing={0.5}
                    sx={{ flexWrap: "wrap", gap: 0.5 }}
                  >
                    {stepOptions(axis).map((option) => (
                      <Chip
                        key={option.value}
                        label={option.label}
                        size="small"
                        color={
                          stepSizes[axis] === option.value
                            ? option.color
                            : "default"
                        }
                        variant={
                          stepSizes[axis] === option.value
                            ? "filled"
                            : "outlined"
                        }
                        onClick={() => setStepSize(axis, option.value)}
                        sx={{
                          cursor: "pointer",
                          fontSize: "0.65rem",
                          height: 22,
                        }}
                      />
                    ))}
                  </Stack>
                  <TextField
                    size="small"
                    type="number"
                    value={stepSizes[axis]}
                    onChange={(e) => setStepSize(axis, Number(e.target.value))}
                    inputProps={{ min: 0, step: "any", "data-keypad-presets": "1,10,100,1000" }}
                    sx={{ width: "100%", mt: 0.5 }}
                    InputProps={{
                      style: { fontSize: "0.75rem", height: 32 },
                      endAdornment: (
                        <Typography variant="caption">µm</Typography>
                      ),
                    }}
                  />
                </Box>
              </Paper>
            </Grid>
          ))}
        </Grid>

        <Divider sx={{ my: 2 }} />

        {/* Global Controls */}
        <Box
          sx={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 2,
          }}
        >
          <Box sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}>
            <SpeedField
              label={t("Global Speed")}
              fullWidth={false}
              value={globalSpeed}
              stepUm={stepUm}
              onCommit={(v) => dispatch(positionSlice.setGlobalSpeed(v))}
              sx={{ width: 170 }}
              // Quick picks for the on-screen number pad; they skip the
              // step-losing band warned about below.
              presets={[5000, 10000, SPEED_WARN_MIN, SPEED_WARN_MAX, 100000]}
              InputProps={{
                startAdornment: <Speed fontSize="small" sx={{ mr: 0.5 }} />,
                style: { fontSize: "0.8rem" },
              }}
              helperText={otherSpeeds || undefined}
            />
            {/* typed in mm/s, the ends of the band are not met to the step */}
            {globalSpeed > SPEED_WARN_MIN * 1.001 && globalSpeed < SPEED_WARN_MAX * 0.999 && (
              <Alert severity="warning" sx={{ py: 0, fontSize: "0.7rem", maxWidth: 320 }}>
                {t("Speeds between {speedWarnMin} and {speedWarnMax} may cause the motor to lose steps. Prefer ≤{speedWarnMin} or ≥{speedWarnMax}.", { speedWarnMin: speedText(t, SPEED_WARN_MIN, stepUm), speedWarnMax: speedText(t, SPEED_WARN_MAX, stepUm) })}
              </Alert>
            )}
          </Box>

          <Stack direction="row" spacing={1}>
            <Button
              variant="contained"
              color="primary"
              onClick={homeAll}
              startIcon={<Home />}
              size="small"
            >
              {t("HOME ALL")}
            </Button>
            <Button
              variant="contained"
              color="error"
              onClick={stopAll}
              startIcon={<Stop />}
              size="small"
            >
              {t("STOP ALL")}
            </Button>
          </Stack>
        </Box>
      </CardContent>
    </Card>
  );
};

export default ImprovedAxisControl;
