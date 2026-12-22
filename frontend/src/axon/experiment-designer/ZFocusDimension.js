import React, { useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box,
  Typography,
  TextField,
  FormControl,
  FormControlLabel,
  Radio,
  RadioGroup,
  Button,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Select,
  MenuItem,
  InputLabel,
  Switch,
  Tooltip,
  IconButton,
  Alert,
} from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import InfoIcon from "@mui/icons-material/Info";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PreviewIcon from "@mui/icons-material/Preview";

import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import * as parameterRangeSlice from "../../state/slices/ParameterRangeSlice";
import * as focusMapSlice from "../../state/slices/FocusMapSlice";
import { DIMENSIONS, Z_FOCUS_MODES } from "../../state/slices/ExperimentUISlice";
import apiFocusLockControllerGetCurrentFocusValue from "../../backendapi/apiFocusLockControllerGetCurrentFocusValue";
import WarningAmberIcon from "@mui/icons-material/WarningAmber";
import ZStackPanel from "./ZStackPanel";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice";
import { autofocusForObjective, autofocusHint } from "../autofocusDefaults";

const AF_FOLLOW_KEY = "wp2-autofocusFollowsObjective";

/**
 * ZFocusDimension - Z/Focus configuration interface
 *
 * Provides mutually exclusive mode selector:
 * - Single Z: No Z movement
 * - Autofocus: Software or hardware autofocus
 * - Z-Stack: Acquire multiple Z planes
 * - Z-Stack + Autofocus: Z-Stack with autofocus at each position
 *
 * Only parameters relevant to selected mode are visible
 */
const ZFocusDimension = () => {
  const theme = useTheme();
  const dispatch = useDispatch();

  // Redux state
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const experimentUI = useSelector(experimentUISlice.getExperimentUIState);
  const parameterRange = useSelector(parameterRangeSlice.getParameterRangeState);

  const parameterValue = experimentState.parameterValue;
  const zFocusMode = experimentUI.dimensions[DIMENSIONS.Z_FOCUS]?.mode || Z_FOCUS_MODES.SINGLE_Z;

  // Check if focus map is enabled (for mutual-exclusion warning)
  const focusMapEnabled = useSelector(focusMapSlice.isFocusMapEnabled);

  // The autofocus range and step follow the objective in place (its depth of
  // field) unless switched off; then the fields are the user's.
  const objective = useSelector(objectiveSlice.getObjectiveState);
  const [afFollows, setAfFollows] = React.useState(() => localStorage.getItem(AF_FOLLOW_KEY) !== "0");
  const afSuggestion = autofocusForObjective(objective);
  useEffect(() => {
    if (!afFollows || !afSuggestion) return;
    if (parameterValue.autoFocusRange !== afSuggestion.range)
      dispatch(experimentSlice.setAutoFocusRange(afSuggestion.range));
    if (parameterValue.autoFocusResolution !== afSuggestion.step)
      dispatch(experimentSlice.setAutoFocusResolution(afSuggestion.step));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [afFollows, afSuggestion?.range, afSuggestion?.step]);

  // Calculate Z stack info. In "individual" mode the plane count is just the
  // hand-picked slice list; "range" mode derives it from Start/Stop/Step.
  const zStackRange = parameterValue.zStackMax - parameterValue.zStackMin;
  const zStackSteps =
    parameterValue.zStackMode === "individual"
      ? Math.max(1, parameterValue.zStackOffsets.length)
      : Math.max(1, Math.ceil(zStackRange / (parameterValue.zStackStepSize || 1)) + 1);

  // Update summary based on mode and settings
  useEffect(() => {
    let summary = "Single Z";
    
    switch (zFocusMode) {
      case Z_FOCUS_MODES.SINGLE_Z:
        summary = "Single Z";
        break;
      case Z_FOCUS_MODES.AUTOFOCUS:
        summary = parameterValue.autoFocusMode === "hardware" 
          ? "Autofocus (HW)" 
          : "Autofocus (SW)";
        break;
      case Z_FOCUS_MODES.Z_STACK:
        summary = `Z-Stack (${zStackSteps} planes)`;
        break;
      case Z_FOCUS_MODES.Z_STACK_AUTOFOCUS:
        summary = `Z-Stack + AF (${zStackSteps} planes)`;
        break;
    }

    dispatch(experimentUISlice.setDimensionSummary({
      dimension: DIMENSIONS.Z_FOCUS,
      summary,
    }));
  }, [zFocusMode, parameterValue, zStackSteps, dispatch]);

  // Sync mode with experiment state
  useEffect(() => {
    // Enable autofocus in experiment state when autofocus modes are selected
    const shouldEnableAF = zFocusMode === Z_FOCUS_MODES.AUTOFOCUS || 
                           zFocusMode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS;
    if (parameterValue.autoFocus !== shouldEnableAF) {
      dispatch(experimentSlice.setAutoFocus(shouldEnableAF));
    }

    // Enable Z-stack in experiment state when Z-stack modes are selected
    const shouldEnableZStack = zFocusMode === Z_FOCUS_MODES.Z_STACK || 
                               zFocusMode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS;
    if (parameterValue.zStack !== shouldEnableZStack) {
      dispatch(experimentSlice.setZStack(shouldEnableZStack));
    }
  }, [zFocusMode, dispatch]);

  // Poll current focus value for hardware autofocus
  const pollCurrentFocusValue = async () => {
    try {
      const result = await apiFocusLockControllerGetCurrentFocusValue();
      const focusValue = result.focus_value;
      dispatch(experimentSlice.setAutoFocusTargetSetpoint(focusValue));
      console.log(`Polled focus value: ${focusValue}`);
    } catch (error) {
      console.error("Failed to poll current focus value:", error);
      alert("Failed to get current focus value. Make sure FocusLock measurement is running.");
    }
  };

  // Handle mode change
  const handleModeChange = (event) => {
    const newMode = event.target.value;
    dispatch(experimentUISlice.setZFocusMode(newMode));
  };

  return (
    <Box sx={{ display: "flex", flexDirection: "column" }}>
      {/* Mutual exclusion warning: Focus Map + per-position AF */}
      {focusMapEnabled && (zFocusMode === Z_FOCUS_MODES.AUTOFOCUS || zFocusMode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS) && (
        <Alert
          severity="warning"
          icon={<WarningAmberIcon />}
          sx={{ mb: 2 }}
        >
          <strong>Focus Map is enabled.</strong> Using per-position autofocus together with Focus Mapping is redundant.
          The focus map already provides Z correction at every XY position. Consider using &quot;Single Z&quot; or &quot;Z-Stack&quot; mode instead.
        </Alert>
      )}

      {/* Mode Selector */}
      <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
        Select Offset
      </Typography>
      
      <FormControl component="fieldset" sx={{ mb: 3 }}>
        <RadioGroup value={zFocusMode} onChange={handleModeChange}>
          <FormControlLabel
            value={Z_FOCUS_MODES.SINGLE_Z}
            control={<Radio size="small" />}
            label={
              <Box>
                <Typography variant="body2">Single Z</Typography>
                <Typography variant="caption" color="textSecondary">
                  Acquire at current Z position only
                </Typography>
              </Box>
            }
            sx={{ mb: 1 }}
          />
          
          <FormControlLabel
            value={Z_FOCUS_MODES.AUTOFOCUS}
            control={<Radio size="small" />}
            label={
              <Box>
                <Typography variant="body2">Autofocus</Typography>
                <Typography variant="caption" color="textSecondary">
                  Find optimal focus before each acquisition
                </Typography>
              </Box>
            }
            sx={{ mb: 1 }}
          />
          
          <FormControlLabel
            value={Z_FOCUS_MODES.Z_STACK}
            control={<Radio size="small" />}
            label={
              <Box>
                <Typography variant="body2">Z-Stack</Typography>
                <Typography variant="caption" color="textSecondary">
                  Acquire multiple Z planes
                </Typography>
              </Box>
            }
            sx={{ mb: 1 }}
          />
          
          <FormControlLabel
            value={Z_FOCUS_MODES.Z_STACK_AUTOFOCUS}
            control={<Radio size="small" />}
            label={
              <Box>
                <Typography variant="body2">Z-Stack + Autofocus</Typography>
                <Typography variant="caption" color="textSecondary">
                  Autofocus, then acquire Z-stack at each position
                </Typography>
              </Box>
            }
          />
        </RadioGroup>
      </FormControl>

      {/* Z-Stack Parameters (visible when Z-Stack selected) */}
      {(zFocusMode === Z_FOCUS_MODES.Z_STACK || zFocusMode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS) && (
        <Box
          sx={{
            p: 2,
            mb: 2,
            border: `1px solid ${theme.palette.divider}`,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.background.default, 0.5),
          }}
        >
          <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
            Z-Stack Settings
          </Typography>

          {/* Relative-position hint */}
          <Typography variant="caption" color="textSecondary" sx={{ display: "block", mb: 2 }}>
            First/Last are shown as absolute Z once anchored (see below), but are always sent to
            the backend as <strong>relative offsets</strong> from each tile's Z base.
            {focusMapEnabled
              ? " With Focus Map enabled, this offset is applied on top of the per-position interpolated Z."
              : " The stack is centred on the Z origin at each scan position."}
          </Typography>

          <ZStackPanel />

          {/* Summary: planes & total range */}
          <Box
            sx={{
              mt: 2,
              px: 1.5,
              py: 1,
              borderRadius: 1,
              backgroundColor: alpha(theme.palette.primary.main, 0.08),
              display: "flex",
              gap: 3,
              flexWrap: "wrap",
            }}
          >
            <Typography variant="caption">
              <strong>{zStackSteps}</strong> planes
            </Typography>
            <Typography variant="caption">
              Range: <strong>{(parameterValue.zStackMax - parameterValue.zStackMin).toFixed(1)} µm</strong>
            </Typography>
            {parameterValue.zStackMode !== "individual" && (
              <Typography variant="caption">
                Step: <strong>{Number(parameterValue.zStackStepSize).toFixed(2)} µm</strong>
              </Typography>
            )}
          </Box>
        </Box>
      )}

      {/* Autofocus Parameters (visible when Autofocus selected) */}
      {(zFocusMode === Z_FOCUS_MODES.AUTOFOCUS || zFocusMode === Z_FOCUS_MODES.Z_STACK_AUTOFOCUS) && (
        <Box
          sx={{
            p: 2,
            mb: 2,
            border: `1px solid ${theme.palette.divider}`,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.background.default, 0.5),
          }}
        >
          <Typography variant="subtitle2" sx={{ mb: 2, fontWeight: 600 }}>
            Autofocus Settings
          </Typography>

          {/* Autofocus Mode */}
          <Box sx={{ mb: 2 }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
              <Typography variant="caption" sx={{ fontWeight: 500 }}>
                Autofocus Mode
              </Typography>
              <Tooltip title="Software: Z-sweep autofocus (scans through Z positions). Hardware: One-shot autofocus using FocusLock controller.">
                <IconButton size="small">
                  <InfoIcon fontSize="small" />
                </IconButton>
              </Tooltip>
            </Box>
            <FormControl size="small" fullWidth>
              <Select
                value={parameterValue.autoFocusMode || "software"}
                onChange={(e) => dispatch(experimentSlice.setAutoFocusMode(e.target.value))}
              >
                <MenuItem value="software">Software</MenuItem>
                <MenuItem value="hardware">Hardware (FocusLock One-Shot)</MenuItem>
              </Select>
            </FormControl>
          </Box>

          {/* How often autofocus runs within a round */}
          <Box sx={{ mb: 2 }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
              <Typography variant="caption" sx={{ fontWeight: 500 }}>
                Autofocus every N positions
              </Typography>
              <Tooltip title="1 = autofocus at every XY position (most accurate, slowest, most photobleaching). Higher values autofocus at every Nth position and reuse the last measured Z offset in between — best when drift is slow or global (e.g. thermal). Set it above the total number of positions to autofocus only once per round.">
                <IconButton size="small">
                  <InfoIcon fontSize="small" />
                </IconButton>
              </Tooltip>
            </Box>
            <TextField
              size="small"
              fullWidth
              type="number"
              inputProps={{ min: 1, step: 1 }}
              value={parameterValue.autoFocusEveryNFovs ?? 1}
              onChange={(e) =>
                dispatch(
                  experimentSlice.setAutoFocusEveryNFovs(
                    parseInt(e.target.value, 10) || 1,
                  ),
                )
              }
            />
            <FormControlLabel
              sx={{ mt: 1 }}
              control={
                <Switch
                  size="small"
                  checked={parameterValue.autoFocusApplyGlobalOffset !== false}
                  onChange={(e) =>
                    dispatch(experimentSlice.setAutoFocusApplyGlobalOffset(e.target.checked))
                  }
                />
              }
              label={
                <Typography variant="caption">
                  Apply focus result as global Z offset
                </Typography>
              }
            />
            <Typography variant="caption" color="textSecondary" sx={{ display: "block" }}>
              When on, the measured focus updates the Z reference for the acquired
              frames. Turn off to only move the stage during autofocus without
              shifting the acquisition Z.
            </Typography>
          </Box>

          {/* Software autofocus method selector */}
          {parameterValue.autoFocusMode !== "hardware" && (
            <Box sx={{ mb: 2 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Software Method
                </Typography>
                <Tooltip title="Z-Sweep: scans through a range of Z positions and fits a Gaussian. Hill Climbing: iteratively searches for peak contrast by gradient ascent (faster, fewer images).">
                  <IconButton size="small">
                    <InfoIcon fontSize="small" />
                  </IconButton>
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth>
                <Select
                  value={parameterValue.autoFocusSoftwareMethod || "scan"}
                  onChange={(e) => dispatch(experimentSlice.setAutoFocusSoftwareMethod(e.target.value))}
                >
                  <MenuItem value="scan">Z-Sweep (Scan)</MenuItem>
                  <MenuItem value="hillClimbing">Hill Climbing</MenuItem>
                </Select>
              </FormControl>
            </Box>
          )}

          {/* Hardware autofocus specific parameters */}
          {parameterValue.autoFocusMode === "hardware" && (
            <>
              <Box sx={{ mb: 2 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
                  <Typography variant="caption" sx={{ fontWeight: 500 }}>
                    Max Attempts
                  </Typography>
                  <Tooltip title="Maximum number of hardware autofocus attempts before giving up. Increase if your sample has weak reflections.">
                    <IconButton size="small" sx={{ p: 0 }}>
                      <InfoIcon sx={{ fontSize: 14 }} />
                    </IconButton>
                  </Tooltip>
                </Box>
                <TextField
                  type="number"
                  size="small"
                  value={parameterValue.autofocus_max_attempts || 3}
                  onChange={(e) => dispatch(experimentSlice.setAutoFocusMaxAttempts(Number(e.target.value)))}
                  inputProps={{ min: 1, max: 10 }}
                  sx={{ width: 100 }}
                />
              </Box>

              <Box sx={{ mb: 2 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
                  <Typography variant="caption" sx={{ fontWeight: 500 }}>
                    Target Focus Setpoint
                  </Typography>
                  <Tooltip title="Enter the target focus value manually or poll the current value from FocusLock controller">
                    <IconButton size="small">
                      <InfoIcon fontSize="small" />
                    </IconButton>
                  </Tooltip>
                </Box>
                <Box sx={{ display: "flex", gap: 1 }}>
                  <TextField
                    type="number"
                    size="small"
                    value={parameterValue.autofocus_target_focus_setpoint || 0}
                    onChange={(e) => dispatch(experimentSlice.setAutoFocusTargetSetpoint(Number(e.target.value)))}
                    inputProps={{ step: 0.1 }}
                    sx={{ flex: 1 }}
                  />
                  <Button
                    variant="outlined"
                    size="small"
                    onClick={pollCurrentFocusValue}
                  >
                    📊 Poll Current
                  </Button>
                </Box>
              </Box>
            </>
          )}

          {/* Illumination Channel for Autofocus */}
          <Box sx={{ mb: 2 }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
              <Typography variant="caption" sx={{ fontWeight: 500 }}>
                Illumination Channel
              </Typography>
              <Tooltip title="Select which illumination source to use during autofocus. 'Auto' uses the currently active channel.">
                <IconButton size="small" sx={{ p: 0 }}>
                  <InfoIcon sx={{ fontSize: 14 }} />
                </IconButton>
              </Tooltip>
            </Box>
            <FormControl size="small" fullWidth>
              <Select
                value={parameterValue.autoFocusIlluminationChannel || ""}
                onChange={(e) => dispatch(experimentSlice.setAutoFocusIlluminationChannel(e.target.value))}
              >
                <MenuItem value="">Auto (use active channel)</MenuItem>
                {(Array.isArray(parameterRange.illuSources) ? parameterRange.illuSources : []).map((source) => (
                  <MenuItem key={source} value={source}>
                    {source}
                  </MenuItem>
                ))}
              </Select>
            </FormControl>
          </Box>
        </Box>
      )}

      {/* Advanced Settings */}
      <Accordion
        disableGutters
        sx={{
          boxShadow: "none",
          border: `1px solid ${theme.palette.divider}`,
          "&:before": { display: "none" },
        }}
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="body2">Advanced Settings</Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            {/* Software autofocus parameters */}
            {parameterValue.autoFocusMode !== "hardware" && (
              <>
                {/* Common parameters (shared by scan and hill climbing) */}
                <TextField
                  label="Settle Time (s)"
                  type="number"
                  size="small"
                  value={parameterValue.autoFocusSettleTime || 0.1}
                  onChange={(e) => dispatch(experimentSlice.setAutoFocusSettleTime(Number(e.target.value)))}
                  inputProps={{ step: 0.01, min: 0, max: 10 }}
                />

                <TextField
                  label="Crop Size (px)"
                  type="number"
                  size="small"
                  value={parameterValue.autoFocusCropsize || 2048}
                  onChange={(e) => dispatch(experimentSlice.setAutoFocusCropsize(Number(e.target.value)))}
                  inputProps={{ step: 128, min: 256, max: 4096 }}
                />

                <FormControl size="small">
                  <InputLabel>Focus Algorithm</InputLabel>
                  <Select
                    value={parameterValue.autoFocusAlgorithm || "LAPE"}
                    onChange={(e) => dispatch(experimentSlice.setAutoFocusAlgorithm(e.target.value))}
                    label="Focus Algorithm"
                  >
                    <MenuItem value="LAPE">LAPE (Laplacian)</MenuItem>
                    <MenuItem value="GLVA">GLVA (Variance)</MenuItem>
                    <MenuItem value="JPEG">JPEG (Compression)</MenuItem>
                  </Select>
                </FormControl>

                <TextField
                  label="Static Offset (μm)"
                  type="number"
                  size="small"
                  value={parameterValue.autoFocusStaticOffset || 0.0}
                  onChange={(e) => dispatch(experimentSlice.setAutoFocusStaticOffset(Number(e.target.value)))}
                  inputProps={{ step: 0.1, min: -100, max: 100 }}
                />

                {/* Scan-specific parameters */}
                {(parameterValue.autoFocusSoftwareMethod || "scan") === "scan" && (
                  <>
                    <FormControlLabel
                      control={
                        <Switch
                          size="small"
                          checked={afFollows}
                          onChange={(e) => {
                            setAfFollows(e.target.checked);
                            localStorage.setItem(AF_FOLLOW_KEY, e.target.checked ? "1" : "0");
                          }}
                        />
                      }
                      label={
                        <Typography variant="caption">
                          Range and step from the objective
                          {afSuggestion ? ` (${autofocusHint(objective, afSuggestion)})` : ""}
                        </Typography>
                      }
                    />
                    <TextField
                      label="Range (±μm)"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusRange || 100}
                      disabled={afFollows && Boolean(afSuggestion)}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusRange(Number(e.target.value)))}
                      inputProps={{ step: 1, min: 1 }}
                    />

                    <TextField
                      label="Resolution (μm)"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusResolution || 10}
                      disabled={afFollows && Boolean(afSuggestion)}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusResolution(Number(e.target.value)))}
                      inputProps={{ step: 0.1, min: 0.1 }}
                    />

                    <FormControlLabel
                      control={
                        <Switch
                          size="small"
                          checked={parameterValue.autoFocusTwoStage || false}
                          onChange={(e) => dispatch(experimentSlice.setAutoFocusTwoStage(e.target.checked))}
                        />
                      }
                      label={<Typography variant="caption">Two-Stage Focus</Typography>}
                    />
                  </>
                )}

                {/* Hill Climbing-specific parameters */}
                {(parameterValue.autoFocusSoftwareMethod) === "hillClimbing" && (
                  <>
                    <TextField
                      label="Initial Step (μm)"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusHillClimbingInitialStep ?? 20}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusHillClimbingInitialStep(Number(e.target.value)))}
                      inputProps={{ step: 1, min: 1, max: 200 }}
                    />

                    <TextField
                      label="Min Step (μm)"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusHillClimbingMinStep ?? 1}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusHillClimbingMinStep(Number(e.target.value)))}
                      inputProps={{ step: 0.1, min: 0.1, max: 50 }}
                    />

                    <TextField
                      label="Step Reduction Factor"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusHillClimbingStepReduction ?? 0.5}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusHillClimbingStepReduction(Number(e.target.value)))}
                      inputProps={{ step: 0.05, min: 0.1, max: 0.9 }}
                    />

                    <TextField
                      label="Max Iterations"
                      type="number"
                      size="small"
                      value={parameterValue.autoFocusHillClimbingMaxIterations ?? 50}
                      onChange={(e) => dispatch(experimentSlice.setAutoFocusHillClimbingMaxIterations(Number(e.target.value)))}
                      inputProps={{ step: 1, min: 5, max: 200 }}
                    />
                  </>
                )}
              </>
            )}
          </Box>
        </AccordionDetails>
      </Accordion>
      
      {/* Information about scan pattern */}
      <Box
        sx={{
          mt: 2,
          p: 1.5,
          borderRadius: 1,
          backgroundColor: alpha(theme.palette.info.main, 0.08),
        }}
      >
        <Typography variant="caption" color="textSecondary" sx={{ fontStyle: "italic" }}>
          💡 Note: Scan pattern (snake vs. raster) is configured in the Positions dimension.
        </Typography>
      </Box>
    </Box>
  );
};

export default ZFocusDimension;

