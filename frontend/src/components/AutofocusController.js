import React, { useEffect, useState, useCallback } from "react";
import {
  Paper,
  Grid,
  TextField,
  Button,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Typography,
  Box,
  Divider,
  Switch,
  FormControlLabel,
  Alert,
  CircularProgress,
  Accordion,
  AccordionSummary,
  AccordionDetails,
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import Plot from "react-plotly.js";
import { useDispatch, useSelector } from "react-redux";
import * as autofocusSlice from "../state/slices/AutofocusSlice.js";
import FindSampleButton from "./FindSampleButton.jsx";
import apiAutofocusControllerStartLiveMonitoring from "../backendapi/apiAutofocusControllerStartLiveMonitoring.js";
import apiAutofocusControllerStopLiveMonitoring from "../backendapi/apiAutofocusControllerStopLiveMonitoring.js";
import apiAutofocusControllerSetLiveMonitoringParameters from "../backendapi/apiAutofocusControllerSetLiveMonitoringParameters.js";
import { useT } from "../i18n";

const AutofocusController = ({ hostIP, hostPort }) => {
  const t = useT();
  const dispatch = useDispatch();

  // Local state for backend sync and status
  const [backendState, setBackendState] = useState(null);
  const [currentZ, setCurrentZ] = useState(null);
  const [positionError, setPositionError] = useState(null);
  const [isStarting, setIsStarting] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  // Rolling window of the last 20 live focus measurements
  const [focusHistory, setFocusHistory] = useState([]);

  // Access autofocus state from Redux
  const autofocusState = useSelector(autofocusSlice.getAutofocusState);
  const {
    rangeZ,
    resolutionZ,
    tSettle,
    isDebug,
    nGauss,
    nCropsize,
    focusAlgorithm,
    staticOffset,
    twoStage,
    twoStageDivisor,
    autofocusMode,
    hillClimbingInitialStep,
    hillClimbingMinStep,
    hillClimbingStepReduction,
    hillClimbingMaxIterations,
    isRunning,
    plotData,
    showPlot,
    isLiveMonitoring,
    liveFocusValue,
    liveMonitoringPeriod,
    liveMonitoringMethod,
    liveMonitoringCropsize,
  } = autofocusState;

  // Fetch backend autofocus status on mount and periodically
  const fetchAutofocusStatus = useCallback(async () => {
    try {
      const response = await fetch(
        `${hostIP}:${hostPort}/imswitch/api/AutofocusController/getAutofocusStatus`,
        //setTimeout({ method: "GET" }, 5000)
      );
      if (response.ok) {
        const status = await response.json();
        setBackendState(status.state);
        setCurrentZ(status.currentZ);
        // 0 = fine, 1 = the stage could not be read
        setPositionError(status.positionError ? t("The stage does not report its position.") : null);

        // Sync running state with backend
        if (status.isRunning !== isRunning) {
          dispatch(autofocusSlice.setIsRunning(status.isRunning));
        }
        if (status.isLiveMonitoring !== isLiveMonitoring) {
          dispatch(autofocusSlice.setIsLiveMonitoring(status.isLiveMonitoring));
        }
      }
    } catch (error) {
      console.error("Error fetching autofocus status:", error);
    }
  }, [hostIP, hostPort, isRunning, isLiveMonitoring, dispatch, t]);

  // Fetch status on mount
  useEffect(() => {
    fetchAutofocusStatus();
  }, [fetchAutofocusStatus]);

  // Periodic status sync while running
  useEffect(() => {
    if (isRunning || isStarting) {
      const interval = setInterval(fetchAutofocusStatus, 1000);
      return () => clearInterval(interval);
    }
  }, [isRunning, isStarting, fetchAutofocusStatus]);

  // Append new focus value to rolling 20-point history
  useEffect(() => {
    if (liveFocusValue && liveFocusValue.focus_value !== undefined) {
      setFocusHistory((prev) => {
        const next = [
          ...prev,
          { t: liveFocusValue.timestamp, v: liveFocusValue.focus_value },
        ];
        return next.slice(-20);
      });
    }
  }, [liveFocusValue]);

  const isPositiveFiniteNumber = (value) => Number.isFinite(value) && value > 0;

  const handleStart = async () => {
    // Prevent double-clicks
    if (isRunning || isStarting) {
      console.warn("Autofocus already running or starting");
      return;
    }

    if (
      autofocusMode !== "hillClimbing" &&
      (!isPositiveFiniteNumber(rangeZ) || !isPositiveFiniteNumber(resolutionZ))
    ) {
      setPositionError(
        t("Range Z and Resolution Z must be valid numbers greater than 0."),
      );
      return;
    }

    setIsStarting(true);
    setPositionError(null);

    try {
      let url;
      if (autofocusMode === "hillClimbing") {
        // Hill-climbing autofocus
        url = `${hostIP}:${hostPort}/imswitch/api/AutofocusController/autoFocusHillClimbing?initial_step=${hillClimbingInitialStep}&min_step=${hillClimbingMinStep}&step_reduction=${hillClimbingStepReduction}&max_iterations=${hillClimbingMaxIterations}&tSettle=${tSettle}&nCropsize=${nCropsize}&focusAlgorithm=${focusAlgorithm}&nGauss=${nGauss}&static_offset=${staticOffset}`;
      } else {
        // Standard Z-sweep autofocus
        url = `${hostIP}:${hostPort}/imswitch/api/AutofocusController/autoFocus?rangez=${rangeZ}&resolutionz=${resolutionZ}&tSettle=${tSettle}&isDebug=${isDebug}&nGauss=${nGauss}&nCropsize=${nCropsize}&focusAlgorithm=${focusAlgorithm}&static_offset=${staticOffset}&twoStage=${twoStage}&twoStageDivisor=${twoStageDivisor || 10}`;
      }
      const response = await fetch(url, { method: "GET" });
      const result = await response.json();

      if (result.status === "error") {
        setPositionError(result.message);
        console.error("Autofocus start error:", result.message);
      } else if (result.status === "started") {
        dispatch(autofocusSlice.setIsRunning(true));
        dispatch(autofocusSlice.setShowPlot(false)); // Hide plot when starting a new run
        dispatch(autofocusSlice.clearPlotData()); // Clear old data
      }
    } catch (error) {
      console.error("Error starting autofocus:", error);
      setPositionError(t("Failed to start autofocus: {message}", { message: error.message }));
    } finally {
      setIsStarting(false);
    }
  };

  const handleStop = async () => {
    if (!isRunning || isStopping) {
      return;
    }

    setIsStopping(true);

    try {
      const url = `${hostIP}:${hostPort}/imswitch/api/AutofocusController/stopAutofocus`;
      const response = await fetch(url, { method: "GET" });
      const result = await response.json();

      if (result.status === "stopped") {
        dispatch(autofocusSlice.setIsRunning(false));
        setBackendState(result.state);
      }
    } catch (error) {
      console.error("Error stopping autofocus:", error);
    } finally {
      setIsStopping(false);
      // Fetch current status to ensure sync
      setTimeout(fetchAutofocusStatus, 500);
    }
  };

  const togglePlot = () => {
    dispatch(autofocusSlice.toggleShowPlot());
  };

  const handleStartLiveMonitoring = async () => {
    try {
      const result = await apiAutofocusControllerStartLiveMonitoring(
        liveMonitoringPeriod,
        liveMonitoringMethod,
        liveMonitoringCropsize,
      );
      if (result.status === "started" || result.status === "already_running") {
        dispatch(autofocusSlice.setIsLiveMonitoring(true));
      }
    } catch (error) {
      console.error("Error starting live monitoring:", error);
    }
  };

  const handleStopLiveMonitoring = async () => {
    try {
      const result = await apiAutofocusControllerStopLiveMonitoring();
      if (result.status === "stopped") {
        dispatch(autofocusSlice.setIsLiveMonitoring(false));
        dispatch(autofocusSlice.setLiveFocusValue(null));
      }
    } catch (error) {
      console.error("Error stopping live monitoring:", error);
    }
  };

  const handlePeriodChange = async (newPeriod) => {
    dispatch(autofocusSlice.setLiveMonitoringPeriod(newPeriod));
    if (isLiveMonitoring) {
      try {
        await apiAutofocusControllerSetLiveMonitoringParameters(
          newPeriod,
          null,
        );
      } catch (error) {
        console.error("Error updating period:", error);
      }
    }
  };

  const handleMethodChange = async (newMethod) => {
    dispatch(autofocusSlice.setLiveMonitoringMethod(newMethod));
    if (isLiveMonitoring) {
      try {
        await apiAutofocusControllerSetLiveMonitoringParameters(
          null,
          newMethod,
        );
      } catch (error) {
        console.error("Error updating method:", error);
      }
    }
  };

  return (
    <Paper style={{ padding: "20px" }}>
      <Grid container spacing={2}>
        {/* ── Autofocus Scan Controls ── */}
        <Grid item xs={12}>
          <FormControl fullWidth>
            <InputLabel>{t("Autofocus Mode")}</InputLabel>
            <Select
              value={autofocusMode || "scan"}
              onChange={(e) =>
                dispatch(autofocusSlice.setAutofocusMode(e.target.value))
              }
              label={t("Autofocus Mode")}
            >
              <MenuItem value="scan">{t("Z-Sweep (Scan)")}</MenuItem>
              <MenuItem value="hillClimbing">{t("Hill Climbing")}</MenuItem>
            </Select>
          </FormControl>
        </Grid>

        {/* Z-Sweep specific parameters */}
        {autofocusMode !== "hillClimbing" && (
          <>
            <Grid item xs={4}>
              <TextField
                label={t("Range Z")}
                type="number"
                value={rangeZ}
                onChange={(e) => {
                  const parsed = parseFloat(e.target.value);
                  if (isPositiveFiniteNumber(parsed)) {
                    dispatch(autofocusSlice.setRangeZ(parsed));
                  }
                }}
                inputProps={{ step: 0.1, min: 0.1 }}
                error={!isPositiveFiniteNumber(rangeZ)}
                helperText={
                  isPositiveFiniteNumber(rangeZ)
                    ? ""
                    : t("Please enter a number greater than 0")
                }
                fullWidth
              />
            </Grid>
            <Grid item xs={4}>
              <TextField
                label={t("Resolution Z")}
                type="number"
                value={resolutionZ}
                onChange={(e) => {
                  const parsed = parseFloat(e.target.value);
                  if (isPositiveFiniteNumber(parsed)) {
                    dispatch(autofocusSlice.setResolutionZ(parsed));
                  }
                }}
                inputProps={{ step: 0.1, min: 0.1 }}
                error={!isPositiveFiniteNumber(resolutionZ)}
                helperText={
                  isPositiveFiniteNumber(resolutionZ)
                    ? ""
                    : t("Please enter a number greater than 0")
                }
                fullWidth
              />
            </Grid>
          </>
        )}

        {/* Hill Climbing specific parameters */}
        {autofocusMode === "hillClimbing" && (
          <>
            <Grid item xs={3}>
              <TextField
                label={t("Initial Step (µm)")}
                type="number"
                value={hillClimbingInitialStep}
                onChange={(e) =>
                  dispatch(
                    autofocusSlice.setHillClimbingInitialStep(
                      parseFloat(e.target.value),
                    ),
                  )
                }
                inputProps={{ step: 1, min: 0.1 }}
                fullWidth
              />
            </Grid>
            <Grid item xs={3}>
              <TextField
                label={t("Min Step (µm)")}
                type="number"
                value={hillClimbingMinStep}
                onChange={(e) =>
                  dispatch(
                    autofocusSlice.setHillClimbingMinStep(
                      parseFloat(e.target.value),
                    ),
                  )
                }
                inputProps={{ step: 0.1, min: 0.01 }}
                fullWidth
              />
            </Grid>
            <Grid item xs={3}>
              <TextField
                label={t("Step Reduction")}
                type="number"
                value={hillClimbingStepReduction}
                onChange={(e) =>
                  dispatch(
                    autofocusSlice.setHillClimbingStepReduction(
                      parseFloat(e.target.value),
                    ),
                  )
                }
                inputProps={{ step: 0.1, min: 0.1, max: 0.9 }}
                fullWidth
              />
            </Grid>
            <Grid item xs={3}>
              <TextField
                label={t("Max Iterations")}
                type="number"
                value={hillClimbingMaxIterations}
                onChange={(e) =>
                  dispatch(
                    autofocusSlice.setHillClimbingMaxIterations(
                      parseInt(e.target.value),
                    ),
                  )
                }
                inputProps={{ step: 1, min: 5, max: 200 }}
                fullWidth
              />
            </Grid>
          </>
        )}

        {/* Advanced Parameters Section */}
        <Grid item xs={12}>
          <Accordion sx={{ mt: 1 }}>
            <AccordionSummary
              expandIcon={<ExpandMoreIcon />}
              id="autofocus-advanced-parameters-header"
              aria-controls="autofocus-advanced-parameters-content"
            >
              <Typography variant="subtitle2">{t("Advanced Parameters")}</Typography>
            </AccordionSummary>
            <AccordionDetails id="autofocus-advanced-parameters-content">
              <Grid container spacing={2}>
                {/* ── Live Focus Monitoring ── */}
                <Grid item xs={12}>
                  <Typography variant="subtitle2" gutterBottom>
                    {t("Live Focus Monitoring")}
                  </Typography>
                </Grid>

                <Grid item xs={4}>
                  <TextField
                    label={t("Update Period (s)")}
                    type="number"
                    value={liveMonitoringPeriod}
                    onChange={(e) =>
                      handlePeriodChange(parseFloat(e.target.value))
                    }
                    inputProps={{ step: 0.1, min: 0.1, max: 10 }}
                    fullWidth
                    disabled={isLiveMonitoring}
                  />
                </Grid>

                <Grid item xs={4}>
                  <FormControl fullWidth disabled={isLiveMonitoring}>
                    <InputLabel>{t("Focus Method")}</InputLabel>
                    <Select
                      value={liveMonitoringMethod}
                      onChange={(e) => handleMethodChange(e.target.value)}
                      label={t("Focus Method")}
                    >
                      <MenuItem value="LAPE">{t("LAPE (Laplacian)")}</MenuItem>
                      <MenuItem value="GLVA">{t("GLVA (Variance)")}</MenuItem>
                      <MenuItem value="JPEG">{t("JPEG (Compression)")}</MenuItem>
                    </Select>
                  </FormControl>
                </Grid>

                <Grid item xs={4}>
                  <TextField
                    label={t("Crop Size (Monitoring)")}
                    type="number"
                    value={liveMonitoringCropsize}
                    onChange={(e) =>
                      dispatch(
                        autofocusSlice.setLiveMonitoringCropsize(
                          parseInt(e.target.value),
                        ),
                      )
                    }
                    inputProps={{ step: 128, min: 256, max: 4096 }}
                    fullWidth
                    disabled={isLiveMonitoring}
                  />
                </Grid>

                <Grid item xs={12}>
                  <Box display="flex" alignItems="center" height="100%">
                    <FormControlLabel
                      control={
                        <Switch
                          checked={isLiveMonitoring}
                          onChange={
                            isLiveMonitoring
                              ? handleStopLiveMonitoring
                              : handleStartLiveMonitoring
                          }
                          color="primary"
                        />
                      }
                      label={
                        isLiveMonitoring
                          ? t("Monitoring Active")
                          : t("Start Monitoring")
                      }
                    />
                  </Box>
                </Grid>

                {/* Live focus value + rolling-window plot */}
                {isLiveMonitoring && (
                  <Grid item xs={12}>
                    <Box display="flex" alignItems="center" gap={2} mb={1}>
                      <Typography variant="h4" color="primary">
                        {liveFocusValue
                          ? liveFocusValue.focus_value.toFixed(2)
                          : "---"}
                      </Typography>
                      <Box>
                        <Typography variant="body2" color="textSecondary">
                          {t("Current Focus Value ({liveMonitoringMethod})", { liveMonitoringMethod })}
                        </Typography>
                        {liveFocusValue && (
                          <Typography
                            variant="caption"
                            color="textSecondary"
                            display="block"
                          >
                            {t("Last updated: {timestamp}", { timestamp: new Date(
                              liveFocusValue.timestamp * 1000,
                            ).toLocaleTimeString() })}
                          </Typography>
                        )}
                      </Box>
                    </Box>
                    {focusHistory.length > 1 && (
                      <Plot
                        data={[
                          {
                            x: focusHistory.map((p) =>
                              new Date(p.t * 1000).toLocaleTimeString(),
                            ),
                            y: focusHistory.map((p) => p.v),
                            type: "scatter",
                            mode: "lines+markers",
                            marker: { color: "blue", size: 5 },
                            line: { color: "blue" },
                            name: liveMonitoringMethod,
                          },
                        ]}
                        layout={{
                          margin: { t: 20, r: 20, b: 40, l: 50 },
                          xaxis: { title: t("Time") },
                          yaxis: { title: t("Focus Value") },
                          height: 180,
                        }}
                        style={{ width: "100%" }}
                        config={{ displayModeBar: false }}
                      />
                    )}
                  </Grid>
                )}

                <Grid item xs={12}>
                  <Divider />
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <TextField
                    label={t("Settle Time (s)")}
                    type="number"
                    value={tSettle}
                    onChange={(e) =>
                      dispatch(
                        autofocusSlice.setTSettle(parseFloat(e.target.value)),
                      )
                    }
                    inputProps={{ step: 0.01, min: 0, max: 10 }}
                    fullWidth
                  />
                </Grid>

                <Grid item xs={12} sm={6} md={3}>
                  <TextField
                    label={t("Gaussian Blur Sigma")}
                    type="number"
                    value={nGauss}
                    onChange={(e) =>
                      dispatch(
                        autofocusSlice.setNGauss(parseInt(e.target.value)),
                      )
                    }
                    inputProps={{ step: 1, min: 0, max: 20 }}
                    fullWidth
                  />
                </Grid>

                <Grid item xs={12} sm={6} md={3}>
                  <TextField
                    label={t("Crop Size")}
                    type="number"
                    value={nCropsize}
                    onChange={(e) =>
                      dispatch(
                        autofocusSlice.setNCropsize(parseInt(e.target.value)),
                      )
                    }
                    inputProps={{ step: 128, min: 256, max: 4096 }}
                    fullWidth
                  />
                </Grid>

                <Grid item xs={12} sm={6} md={3}>
                  <FormControl fullWidth>
                    <InputLabel>{t("Focus Algorithm")}</InputLabel>
                    <Select
                      value={focusAlgorithm}
                      onChange={(e) =>
                        dispatch(
                          autofocusSlice.setFocusAlgorithm(e.target.value),
                        )
                      }
                      label={t("Focus Algorithm")}
                    >
                      <MenuItem value="LAPE">{t("LAPE (Laplacian)")}</MenuItem>
                      <MenuItem value="GLVA">{t("GLVA (Variance)")}</MenuItem>
                      <MenuItem value="JPEG">{t("JPEG (Compression)")}</MenuItem>
                    </Select>
                  </FormControl>
                </Grid>

                <Grid item xs={12} sm={6} md={3}>
                  <TextField
                    label={t("Static Offset")}
                    type="number"
                    value={staticOffset}
                    onChange={(e) =>
                      dispatch(
                        autofocusSlice.setStaticOffset(
                          parseFloat(e.target.value),
                        ),
                      )
                    }
                    inputProps={{ step: 0.1, min: -100, max: 100 }}
                    fullWidth
                  />
                </Grid>

                <Grid item xs={12} sm={6} md={3}>
                  <FormControlLabel
                    control={
                      <Switch
                        checked={isDebug}
                        onChange={(e) =>
                          dispatch(autofocusSlice.setIsDebug(e.target.checked))
                        }
                        color="primary"
                      />
                    }
                    label={t("Debug Mode")}
                  />
                </Grid>

                {autofocusMode !== "hillClimbing" && (
                  <Grid item xs={12} sm={6} md={3}>
                    <FormControlLabel
                      control={
                        <Switch
                          checked={twoStage}
                          onChange={(e) =>
                            dispatch(
                              autofocusSlice.setTwoStage(e.target.checked),
                            )
                          }
                          color="primary"
                        />
                      }
                      label={t("Two-Stage Focus")}
                    />
                  </Grid>
                )}
                {autofocusMode !== "hillClimbing" && twoStage && (
                  <Grid item xs={12} sm={6} md={3}>
                    <TextField
                      label={t("Fine Scan Divisor")}
                      type="number"
                      value={twoStageDivisor}
                      onChange={(e) =>
                        dispatch(
                          autofocusSlice.setTwoStageDivisor(
                            parseInt(e.target.value) || 10,
                          ),
                        )
                      }
                      inputProps={{ step: 1, min: 2, max: 50 }}
                      fullWidth
                      helperText={t("Fine scan: range÷{twoStageDivisor}, step÷{twoStageDivisor}", { twoStageDivisor })}
                    />
                  </Grid>
                )}
              </Grid>
            </AccordionDetails>
          </Accordion>
        </Grid>

        {/* Status Display */}
        {(currentZ !== null || positionError || backendState) && (
          <Grid item xs={12}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 1 }}>
              {currentZ !== null && (
                <Typography variant="body2" color="textSecondary">
                  {t("Current Z: {currentZ}", { currentZ: currentZ.toFixed(2) })}
                </Typography>
              )}
              {backendState && backendState !== "idle" && (
                <Typography variant="body2" color="primary">
                  {t("State: {backendState}", { backendState })}
                </Typography>
              )}
            </Box>
          </Grid>
        )}

        {/* Error Display */}
        {positionError && (
          <Grid item xs={12}>
            <Alert severity="error" onClose={() => setPositionError(null)}>
              {positionError}
            </Alert>
          </Grid>
        )}

        <Grid item xs={12} sx={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 1 }}>
          <Button
            variant="contained"
            color="primary"
            onClick={handleStart}
            disabled={isRunning || isStarting}
            startIcon={
              isStarting ? <CircularProgress size={16} color="inherit" /> : null
            }
          >
            {isStarting ? t("Starting...") : t("Start Autofocus")}
          </Button>
          <Button
            variant="contained"
            color="secondary"
            onClick={handleStop}
            disabled={!isRunning || isStopping}
            startIcon={
              isStopping ? <CircularProgress size={16} color="inherit" /> : null
            }
          >
            {isStopping ? t("Stopping...") : t("Stop Autofocus")}
          </Button>
          {/* Coarse, bounded search for a slide whose focus is unknown */}
          <FindSampleButton size="medium" disabled={isRunning} />
          {plotData && (
            <Button
              variant="contained"
              onClick={togglePlot}
            >
              {showPlot ? t("Close Plot") : t("Show Plot")}
            </Button>
          )}
          {isRunning && (
            <Typography variant="body2" color="primary">
              {t("Autofocus running...")}
            </Typography>
          )}
        </Grid>

        {showPlot && plotData && (
          <Grid item xs={12}>
            <Plot
              data={[
                {
                  x: plotData.x,
                  y: plotData.y,
                  type: "scatter",
                  mode: "lines+markers",
                  marker: { color: "red" },
                },
              ]}
              layout={{
                title: t("Focus vs Contrast"),
                xaxis: { title: t("Focus Position") },
                yaxis: { title: t("Contrast Value") },
              }}
              style={{ width: "100%", height: "400px" }}
            />
          </Grid>
        )}

        {/* (live monitoring section has been moved to the top of this component) */}
      </Grid>
    </Paper>
  );
};

export default AutofocusController;
