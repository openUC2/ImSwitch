/**
 * AutomatedTestPanel.jsx
 *
 * The automated hardware tests in the Acceptance Test app:
 * choose tests, start them, follow the log, open the PDF report.
 * The run lives in the backend, so it goes on when this page is closed.
 */

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  AlertTitle,
  Box,
  Button,
  Checkbox,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  LinearProgress,
  List,
  ListItem,
  ListItemButton,
  ListItemText,
  Typography,
} from "@mui/material";
import {
  apiGetAutomatedTestStatus,
  apiGetAutomatedTests,
  apiStartAutomatedTests,
  apiStopAutomatedTests,
  automatedTestReportUrl,
} from "../backendapi/apiAcceptanceTestControllerAutomatedTests";
import { openInFileManager } from "../utils/openInFileManager";

const ACTIVE = ["running", "stopping"];
const CALIBRATION = "frame_calibration"; // needs a plate in the holder, so the dialog can leave it out
const EMERGENCY = "If anything unusual happens, press the emergency stop button on the microscope.";
const RESULTS = {
  passed: ["success", "All chosen tests passed."],
  failed: ["error", "At least one test failed. The report says why."],
  stopped: ["warning", "Stopped. Check that the stage stands still and the lights are off."],
  could_not_run: ["error", "The tests could not run. The end of the log says why."],
};

// [] only reads, null: the test does not say what it does
const effectsOf = (test) => test.effects ?? ["Does not say what it does to the microscope"];

const AutomatedTestPanel = () => {
  const [tests, setTests] = useState([]);
  const [chosen, setChosen] = useState([]);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");
  const [confirmOpen, setConfirmOpen] = useState(false);
  const logRef = useRef(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await apiGetAutomatedTestStatus());
    } catch (e) {
      setError(`Backend not reachable: ${e.message || e}`);
    }
  }, []);

  useEffect(() => {
    apiGetAutomatedTests()
      .then((list) => {
        setTests(list);
        setChosen(list.filter((t) => effectsOf(t).length === 0).map((t) => t.name));
      })
      .catch((e) => setError(`Could not load the tests: ${e.message || e}`));
    refresh();
  }, [refresh]);

  const active = ACTIVE.includes(status?.state);
  useEffect(() => {
    if (!active) return undefined;
    const timer = setInterval(refresh, 1000);
    return () => clearInterval(timer);
  }, [active, refresh]);

  const log = (status?.log || []).join("\n");
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);

  // start or stop, then show what the backend says
  const run = async (action) => {
    setError("");
    setConfirmOpen(false);
    try {
      const answer = await action();
      if (answer.success === false && answer.error) setError(answer.error);
    } catch (e) {
      setError(e.message || String(e));
    }
    refresh();
  };

  const start = (names) => {
    setChosen(names); // the list shows what runs
    run(() => apiStartAutomatedTests(names));
  };
  const toggle = (name) =>
    setChosen((old) => (old.includes(name) ? old.filter((n) => n !== name) : [...old, name]));
  const risky = tests.filter((t) => chosen.includes(t.name) && effectsOf(t).length > 0);
  const withoutCalibration = chosen.filter((name) => name !== CALIBRATION);
  const hasCalibration = chosen.includes(CALIBRATION);
  const allChosen = tests.length > 0 && chosen.length === tests.length;
  const selectAll = () => {
    setChosen(tests.map((t) => t.name));
    setConfirmOpen(tests.some((t) => effectsOf(t).length > 0));
  };
  // the first words of an effect come from the test's own description
  const needs = risky.flatMap((t) =>
    effectsOf(t).filter((e) => e.startsWith("NEEDS")).map((e) => `${t.name} ${e}`));
  const moves = risky.some((t) => effectsOf(t).some((e) => e.startsWith("MOVES")));
  const result = RESULTS[status?.state];

  return (
    <Box sx={{ p: 3 }}>
      <Typography variant="h4" gutterBottom>
        Automated Tests
      </Typography>
      <Alert severity="error" variant="outlined" sx={{ mb: 2 }}>
        <AlertTitle>Automated tests carry risks</AlertTitle>
        They can move the stage, damage the sample or the objective, switch on lasers and other
        lights, etc.
        <Box sx={{ fontWeight: "bold" }}>{EMERGENCY}</Box>
      </Alert>
      <Typography variant="body1" color="textSecondary" paragraph>
        Checks the boards, cameras, motors, lights and calibration of this microscope by itself.
      </Typography>

      {error && (
        <Alert severity="error" onClose={() => setError("")} sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Button
        size="small"
        disabled={active || tests.length === 0}
        onClick={allChosen ? () => setChosen([]) : selectAll}
      >
        {allChosen ? "Select none" : "Select all"}
      </Button>
      <List dense>
        {tests.map((test) => (
          <ListItem key={test.name} disablePadding>
            <ListItemButton onClick={() => toggle(test.name)} disabled={active}>
              <Checkbox
                edge="start"
                checked={chosen.includes(test.name)}
                tabIndex={-1}
                disableRipple
                inputProps={{ "aria-label": test.name }}
              />
              <ListItemText primary={test.name} secondary={test.checks} />
              <Chip
                size="small"
                sx={{ ml: 2 }}
                color={effectsOf(test).length ? "warning" : "success"}
                label={effectsOf(test).length ? "moves / light" : "only reads"}
              />
            </ListItemButton>
          </ListItem>
        ))}
      </List>

      <Box sx={{ display: "flex", gap: 2, my: 2 }}>
        <Button
          variant="contained"
          disabled={active || chosen.length === 0}
          onClick={() => (risky.length ? setConfirmOpen(true) : start(chosen))}
        >
          Start {chosen.length} {chosen.length === 1 ? "test" : "tests"}
        </Button>
        <Button
          variant="outlined"
          color="error"
          disabled={status?.state !== "running"}
          onClick={() => run(apiStopAutomatedTests)}
        >
          Stop
        </Button>
        {status?.hasReport && (
          <Button variant="outlined" onClick={() => window.open(automatedTestReportUrl(), "_blank", "noopener")}>
            Open report (PDF)
          </Button>
        )}
        {status?.reportsFolder && (
          <Button variant="outlined" onClick={() => openInFileManager(status.reportsFolder)}>
            Test history
          </Button>
        )}
      </Box>

      {active && (
        <Box sx={{ mb: 2 }}>
          <LinearProgress sx={{ mb: 1 }} />
          <Typography variant="caption" color="textSecondary">
            {status.state === "stopping"
              ? "Stopping: the tests put back what they changed (up to 90 s)..."
              : "Running. Do not use the microscope until the tests have ended."}
          </Typography>
        </Box>
      )}
      {result && (
        <Alert severity={result[0]} sx={{ mb: 2 }}>
          {result[1]}
        </Alert>
      )}
      {log && (
        <Box
          component="pre"
          ref={logRef}
          sx={{
            m: 0, p: 1.5, maxHeight: 360, overflow: "auto", fontSize: 12,
            whiteSpace: "pre-wrap", bgcolor: "action.hover", borderRadius: 1,
          }}
        >
          {log}
        </Box>
      )}

      <Dialog open={confirmOpen} onClose={() => setConfirmOpen(false)}>
        <DialogTitle>Start tests that act on the microscope?</DialogTitle>
        <DialogContent>
          <Alert severity="warning" sx={{ mb: 2 }}>
            {moves && <Typography variant="subtitle2">These tests move the stage.</Typography>}
            {EMERGENCY} Stop on this page is not an emergency stop.
          </Alert>
          {needs.map((need) => (
            <Alert key={need} severity="warning" sx={{ mb: 2 }}>{need}</Alert>
          ))}
          {risky.map((test) => (
            <Box key={test.name} sx={{ mb: 1.5 }}>
              <Typography variant="subtitle2">{test.name}</Typography>
              {effectsOf(test).filter((e) => !e.startsWith("NEEDS")).map((effect) => (
                <Typography key={effect} variant="body2">{effect}</Typography>
              ))}
            </Box>
          ))}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmOpen(false)}>Cancel</Button>
          {hasCalibration && withoutCalibration.length > 0 && (
            <Button variant="outlined" color="warning" onClick={() => start(withoutCalibration)}>
              Start without calibration
            </Button>
          )}
          <Button variant="contained" color="warning" onClick={() => start(chosen)}>
            {hasCalibration ? "Start with calibration" : "Start"}
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default AutomatedTestPanel;
