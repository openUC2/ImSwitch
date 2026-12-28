import React, { useState, useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Typography,
  Box,
  Paper,
  Button,
  Grid,
  Alert,
} from "@mui/material";
import {
  Save as SaveIcon,
  Visibility as FocusIcon,
} from "@mui/icons-material";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import PositionControllerComponent from "../../axon/PositionControllerComponent";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice.js";
import * as positionSlice from "../../state/slices/PositionSlice.js";

import apiObjectiveControllerMoveToObjective from "../../backendapi/apiObjectiveControllerMoveToObjective.js";
import apiPositionerControllerGetPositions from "../../backendapi/apiPositionerControllerGetPositions.js";
import apiObjectiveControllerSetPositions from "../../backendapi/apiObjectiveControllerSetPositions.js";
import { useT } from "../../i18n";

const WizardStep5 = ({ hostIP, hostPort, onNext, onBack, activeStep, totalSteps }) => {
  const t = useT();
  const dispatch = useDispatch();
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  const positionState = useSelector(positionSlice.getPositionState);

  const [movedToObjective2, setMovedToObjective2] = useState(false);
  const [currentPositions, setCurrentPositions] = useState({
    X: null,
    Y: null,
    Z: null,
    A: null,
  });

  useEffect(() => {
    const fetchPos = () => {
      apiPositionerControllerGetPositions()
        .then((data) => {
          if (data.ESP32Stage) {
            setCurrentPositions({
              X: data.ESP32Stage.X,
              Y: data.ESP32Stage.Y,
              Z: data.ESP32Stage.Z,
              A: data.ESP32Stage.A,
            });
            dispatch(objectiveSlice.setCurrentZ(data.ESP32Stage.Z));
            dispatch(objectiveSlice.setCurrentA(data.ESP32Stage.A));
          } else if (data.VirtualStage) {
            setCurrentPositions({
              X: data.VirtualStage.X,
              Y: data.VirtualStage.Y,
              Z: data.VirtualStage.Z,
              A: data.VirtualStage.A,
            });
            dispatch(objectiveSlice.setCurrentZ(data.VirtualStage.Z));
            dispatch(objectiveSlice.setCurrentA(data.VirtualStage.A));
          }
        })
        .catch((err) => {
          console.error("Error fetching current positions:", err);
        });
    };
    fetchPos();
    const interval = setInterval(fetchPos, 1000);
    return () => clearInterval(interval);
  }, [dispatch]);

  const fetchCurrentPositions = () => {
    apiPositionerControllerGetPositions()
      .then((data) => {
        if (data.ESP32Stage) {
          setCurrentPositions({
            X: data.ESP32Stage.X,
            Y: data.ESP32Stage.Y,
            Z: data.ESP32Stage.Z,
            A: data.ESP32Stage.A,
          });
          dispatch(objectiveSlice.setCurrentZ(data.ESP32Stage.Z));
          dispatch(objectiveSlice.setCurrentA(data.ESP32Stage.A));
        } else if (data.VirtualStage) {
          setCurrentPositions({
            X: data.VirtualStage.X,
            Y: data.VirtualStage.Y,
            Z: data.VirtualStage.Z,
            A: data.VirtualStage.A,
          });
          dispatch(objectiveSlice.setCurrentZ(data.VirtualStage.Z));
          dispatch(objectiveSlice.setCurrentA(data.VirtualStage.A));
        }
      })
      .catch((err) => {
        console.error("Error fetching current positions:", err);
      });
  };

  const handleSwitchToObjective2 = () => {
    apiObjectiveControllerMoveToObjective(1)
      .then((data) => {
        dispatch(objectiveSlice.setCurrentObjective(1));
        setMovedToObjective2(true);
        setTimeout(fetchCurrentPositions, 1000);
      })
      .catch((err) => {
        console.error("Error switching to objective 1:", err);
      });
  };

  const handleSaveZ1Position = () => {
    const zVal = currentPositions.Z ?? positionState.z;
    if (zVal == null) return;
    if (!window.confirm(t("Save Z1 focus position as {zVal}?", { zVal }))) return;
    apiObjectiveControllerSetPositions({
      z1: zVal,
      isBlocking: false,
    })
      .then(() => {
        dispatch(objectiveSlice.setPosZ1(zVal));
      })
      .catch((err) => {
        console.error("Error setting Z1:", err);
      });
  };

  return (
    <Box sx={{ p: 2 }}>
      <Typography variant="h5" gutterBottom>
        {t("Step 5: Calibrate Focus Position Z1")}
      </Typography>
      
      <Alert severity="info" sx={{ mb: 3 }}>
        {t("Switch to objective 2, find the same feature (or a similar one), achieve sharp focus, and save the Z1 focus position.")}
      </Alert>

      <Grid container spacing={3}>
        {/* Live View */}
        <Grid item xs={12} md={6}>
          <Paper elevation={2} sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              {t("Live View with XYZ Controls")}
            </Typography>
            <Box sx={{ height: '400px', border: '1px solid #ccc' }}>
              <LiveViewControlWrapper />
            </Box>
            {/* XYZ Joystick Controls */}
            <Box sx={{ mt: 2, display: 'flex', justifyContent: 'center' }}>
              <PositionControllerComponent />
            </Box>
          </Paper>
        </Grid>

        {/* Controls */}
        <Grid item xs={12} md={6}>
          <Paper elevation={2} sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              {t("1. Switch to Objective 2")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("Switch to the second objective to calibrate its focus position.")}
            </Typography>
            <Button
              variant="contained"
              color="secondary"
              onClick={handleSwitchToObjective2}
              disabled={movedToObjective2}
            >
              {movedToObjective2 ? t("On Objective 2 ✓") : t("Switch to Objective 2")}
            </Button>
          </Paper>

          <Paper elevation={2} sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              <FocusIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              {t("2. Find Focus")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("Use the XYZ joystick controls to:")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              {t("• Navigate to the same feature you used for Z0 calibration (or a similar feature)")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              {t("• Adjust the Z position to achieve sharp focus with objective 2")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("• The focus position may be different due to objective variations")}
            </Typography>
          </Paper>

          <Paper elevation={2} sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              <SaveIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              {t("3. Save Z1 Focus Position")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("Current Positions:")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              X: <strong>{positionState.x ?? currentPositions.X ?? "—"}</strong>,
              Y: <strong>{positionState.y ?? currentPositions.Y ?? "—"}</strong>
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              Z: <strong>{positionState.z ?? currentPositions.Z ?? "—"}</strong>,
              A: <strong>{positionState.a ?? currentPositions.A ?? "—"}</strong>
            </Typography>
            <Button
              variant="contained"
              color="success"
              onClick={handleSaveZ1Position}
              disabled={!movedToObjective2 || (currentPositions.Z == null && positionState.z == null)}
              startIcon={<SaveIcon />}
            >
              {t("Save Current Z as Z1")}
            </Button>
          </Paper>

          {/* Summary of calibrated positions */}
          <Paper elevation={1} sx={{ p: 2, mt: 2, backgroundColor: "secondary.main" }}>
            <Typography variant="h6" gutterBottom>
              {t("Calibration Summary")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              {t("X0 (Slot 1):")} <strong>{objectiveState.posX0 || t("Not set")}</strong>
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              {t("X1 (Slot 2):")} <strong>{objectiveState.posX1 || t("Not set")}</strong>
            </Typography>
            <Typography variant="body2" sx={{ mb: 1 }}>
              {t("Z0 (Focus 1):")} <strong>{objectiveState.posZ0 || t("Not set")}</strong>
            </Typography>
            <Typography variant="body2">
              {t("Z1 (Focus 2):")} <strong>{objectiveState.posZ1 || t("Not set")}</strong>
            </Typography>
          </Paper>
        </Grid>
      </Grid>

      <Alert severity="success" sx={{ mt: 3 }}>
        <strong>{t("Almost Done!")}</strong>{" "}
        {t("Once you save the Z1 position, you'll have completed the full objective calibration process.")}
      </Alert>
    </Box>
  );
};

export default WizardStep5;