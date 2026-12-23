import React, { useState, useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Typography,
  Box,
  Paper,
  Button,
  Grid,
  TextField,
  Alert,
} from "@mui/material";
import {
  Home as HomeIcon,
  CenterFocusStrong as CenterIcon,
  Save as SaveIcon,
} from "@mui/icons-material";
import LiveViewControlWrapper from "../../axon/LiveViewControlWrapper";
import * as objectiveSlice from "../../state/slices/ObjectiveSlice.js";

import apiPositionerControllerMovePositioner from "../../backendapi/apiPositionerControllerMovePositioner.js";
import apiObjectiveControllerCalibrateObjective from "../../backendapi/apiObjectiveControllerCalibrateObjective.js";
import apiPositionerControllerGetPositions from "../../backendapi/apiPositionerControllerGetPositions.js";
import apiObjectiveControllerSetPositions from "../../backendapi/apiObjectiveControllerSetPositions.js";
import apiObjectiveControllerSetObjectiveParameters from "../../backendapi/apiObjectiveControllerSetObjectiveParameters.js";
import fetchObjectiveControllerGetCurrentObjective from "../../middleware/fetchObjectiveControllerGetCurrentObjective.js";
import fetchObjectiveControllerGetStatus from "../../middleware/fetchObjectiveControllerGetStatus.js";
import { useT } from "../../i18n";

const WizardStep2 = ({ hostIP, hostPort, onNext, onBack, activeStep, totalSteps }) => {
  const t = useT();
  const dispatch = useDispatch();
  const objectiveState = useSelector(objectiveSlice.getObjectiveState);
  
  const [isHomed, setIsHomed] = useState(false);
  const [isMovedToSlot1, setIsMovedToSlot1] = useState(false);
  const [currentPosition, setCurrentPosition] = useState(null);
  const [objectiveInfo, setObjectiveInfo] = useState({
    magnification: objectiveState.magnification || '',
    name: objectiveState.objectivName || '',
    pixelsize: objectiveState.pixelsize || '',
    NA: objectiveState.NA || '',
  });
  const [customPosition, setCustomPosition] = useState('');

  useEffect(() => {
    // Fetch current position when component mounts
    const fetchPos = () => {
      apiPositionerControllerGetPositions()
        .then((data) => {
          if (data.ESP32Stage) {
            setCurrentPosition(data.ESP32Stage.A);
            dispatch(objectiveSlice.setCurrentA(data.ESP32Stage.A));
          } else if (data.VirtualStage) {
            setCurrentPosition(data.VirtualStage.A);
            dispatch(objectiveSlice.setCurrentA(data.VirtualStage.A));
          }
        })
        .catch((err) => {
          console.error("Error fetching current position:", err);
        });
    };
    fetchPos();
  }, [dispatch]);

  const fetchCurrentPosition = () => {
    apiPositionerControllerGetPositions()
      .then((data) => {
        if (data.ESP32Stage) {
          setCurrentPosition(data.ESP32Stage.A);
          dispatch(objectiveSlice.setCurrentA(data.ESP32Stage.A));
        } else if (data.VirtualStage) {
          setCurrentPosition(data.VirtualStage.A);
          dispatch(objectiveSlice.setCurrentA(data.VirtualStage.A));
        }
      })
      .catch((err) => {
        console.error("Error fetching current position:", err);
      });
  };

  const handleHome = () => {
    apiObjectiveControllerCalibrateObjective()
      .then((data) => {
        console.info("Calibrate/Home response");
        setIsHomed(true);
        fetchObjectiveControllerGetCurrentObjective(dispatch);
        fetchCurrentPosition();
      })
      .catch((err) => {
        console.error("Failed to calibrate the objective", err);
      });
  };

  const handleMoveToSlot1 = () => {
    setIsMovedToSlot1(false); // Reset state for movement feedback
    if (objectiveState.posX0 !== null && objectiveState.posX0 !== undefined) {
      // Move to existing X0 position
      apiPositionerControllerMovePositioner({ // TODO use /ObjectiveController/moveToObjective?slot=0 instead 
        axis: "A",
        dist: objectiveState.posX0,
        isAbsolute: true,
        isBlocking: false,
      })
        .then(() => {
          setIsMovedToSlot1(true);
          fetchCurrentPosition();
        })
        .catch((err) => {
          console.error("Error moving to slot 1:", err);
        });
    } else {
      // No X0 position set, just mark as moved to slot 1
      setIsMovedToSlot1(true);
    }
  };

  const movePositioner = (dist) => {
    apiPositionerControllerMovePositioner({
      axis: "A",
      dist: dist,
      isAbsolute: false,
      isBlocking: false,
    })
      .then((positionerResponse) => {
        console.log(`Move by ${dist} successful:`, positionerResponse);
        // Update current position after move
        setTimeout(fetchCurrentPosition, 500); // Small delay to ensure position is updated
      })
      .catch((error) => {
        console.log(`Move by ${dist} error:`, error);
      });
  };

  const handleSaveX0Position = () => {
    if (currentPosition == null) return;
    if (!window.confirm(t("Save X0 position as {currentPosition}?", { currentPosition }))) return;
    apiObjectiveControllerSetPositions({
      x0: currentPosition,
      isBlocking: false,
    })
      .then(() => {
        dispatch(objectiveSlice.setPosX0(currentPosition));
      })
      .catch((err) => {
        console.error("Error setting X0:", err);
      });
  };

  const handleObjectiveInfoChange = (field, value) => {
    setObjectiveInfo(prev => ({
      ...prev,
      [field]: value
    }));
  };

  const commitObjectiveInfo = () => {
    const params = { objectiveSlot: 0 };
    if (objectiveInfo.name) params.objectiveName = objectiveInfo.name;
    if (objectiveInfo.magnification) params.magnification = parseInt(objectiveInfo.magnification, 10);
    if (objectiveInfo.pixelsize) params.pixelsize = parseFloat(objectiveInfo.pixelsize);
    if (objectiveInfo.NA) params.NA = parseFloat(objectiveInfo.NA);
    apiObjectiveControllerSetObjectiveParameters(params)
      .then(() => {
        fetchObjectiveControllerGetStatus(dispatch);
      })
      .catch((err) => console.error("Error saving objective 1 metadata:", err));
  };

  const handleMoveToCustomPosition = (position) => {
    const pos = parseFloat(position);
    if (!isNaN(pos)) {
      apiPositionerControllerMovePositioner({
        axis: "A",
        dist: pos,
        isAbsolute: true,
        isBlocking: false,
      })
        .then(() => {
          fetchCurrentPosition();
        })
        .catch((err) => {
          console.error("Error moving to custom position:", err);
        });
    } else {
      alert(t("Invalid position value"));
    }
  };

  return (
    <Box sx={{ p: 2 }}>
      <Typography variant="h5" gutterBottom>
        {t("Step 2: Calibrate Slot 1 (X0 Position)")}
      </Typography>
      
      <Alert severity="info" sx={{ mb: 3 }}>
        {t("Home the objective lens and then move to slot 1 position. Adjust the position to center the beam spot with the crosshair center, then save the X0 position.")}
      </Alert>

      <Grid container spacing={3}>
        {/* Live View */}
        <Grid item xs={12} md={6}>
          <Paper elevation={2} sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              {t("Live View")}
            </Typography>
            <Box sx={{ height: '400px', border: '1px solid #ccc' }}>
              <LiveViewControlWrapper />
            </Box>
          </Paper>
        </Grid>

        {/* Controls */}
        <Grid item xs={12} md={6}>
          <Paper elevation={2} sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              <HomeIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              {t("1. Home the Objective")}
            </Typography>
            <Button
              variant="contained"
              color="primary"
              onClick={handleHome}
              disabled={isHomed}
              startIcon={<HomeIcon />}
            >
              {isHomed ? t("Homed ✓") : t("Home Objective")}
            </Button>
          </Paper>

          <Paper elevation={2} sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              {t("2. Move to Slot 1 or Custom Position")}
            </Typography>
            <Button
              variant="contained"
              color="secondary"
              onClick={handleMoveToSlot1}
              disabled={!isHomed}
              sx={{ mr: 2 }}
            >
              {isMovedToSlot1 ? t("Move to Slot 1 Again") : t("Move to Slot 1")}
            </Button>
            {/* Custom position input and go button */}
            <Box sx={{ display: 'inline-flex', alignItems: 'center', ml: 2 }}>
              <TextField
                label={t("Custom Position")}
                type="number"
                size="small"
                value={customPosition}
                onChange={e => setCustomPosition(e.target.value)}
                sx={{ mr: 1, width: 120 }}
                disabled={!isHomed}
              />
              <Button
                variant="outlined"
                color="primary"
                onClick={() => handleMoveToCustomPosition(customPosition)}
                disabled={!isHomed || customPosition === ''}
              >
                {t("Go")}
              </Button>
            </Box>
          </Paper>

          <Paper elevation={2} sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              <CenterIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              {t("3. Adjust Position")}
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("Current Position:")} <strong>{currentPosition ?? t("Unknown")}</strong>
            </Typography>
            <Typography variant="body2" sx={{ mb: 2 }}>
              {t("Use the buttons below to align the beam spot with the crosshair center:")}
            </Typography>
            <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
              <Button variant="outlined" onClick={() => movePositioner(-100)}>
                ←← (100)
              </Button>
              <Button variant="outlined" onClick={() => movePositioner(-10)}>
                ← (10)
              </Button>
              <Button variant="outlined" onClick={() => movePositioner(10)}>
                (10) →
              </Button>
              <Button variant="outlined" onClick={() => movePositioner(100)}>
                (100) →→
              </Button>
            </Box>
          </Paper>

          <Paper elevation={2} sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              <SaveIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              {t("4. Save X0 Position")}
            </Typography>
            <Button
              variant="contained"
              color="success"
              onClick={handleSaveX0Position}
              disabled={currentPosition == null}
              startIcon={<SaveIcon />}
            >
              {t("Save Current Position as X0")}
            </Button>
          </Paper>
        </Grid>

        {/* Objective Information */}
        <Grid item xs={12}>
          <Paper elevation={2} sx={{ p: 2 }}>
            <Typography variant="h6" gutterBottom>
              {t("Objective 1 Information")}
            </Typography>
            <Grid container spacing={2}>
              <Grid item xs={6} sm={3}>
                <TextField
                  label={t("Magnification")}
                  value={objectiveInfo.magnification}
                  onChange={(e) => handleObjectiveInfoChange('magnification', e.target.value)}
                  size="small"
                  fullWidth
                />
              </Grid>
              <Grid item xs={6} sm={3}>
                <TextField
                  label={t("Name")}
                  value={objectiveInfo.name}
                  onChange={(e) => handleObjectiveInfoChange('name', e.target.value)}
                  size="small"
                  fullWidth
                />
              </Grid>
              <Grid item xs={6} sm={3}>
                <TextField
                  label={t("Pixel Size")}
                  value={objectiveInfo.pixelsize}
                  onChange={(e) => handleObjectiveInfoChange('pixelsize', e.target.value)}
                  size="small"
                  fullWidth
                />
              </Grid>
              <Grid item xs={6} sm={3}>
                <TextField
                  label={t("NA")}
                  value={objectiveInfo.NA}
                  onChange={(e) => handleObjectiveInfoChange('NA', e.target.value)}
                  size="small"
                  fullWidth
                />
              </Grid>
              <Grid item xs={12}>
                <Button
                  variant="outlined"
                  onClick={commitObjectiveInfo}
                  sx={{ mt: 1 }}
                >
                  {t("Commit Changes")}
                </Button>
              </Grid>
            </Grid>
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default WizardStep2;