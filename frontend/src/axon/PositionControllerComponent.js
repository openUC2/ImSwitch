import React, { useEffect, useRef, useState } from "react";

import {
  Box,
  Button,
  ButtonGroup,
  Typography,
  useTheme,
  useMediaQuery,
} from "@mui/material";

import apiPositionerControllerMovePositioner from "../backendapi/apiPositionerControllerMovePositioner.js";
import apiPositionerControllerMovePositionerForever from "../backendapi/apiPositionerControllerMovePositionerForever.js";
import useStageJog from "../hooks/useStageJog.js";
import useMotorSteps, { MOTOR_STEP } from "../hooks/useMotorSteps.js";
import { useT } from "../i18n";

// µm; one step of the motor comes on top as the smallest (hooks/useMotorSteps.js)
const XY_SIZES = [1, 10, 100, 1000];
// 5 and 10: focusing by hand at 10x and 20x
const Z_SIZES = [1, 5, 10, 50, 100, 500];
const validXYStepSizes = [MOTOR_STEP, ...XY_SIZES];
const validZStepSizes = [MOTOR_STEP, ...Z_SIZES];
const STORAGE_KEY = "imswitch-stage-control-step-sizes";

//##################################################################################
const PositionControllerComponent = () => {
  const t = useT();
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));

  const [xyStepSize, setXYStepSize] = useState(() => {
    try {
      const saved = JSON.parse(
        window.localStorage.getItem(STORAGE_KEY) || "{}",
      );
      return validXYStepSizes.includes(saved.xy) ? saved.xy : 100;
    } catch {
      return 100;
    }
  });

  const [zStepSize, setZStepSize] = useState(() => {
    try {
      const saved = JSON.parse(
        window.localStorage.getItem(STORAGE_KEY) || "{}",
      );
      return validZStepSizes.includes(saved.z) ? saved.z : 100;
    } catch {
      return 100;
    }
  });

  const { stepOf, choicesFor } = useMotorSteps();
  const stepX = stepOf("X", xyStepSize);
  const stepY = stepOf("Y", xyStepSize);
  const stepZ = stepOf("Z", zStepSize);

  const continuousMoveSpeed = 5000; // Speed for continuous movement

  useEffect(() => {
    try {
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ xy: xyStepSize, z: zStepSize }),
      );
    } catch {
      // Ignore storage write issues in private browsing or restricted envs.
    }
  }, [xyStepSize, zStepSize]);

  // Track pressed keys, their timers, and whether continuous mode was triggered
  const keyTimersRef = useRef({});
  const keyPressedRef = useRef({});
  const continuousModeTriggeredRef = useRef({}); // Track if continuous mode was activated

  // On-screen buttons: step on press, continuous travel after a 1 s hold,
  // stop on release (state is kept per axis inside the hook).
  const { jogHandlers } = useStageJog({ holdDelayMs: 1000 });

  //##################################################################################
  const movePositioner = (axis, dist) => {
    apiPositionerControllerMovePositioner({
      axis,
      dist,
      isAbsolute: false,
    })
      .catch((error) => {
        console.error(`Move ${axis} by ${dist} error:`, error);
      });
  };

  //##################################################################################
  // Move positioner continuously (forever mode)
  const movePositionerForever = (axis, speed, is_stop) => {
    apiPositionerControllerMovePositionerForever({
      axis,
      speed,
      is_stop,
    })
      .catch((error) => {
        console.error(`Move forever ${axis} error:`, error);
      });
  };

  //##################################################################################
  // Keyboard event handlers
  const handleKeyDown = (event) => {
    if (
      [
        "ArrowLeft",
        "ArrowRight",
        "ArrowUp",
        "ArrowDown",
        "PageUp",
        "PageDown",
      ].includes(event.key)
    ) {
      event.preventDefault();
    }

    if (event.repeat) {
      return;
    }

    if (keyPressedRef.current[event.key]) {
      return;
    }

    keyPressedRef.current[event.key] = true;
    continuousModeTriggeredRef.current[event.key] = false;

    if (keyTimersRef.current[event.key]) {
      clearTimeout(keyTimersRef.current[event.key]);
    }

    keyTimersRef.current[event.key] = setTimeout(() => {
      continuousModeTriggeredRef.current[event.key] = true;
      delete keyTimersRef.current[event.key];

      let axis = null;
      let speed = continuousMoveSpeed;

      switch (event.key) {
        case "ArrowLeft":
          axis = "X";
          speed = -continuousMoveSpeed;
          break;
        case "ArrowRight":
          axis = "X";
          speed = continuousMoveSpeed;
          break;
        case "ArrowUp":
          axis = "Y";
          speed = -continuousMoveSpeed;
          break;
        case "ArrowDown":
          axis = "Y";
          speed = continuousMoveSpeed;
          break;
        case "PageUp":
          axis = "Z";
          speed = continuousMoveSpeed;
          break;
        case "PageDown":
          axis = "Z";
          speed = -continuousMoveSpeed;
          break;
        default:
          return;
      }

      if (axis) {
        movePositionerForever(axis, speed, false);
      }
    }, 1000);
  };

  //##################################################################################
  const handleKeyUp = (event) => {
    if (!keyPressedRef.current[event.key]) {
      return;
    }

    // Keyboard steps use the same selectors and directions as the on-screen buttons.
    let axis = null;
    let dist = 0;

    switch (event.key) {
      case "ArrowLeft":
        axis = "X";
        dist = -stepX;
        break;
      case "ArrowRight":
        axis = "X";
        dist = stepX;
        break;
      case "ArrowUp":
        axis = "Y";
        dist = -stepY;
        break;
      case "ArrowDown":
        axis = "Y";
        dist = stepY;
        break;
      case "PageUp":
        axis = "Z";
        dist = stepZ;
        break;
      case "PageDown":
        axis = "Z";
        dist = -stepZ;
        break;
      default:
        keyPressedRef.current[event.key] = false;
        delete continuousModeTriggeredRef.current[event.key];
        if (keyTimersRef.current[event.key]) {
          clearTimeout(keyTimersRef.current[event.key]);
          delete keyTimersRef.current[event.key];
        }
        return;
    }

    const wasContinuousMode = continuousModeTriggeredRef.current[event.key];

    if (keyTimersRef.current[event.key]) {
      clearTimeout(keyTimersRef.current[event.key]);
      delete keyTimersRef.current[event.key];
    }

    if (wasContinuousMode) {
      if (axis) {
        movePositionerForever(axis, continuousMoveSpeed, true);
      }
    } else if (axis) {
      movePositioner(axis, dist);
    }

    keyPressedRef.current[event.key] = false;
    delete continuousModeTriggeredRef.current[event.key];
  };

  //##################################################################################
  // Keys are handled on this pad's own element (see onKeyDown/onKeyUp below),
  // not on window: the wrapper mounts a pad in both the PiP window and the
  // camera viewport, and two window listeners moved the stage twice per press.
  useEffect(() => {
    const keyTimers = keyTimersRef.current;
    return () => {
      Object.values(keyTimers).forEach((timer) => clearTimeout(timer));
      keyTimersRef.current = {};
      keyPressedRef.current = {};
      continuousModeTriggeredRef.current = {};
    };
  }, []);

  //##################################################################################
  const buttonSize = isMobile ? 60 : 48;
  const buttonStyle = {
    minHeight: buttonSize,
    minWidth: buttonSize,
    maxHeight: buttonSize,
    maxWidth: buttonSize,
    fontSize: isMobile ? "1.2rem" : "0.9rem",
    touchAction: "manipulation",
    userSelect: "none",
    padding: 0,
  };

  return (
    <Box
      tabIndex={0}
      onKeyDown={handleKeyDown}
      onKeyUp={handleKeyUp}
      sx={{ outline: "none" }}
    >
      <Box
        sx={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 1,
          mb: 1,
        }}
      >
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Typography variant="caption" sx={{ fontWeight: 700, opacity: 0.8 }}>
            XY
          </Typography>
          <ButtonGroup
            size="small"
            sx={{ height: 24 }}
            aria-label={t("XY step size")}
          >
            {choicesFor("X", XY_SIZES).map(({ value, label }) => (
              <Button
                key={value}
                variant={xyStepSize === value ? "contained" : "outlined"}
                onClick={() => setXYStepSize(value)}
                title={value === MOTOR_STEP ? t("One motor step, {label} µm", { label }) : `${label} µm`}
                sx={{
                  minWidth: 0,
                  px: 0.75,
                  py: 0,
                  fontSize: "0.65rem",
                  lineHeight: 1,
                }}
              >
                {label}
              </Button>
            ))}
          </ButtonGroup>
        </Box>

        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Typography variant="caption" sx={{ fontWeight: 700, opacity: 0.8 }}>
            Z
          </Typography>
          <ButtonGroup
            size="small"
            sx={{ height: 24 }}
            aria-label={t("Z step size")}
          >
            {choicesFor("Z", Z_SIZES).map(({ value, label }) => (
              <Button
                key={value}
                variant={zStepSize === value ? "contained" : "outlined"}
                onClick={() => setZStepSize(value)}
                title={value === MOTOR_STEP ? t("One motor step, {label} µm", { label }) : `${label} µm`}
                sx={{
                  minWidth: 0,
                  px: 0.75,
                  py: 0,
                  fontSize: "0.65rem",
                  lineHeight: 1,
                }}
              >
                {label}
              </Button>
            ))}
          </ButtonGroup>
        </Box>
      </Box>

      <div
        className="arrow-container"
        style={{
          padding: isMobile ? "16px" : "10px",
          display: "grid",
          gridTemplateColumns: `repeat(3, ${buttonSize}px)`,
          gridTemplateRows: `repeat(2, ${buttonSize}px)`,
          gap: isMobile ? "8px" : "4px",
          width: "fit-content",
        }}
      >
        <Button
          variant="contained"
          {...jogHandlers("Z", {
            dist: -stepZ,
            speed: -continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          Z-
        </Button>
        <Button
          variant="contained"
          {...jogHandlers("Y", {
            dist: -stepY,
            speed: -continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          Y↑
        </Button>
        <Button
          variant="contained"
          {...jogHandlers("Z", {
            dist: stepZ,
            speed: continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          Z+
        </Button>
        <Button
          variant="contained"
          {...jogHandlers("X", {
            dist: -stepX,
            speed: -continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          X←
        </Button>
        <Button
          variant="contained"
          {...jogHandlers("Y", {
            dist: stepY,
            speed: continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          Y↓
        </Button>
        <Button
          variant="contained"
          {...jogHandlers("X", {
            dist: stepX,
            speed: continuousMoveSpeed,
          })}
          sx={buttonStyle}
        >
          X→
        </Button>
      </div>
    </Box>
  );
};
//##################################################################################
export default PositionControllerComponent;
