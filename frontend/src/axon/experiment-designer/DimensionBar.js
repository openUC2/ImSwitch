import React from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Typography, IconButton, Tooltip } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import RadioButtonUncheckedIcon from "@mui/icons-material/RadioButtonUnchecked";
import LocationOnIcon from "@mui/icons-material/LocationOn";
import TuneIcon from "@mui/icons-material/Tune";
import CenterFocusStrongIcon from "@mui/icons-material/CenterFocusStrong";
import AccessTimeIcon from "@mui/icons-material/AccessTime";
import GridOnIcon from "@mui/icons-material/GridOn";
import SaveAltIcon from "@mui/icons-material/SaveAlt";
import LandscapeIcon from "@mui/icons-material/Landscape";
import BiotechIcon from "@mui/icons-material/Biotech";

import { getExperimentState } from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import { DIMENSIONS } from "../../state/slices/ExperimentUISlice";
import * as focusMapSlice from "../../state/slices/FocusMapSlice";
import { getObjectiveState } from "../../state/slices/ObjectiveSlice";
import { getParameterRangeState } from "../../state/slices/ParameterRangeSlice";
import { useT } from "../../i18n";
import { isStepOn, stepSummaries } from "./experimentSteps";

/**
 * Dimension configuration with icons and labels
 */
const DIMENSION_CONFIG = {
  [DIMENSIONS.POSITIONS]: {
    label: "Positions",
    icon: LocationOnIcon,
    alwaysEnabled: true,
  },
  [DIMENSIONS.CHANNELS]: {
    label: "Channels",
    icon: TuneIcon,
    alwaysEnabled: true,
  },
  [DIMENSIONS.Z_FOCUS]: {
    label: "Z / Focus",
    icon: CenterFocusStrongIcon,
    alwaysEnabled: false,
  },
  [DIMENSIONS.FOCUS_MAP]: {
    label: "Focus Map",
    icon: LandscapeIcon,
    alwaysEnabled: false,
  },
  [DIMENSIONS.TIME]: {
    label: "Time",
    icon: AccessTimeIcon,
    alwaysEnabled: false,
  },
  [DIMENSIONS.TILING]: {
    label: "Tiling",
    icon: GridOnIcon,
    alwaysEnabled: false,
  },
  [DIMENSIONS.OUTPUT]: {
    label: "Output",
    icon: SaveAltIcon,
    alwaysEnabled: true,
  },
  [DIMENSIONS.OBJECTIVE]: {
    label: "Objective",
    icon: BiotechIcon,
    alwaysEnabled: false,
  },
};

/**
 * Single dimension tab item. Grey: optional and off; green: set; amber and pulsing: Start waits
 * for it (user feedback 2026-12-22: "if something is not filled in, it blinks until you fill it
 * in", "and then it's green when it's done").
 */
const DimensionTab = ({ 
  config, 
  number,
  isExpanded, 
  isEnabled, 
  isMissing,
  summary,
  onToggleEnabled, 
  onExpand 
}) => {
  const t = useT();
  const theme = useTheme();
  const IconComponent = config.icon;
  
  // Determine visual states
  const isActive = isExpanded;
  const amber = theme.palette.warning.main;
  
  // Calculate styles based on state
  const getBackgroundColor = () => {
    if (isActive) {
      return alpha(theme.palette.primary.main, 0.15);
    }
    if (isMissing) {
      return alpha(amber, 0.08);
    }
    if (isEnabled) {
      return alpha(theme.palette.success.main, 0.08);
    }
    return "transparent";
  };
  
  const getTextColor = () => {
    if (isMissing) {
      return amber;
    }
    if (isActive) {
      return theme.palette.primary.main;
    }
    if (isEnabled) {
      return theme.palette.text.primary;
    }
    return theme.palette.text.secondary;
  };

  return (
    <Box
      onClick={onExpand}
      sx={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        padding: "8px 4px",
        minWidth: 0,
        cursor: "pointer",
        borderRadius: "8px 8px 0 0",
        borderBottom: isActive ? `2px solid ${theme.palette.primary.main}` : "2px solid transparent",
        backgroundColor: getBackgroundColor(),
        transition: "all 0.2s ease-in-out",
        position: "relative",
        "&:hover": {
          backgroundColor: alpha(theme.palette.action.hover, 0.1),
        },
        ...(isMissing && {
          "@keyframes stepMissing": {
            "0%, 100%": { boxShadow: `inset 0 0 0 1px ${alpha(amber, 0.35)}` },
            "50%": { boxShadow: `inset 0 0 0 2px ${amber}`, backgroundColor: alpha(amber, 0.25) },
          },
          animation: "stepMissing 1.6s ease-in-out infinite",
          "@media (prefers-reduced-motion: reduce)": {
            animation: "none",
            boxShadow: `inset 0 0 0 2px ${amber}`,
          },
        }),
      }}
    >
      {/* Enable/disable toggle - only for non-always-enabled dimensions */}
      {!config.alwaysEnabled && (
        <Tooltip title={isEnabled ? t("Disable dimension") : t("Enable dimension")}>
          <IconButton
            size="small"
            onClick={(e) => {
              e.stopPropagation();
              onToggleEnabled();
            }}
            sx={{
              position: "absolute",
              top: 2,
              right: 2,
              padding: "2px",
              opacity: 0.7,
              "&:hover": { opacity: 1 },
            }}
          >
            {isEnabled ? (
              <CheckCircleIcon 
                sx={{ fontSize: 14, color: theme.palette.success.main }} 
              />
            ) : (
              <RadioButtonUncheckedIcon 
                sx={{ fontSize: 14, color: theme.palette.text.disabled }} 
              />
            )}
          </IconButton>
        </Tooltip>
      )}
      
      {/* Icon */}
      <IconComponent 
        sx={{ 
          fontSize: 20, 
          color: getTextColor(),
          mb: 0.5,
        }} 
      />
      
      {/* Label, numbered in the order the steps are set */}
      <Typography
        variant="caption"
        sx={{
          fontWeight: isActive ? 600 : 500,
          color: getTextColor(),
          fontSize: "0.75rem",
          lineHeight: 1.2,
          textAlign: "center",
        }}
      >
        {number}. {t(config.label)}
      </Typography>
      {isMissing && (
        <Typography variant="caption" sx={{ fontSize: "0.65rem", fontWeight: 600, color: amber, mt: 0.25 }}>
          {t("to fill in")}
        </Typography>
      )}
      {/* Optional steps say so while they are off: nothing to do there */}
      {!isMissing && !config.alwaysEnabled && !isEnabled && (
        <Typography variant="caption" sx={{ fontSize: "0.6rem", color: theme.palette.text.disabled, mt: 0.25 }}>
          {t("optional")}
        </Typography>
      )}
      
      {/* Summary - shown below when enabled */}
      {!isMissing && isEnabled && summary && (
        <Typography
          variant="caption"
          sx={{
            fontSize: "0.65rem",
            color: theme.palette.text.secondary,
            maxWidth: "100%",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            mt: 0.25,
          }}
          title={summary}
        >
          {summary}
        </Typography>
      )}
    </Box>
  );
};

/**
 * DimensionBar - Top-level navigation for experiment dimensions
 * 
 * Shows tabs for: Positions | Channels | Z/Focus | Time | Tiling | Output
 * Each tab can be enabled/disabled and shows configuration status.
 * `missing`: the steps Start still waits for.
 */
const DimensionBar = ({ missing = [] }) => {
  const t = useT();
  const dispatch = useDispatch();
  const theme = useTheme();
  
  // Get UI state
  const experimentUI = useSelector(experimentUISlice.getExperimentUIState);
  const { expandedDimension, dimensions } = experimentUI;
  const focusMap = useSelector(focusMapSlice.getFocusMapState);
  const summaries = stepSummaries(
    {
      experiment: useSelector(getExperimentState),
      experimentUI,
      parameterRange: useSelector(getParameterRangeState),
      objective: useSelector(getObjectiveState),
      focusMap,
    },
    t,
  );

  const toggle = (dimension, on) => {
    if (dimension === DIMENSIONS.FOCUS_MAP) dispatch(focusMapSlice.setFocusMapEnabled(on));
    // its panel stays open with the switch when the map is turned off
    if (dimension !== DIMENSIONS.FOCUS_MAP || on)
      dispatch(experimentUISlice.setDimensionEnabled({ dimension, enabled: on }));
  };
  
  // Dimension order for display
  const dimensionOrder = [
    DIMENSIONS.POSITIONS,
    DIMENSIONS.CHANNELS,
    DIMENSIONS.OBJECTIVE,
    DIMENSIONS.Z_FOCUS,
    DIMENSIONS.FOCUS_MAP,
    DIMENSIONS.TIME,
    DIMENSIONS.TILING,
    DIMENSIONS.OUTPUT,
  ];

  return (
    <Box
      sx={{
        containerType: "inline-size",
        borderBottom: `1px solid ${theme.palette.divider}`,
        backgroundColor: alpha(theme.palette.background.paper, 0.5),
        paddingX: 1,
        paddingTop: 1,
      }}
    >
      {/* All steps are always in view: one row, or two rows of four beside a wide map */}
      <Box
        sx={{
          display: "grid",
          gridTemplateColumns: "repeat(8, minmax(0, 1fr))",
          gap: 0.5,
          "@container (max-width: 719px)": { gridTemplateColumns: "repeat(4, minmax(0, 1fr))" },
        }}
      >
      {dimensionOrder.map((dimension, index) => {
        const config = DIMENSION_CONFIG[dimension];
        const isEnabled = isStepOn(dimension, experimentUI, focusMap.config);

        return (
          <DimensionTab
            key={dimension}
            config={config}
            number={index + 1}
            isExpanded={expandedDimension === dimension}
            isEnabled={isEnabled}
            isMissing={missing.includes(dimension)}
            summary={summaries[dimension]}
            onToggleEnabled={() => toggle(dimension, !isEnabled)}
            onExpand={() => {
              // Only expand enabled dimensions or always-enabled ones
              if (dimensions[dimension]?.enabled || config.alwaysEnabled) {
                dispatch(experimentUISlice.setExpandedDimension(dimension));
              } else {
                // If clicking a disabled dimension, enable it first
                dispatch(experimentUISlice.setDimensionEnabled({ dimension, enabled: true }));
              }
            }}
          />
        );
      })}
      </Box>
    </Box>
  );
};

export default DimensionBar;
