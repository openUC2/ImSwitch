// src/components/AppManager/AppManager.jsx
// Main App Manager component - provides overview and control of all ImSwitch applications
// Inspired by BlueOS but designed for microscopy workflow management

import React, { useMemo, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box,
  Card,
  CardContent,
  CardActions,
  Typography,
  Button,
  Checkbox,
  FormControlLabel,
  TextField,
  InputAdornment,
  Chip,
  Grid,
  Container,
  AppBar,
  Toolbar,
  IconButton,
  Tabs,
  Tab,
  Paper,
  Tooltip,
} from "@mui/material";
import {
  Clear as ClearIcon,
  Search as SearchIcon,
  Apps as AppsIcon,
  Tune as TuneIcon,
  Star as StarIcon,
  Code as CodeIcon,
  Computer as ComputerIcon,
  GridView as GridViewIcon,
  Refresh as RefreshIcon,
  PlayArrow as PlayArrowIcon,
} from "@mui/icons-material";
import { useTheme } from "@mui/material/styles";

// Redux imports
import {
  selectEnabledApps,
  toggleApp,
  resetToDefaults,
  enableCategory,
  disableCategory,
} from "../../state/slices/appManagerSlice";
import { selectAvailableControllers } from "../../state/slices/BackendCapabilitiesSlice";

// App registry imports
import {
  APP_REGISTRY,
  APP_CATEGORIES,
  searchApps,
  filterAppsByAvailableControllers,
} from "../../constants/appRegistry";
import { useT } from "../../i18n";

// Category metadata for UI
const CATEGORY_INFO = {
  all: {
    label: "All Apps",
    icon: AppsIcon,
    color: "#2196f3",
    description: "All available applications",
  },
  [APP_CATEGORIES.ESSENTIALS]: {
    label: "Essentials",
    icon: StarIcon,
    color: "#ff9800",
    description: "Core microscopy components (always enabled)",
  },
  [APP_CATEGORIES.APPS]: {
    label: "Applications",
    icon: AppsIcon,
    color: "#4caf50",
    description: "Microscopy applications and tools",
  },
  [APP_CATEGORIES.CALIBRATION]: {
    label: "Calibration",
    icon: TuneIcon,
    color: "#00acc1",
    description: "Hardware calibration and alignment tools",
  },
  [APP_CATEGORIES.CODING]: {
    label: "Coding",
    icon: CodeIcon,
    color: "#f44336",
    description: "Development and debugging tools",
  },
  [APP_CATEGORIES.SYSTEM]: {
    label: "System",
    icon: ComputerIcon,
    color: "#ff5722",
    description: "System configuration and utilities",
  },
};

/**
 * Individual app card component
 */
const AppCard = ({ app, isEnabled, onToggle, onLaunch }) => {
  const t = useT();
  const theme = useTheme();
  const IconComponent = app.icon;

  return (
    <Card
      elevation={2}
      sx={{
        height: "100%",
        display: "flex",
        flexDirection: "column",
        transition: "all 0.2s ease-in-out",
        "&:hover": {
          elevation: 4,
          transform: "translateY(-2px)",
        },
        borderLeft: `4px solid ${
          CATEGORY_INFO[app.category]?.color || theme.palette.primary.main
        }`,
      }}
    >
      <CardContent
        sx={{
          flexGrow: 1,
          cursor: "pointer",
          "&:hover": {
            backgroundColor: (theme) =>
              theme.palette.mode === "dark"
                ? "rgba(255, 255, 255, 0.05)"
                : "rgba(0, 0, 0, 0.02)",
          },
        }}
        onClick={() => onLaunch && onLaunch(app)}
      >
        <Box sx={{ display: "flex", alignItems: "center", mb: 2 }}>
          <IconComponent
            sx={{
              fontSize: 32,
              mr: 2,
              color: CATEGORY_INFO[app.category]?.color,
            }}
          />
          <Box sx={{ flexGrow: 1 }}>
            <Typography variant="h6" component="h3" gutterBottom>
              {t(app.name)}
            </Typography>
            <Chip
              label={t(CATEGORY_INFO[app.category]?.label || app.category)}
              size="small"
              sx={{
                backgroundColor:
                  CATEGORY_INFO[app.category]?.color ||
                  theme.palette.primary.main,
                color: "white",
                fontSize: "0.75rem",
              }}
            />
          </Box>
        </Box>

        <Typography
          variant="body2"
          color="text.secondary"
          sx={{
            display: "-webkit-box",
            WebkitLineClamp: 3,
            WebkitBoxOrient: "vertical",
            overflow: "hidden",
            lineHeight: 1.4,
            minHeight: "4.2em", // 3 lines * 1.4 line height
          }}
        >
          {t(app.description)}
        </Typography>

        {app.keywords.length > 0 && (
          <Box sx={{ mt: 2 }}>
            <Typography
              variant="caption"
              color="text.secondary"
              gutterBottom
              display="block"
            >
              {t("Keywords:")}
            </Typography>
            <Box sx={{ display: "flex", flexWrap: "wrap", gap: 0.5 }}>
              {app.keywords.slice(0, 4).map((keyword, index) => (
                <Chip
                  key={index}
                  label={keyword}
                  size="small"
                  variant="outlined"
                  sx={{ fontSize: "0.7rem", height: 20 }}
                />
              ))}
              {app.keywords.length > 4 && (
                <Chip
                  label={`+${app.keywords.length - 4}`}
                  size="small"
                  variant="outlined"
                  sx={{ fontSize: "0.7rem", height: 20 }}
                />
              )}
            </Box>
          </Box>
        )}
      </CardContent>

      <CardActions sx={{ p: 2, pt: 0 }}>
        <FormControlLabel
          control={
            <Checkbox
              checked={isEnabled}
              onChange={() => !app.essential && onToggle(app.id)}
              disabled={app.essential}
              color="primary"
            />
          }
          label={app.essential ? t("Always in the side menu") : t("Show in the side menu")}
          sx={{
            flexGrow: 1,
            "& .MuiFormControlLabel-label": {
              fontSize: "0.875rem",
              color: app.essential ? theme.palette.text.secondary : "inherit",
            },
          }}
        />

        <Tooltip title={t("Launch {name}", { name: t(app.name) })}>
          <IconButton
            size="small"
            onClick={(e) => {
              e.stopPropagation(); // Prevent triggering card click
              onLaunch && onLaunch(app);
            }}
            sx={{
              color:
                CATEGORY_INFO[app.category]?.color ||
                theme.palette.primary.main,
              "&:hover": {
                backgroundColor: `${
                  CATEGORY_INFO[app.category]?.color ||
                  theme.palette.primary.main
                }20`,
              },
            }}
          >
            <PlayArrowIcon />
          </IconButton>
        </Tooltip>
      </CardActions>
    </Card>
  );
};

/**
 * Main App Manager component
 */
const AppManager = ({ onNavigateToApp }) => {
  const t = useT();
  const dispatch = useDispatch();

  // Redux state
  const enabledApps = useSelector(selectEnabledApps);
  // of this visit only: a filter left on from last time looks as if apps were missing
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("all");
  const availableControllers = useSelector(selectAvailableControllers);
  const availableApps = useMemo(
    () =>
      filterAppsByAvailableControllers(
        Object.values(APP_REGISTRY),
        availableControllers,
      ),
    [availableControllers],
  );

  const availableAppIds = useMemo(
    () => new Set(availableApps.map((app) => app.id)),
    [availableApps],
  );

  const enabledAvailableCount = useMemo(
    () => enabledApps.filter((id) => availableAppIds.has(id)).length,
    [enabledApps, availableAppIds],
  );

  // Computed data
  const filteredApps = useMemo(() => {
    let apps = availableApps;

    // Apply search filter
    if (searchQuery.trim()) {
      apps = filterAppsByAvailableControllers(
        searchApps(searchQuery, t),
        availableControllers,
      );
    }

    // Apply category filter
    if (selectedCategory !== "all") {
      apps = apps.filter((app) => app.category === selectedCategory);
    }

    return apps;
  }, [searchQuery, selectedCategory, availableApps, availableControllers, t]);

  // Event handlers
  const handleToggleApp = (appId) => {
    dispatch(toggleApp(appId));
  };

  const handleLaunchApp = (app) => {
    // Navigate to the app if navigation handler is provided
    if (onNavigateToApp && app.pluginId) {
      onNavigateToApp(app.pluginId);
    }
  };

  const handleSearchChange = (event) => {
    setSearchQuery(event.target.value);
  };

  const handleCategoryChange = (event, newValue) => {
    setSelectedCategory(newValue);
  };

  const handleResetToDefaults = () => {
    dispatch(resetToDefaults());
  };

  const handleEnableAllInCategory = () => {
    if (selectedCategory !== "all") {
      dispatch(enableCategory(selectedCategory));
    }
  };

  const handleDisableAllInCategory = () => {
    if (
      selectedCategory !== "all" &&
      selectedCategory !== APP_CATEGORIES.ESSENTIALS
    ) {
      dispatch(disableCategory(selectedCategory));
    }
  };

  const appsIn = (category) =>
    availableApps.filter((app) => category === "all" || app.category === category).length;

  return (
    <Box sx={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      {/* Header with explanation */}
      <AppBar position="static" elevation={1}>
        <Toolbar>
          <GridViewIcon sx={{ mr: 2 }} />
          <Box sx={{ flexGrow: 1 }}>
            <Typography variant="h6" component="h1">
              {t("Customize Your Workspace")}
            </Typography>
            <Typography variant="body2" sx={{ opacity: 0.8 }}>
              {t("Only apps that work with this microscope are listed")}
            </Typography>
          </Box>

          <Typography variant="body2" sx={{ mr: 2 }}>
            {t("{enabledAvailableCount} of {availableApps} apps in the side menu", { enabledAvailableCount, availableApps: availableApps.length })}
          </Typography>

          <Tooltip title={t("Reset to defaults")}>
            <IconButton color="inherit" onClick={handleResetToDefaults}>
              <RefreshIcon />
            </IconButton>
          </Tooltip>
        </Toolbar>
      </AppBar>

      {/* Quick Help Banner */}
      <Paper
        elevation={0}
        sx={{
          bgcolor: (theme) =>
            theme.palette.mode === "dark"
              ? "rgba(156, 39, 176, 0.1)"
              : "rgba(156, 39, 176, 0.05)",
          borderBottom: 1,
          borderColor: "divider",
        }}
      >
        <Container maxWidth="lg" sx={{ py: 1 }}>
          <Typography
            variant="body2"
            sx={{ textAlign: "center", color: "text.secondary" }}
          >
            {t("Click an app to open it: it then stays in the side menu on the left. Clear its checkbox to take it out again.")}
          </Typography>
        </Container>
      </Paper>

      {/* Search and Controls */}
      <Paper elevation={0} sx={{ borderBottom: 1, borderColor: "divider" }}>
        <Container maxWidth="lg" sx={{ py: 2 }}>
          <Grid container spacing={2} alignItems="center">
            <Grid item xs={12} md={6}>
              <TextField
                fullWidth
                placeholder={t("Search apps by name, description, or keywords...")}
                value={searchQuery}
                onChange={handleSearchChange}
                variant="outlined"
                size="small"
                InputProps={{
                  startAdornment: (
                    <InputAdornment position="start">
                      <SearchIcon />
                    </InputAdornment>
                  ),
                  endAdornment: searchQuery && (
                    <InputAdornment position="end">
                      <IconButton
                        size="small"
                        edge="end"
                        aria-label={t("Clear the search")}
                        onClick={() => setSearchQuery("")}
                      >
                        <ClearIcon fontSize="small" />
                      </IconButton>
                    </InputAdornment>
                  ),
                }}
              />
            </Grid>

            <Grid item xs={12} md={6}>
              <Box sx={{ display: "flex", gap: 1, alignItems: "center" }}>
                {selectedCategory !== "all" &&
                  selectedCategory !== APP_CATEGORIES.ESSENTIALS && (
                    <>
                      <Button
                        size="small"
                        variant="outlined"
                        onClick={handleEnableAllInCategory}
                      >
                        {t("Show all")}
                      </Button>
                      <Button
                        size="small"
                        variant="outlined"
                        color="error"
                        onClick={handleDisableAllInCategory}
                      >
                        {t("Hide all")}
                      </Button>
                    </>
                  )}
              </Box>
            </Grid>
          </Grid>
        </Container>
      </Paper>

      {/* Category Tabs */}
      <Paper elevation={0} sx={{ borderBottom: 1, borderColor: "divider" }}>
        <Container maxWidth="lg">
          <Tabs
            value={selectedCategory}
            onChange={handleCategoryChange}
            variant="scrollable"
            scrollButtons="auto"
          >
            {Object.entries(CATEGORY_INFO).map(([key, info]) => {
              const IconComponent = info.icon;
              return (
                <Tab
                  key={key}
                  value={key}
                  sx={{
                    minWidth: 120, // Ensure minimum width for proper spacing
                    px: 2, // Add horizontal padding
                  }}
                  label={
                    <Box
                      sx={{
                        display: "flex",
                        alignItems: "center",
                        gap: 1.5, // Increase gap between elements
                        minWidth: 0, // Allow text to shrink if needed
                      }}
                    >
                      <IconComponent fontSize="small" />
                      <Typography
                        variant="body2"
                        sx={{
                          whiteSpace: "nowrap",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                        }}
                      >
                        {t(info.label)}
                      </Typography>
                      <Chip
                        label={appsIn(key)}
                        size="small"
                        color="primary"
                        variant="outlined"
                        sx={{
                          height: 20,
                          fontSize: "0.75rem",
                          minWidth: 28,
                        }}
                      />
                    </Box>
                  }
                />
              );
            })}
          </Tabs>
        </Container>
      </Paper>

      {/* App Grid */}
      <Box sx={{ flexGrow: 1, bgcolor: "background.default" }}>
        <Container maxWidth="lg" sx={{ py: 3 }}>
          {filteredApps.length === 0 ? (
            <Paper sx={{ p: 4, textAlign: "center" }}>
              <SearchIcon
                sx={{ fontSize: 48, color: "text.secondary", mb: 2 }}
              />
              <Typography variant="h6" color="text.secondary" gutterBottom>
                {t("No apps found")}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                {searchQuery
                  ? t("Try adjusting your search terms")
                  : t("No apps available in this category")}
              </Typography>
            </Paper>
          ) : (
            <Grid container spacing={3}>
              {filteredApps.map((app) => (
                <Grid item xs={12} sm={6} lg={4} key={app.id}>
                  <AppCard
                    app={app}
                    isEnabled={enabledApps.includes(app.id)}
                    onToggle={handleToggleApp}
                    onLaunch={handleLaunchApp}
                  />
                </Grid>
              ))}
            </Grid>
          )}
        </Container>
      </Box>
    </Box>
  );
};

export default AppManager;
