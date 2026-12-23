import React, { useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box,
  Typography,
  Switch,
  FormControlLabel,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Chip,
  Tooltip,
  IconButton,
  TextField,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Divider,
  Button,
} from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import InfoIcon from "@mui/icons-material/Info";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import SpeedIcon from "@mui/icons-material/Speed";
import WarningAmberIcon from "@mui/icons-material/WarningAmber";

import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as positionSlice from "../../state/slices/PositionSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import { DIMENSIONS } from "../../state/slices/ExperimentUISlice";

/**
 * OutputDimension - Output/file format configuration interface
 *
 * Contains:
 * - File format selection (OME-TIFF, OME-Zarr, etc.)
 * - Stitching output options
 * - Compression/chunking (hidden by default)
 * - Metadata preview (optional)
 */
const OutputDimension = () => {
  const theme = useTheme();
  const dispatch = useDispatch();

  // Redux state
  const experimentState = useSelector(experimentSlice.getExperimentState);
  const parameterValue = experimentState.parameterValue;
  const positionState = useSelector(positionSlice.getPositionState);
  const flatFieldSpot =
    parameterValue.flatFieldX != null && parameterValue.flatFieldY != null
      ? { x: parameterValue.flatFieldX, y: parameterValue.flatFieldY }
      : null;

  // Determine active formats
  const activeFormats = [];
  if (parameterValue.ome_write_zarr) activeFormats.push("OME-Zarr");
  if (parameterValue.ome_write_tiff) activeFormats.push("OME-TIFF");
  if (parameterValue.ome_write_stitched_tiff) activeFormats.push("Stitched TIFF");
  if (parameterValue.ome_write_individual_tiffs) activeFormats.push("Individual TIFFs");
  if (parameterValue.ome_write_ashlar_stitch && parameterValue.ome_write_individual_tiffs) activeFormats.push("Ashlar Stitch");

  // Update summary when formats change
  useEffect(() => {
    const summary = activeFormats.length > 0 
      ? `Save as ${activeFormats.join(", ")}`
      : "Default output";
    
    dispatch(experimentUISlice.setDimensionSummary({
      dimension: DIMENSIONS.OUTPUT,
      summary,
    }));
    dispatch(experimentUISlice.setDimensionConfigured({
      dimension: DIMENSIONS.OUTPUT,
      configured: activeFormats.length > 0,
    }));
  }, [parameterValue, dispatch]);

  // Format options with descriptions
  const formatOptions = [
    {
      key: "ome_write_zarr",
      label: "OME-Zarr",
      description: "Cloud-optimized chunked format. Best for large datasets, remote access, and parallel processing. Compressed while the scan runs.",
      recommended: false,
      value: parameterValue.ome_write_zarr,
      onChange: (checked) => dispatch(experimentSlice.setOmeWriteZarr(checked)),
    },
    {
      key: "ome_write_tiff",
      label: "OME-TIFF",
      description: "Single multi-dimensional hyperstack (TCZYX) with full OME metadata. Opens directly in ImageJ/FIJI via Bio-Formats.",
      recommended: false,
      value: parameterValue.ome_write_tiff,
      onChange: (checked) => dispatch(experimentSlice.setOmeWriteTiff(checked)),
    },
    {
      key: "ome_write_stitched_tiff",
      label: "Stitched OME-TIFF",
      description: "Single large stitched image combining all tiles. Warning: Can produce very large files. Speed: tiles go into a compressed canvas during the scan (~0.8 s per 20x frame on the SD card), and the OME-TIFF is written after the scan, in the background (minutes for a slide).",
      recommended: false,
      value: parameterValue.ome_write_stitched_tiff,
      onChange: (checked) => dispatch(experimentSlice.setOmeWriteStitchedTiff(checked)),
    },
    {
      key: "ome_write_individual_tiffs",
      label: "Individual TIFFs",
      description: "Separate TIFF file per tile with position-based naming. Useful for distributed processing. Speed: written as they come, uncompressed (~0.5 s per 20x frame on the SD card), nothing to do after the scan.",
      recommended: true,
      value: parameterValue.ome_write_individual_tiffs,
      onChange: (checked) => dispatch(experimentSlice.setOmeWriteIndividualTiffs(checked)),
    },
    {
      key: "ome_pyramid",
      label: "Resolution pyramid",
      description: "Downscaled copies (2x, 4x, 8x) of the stitched image, built when the scan ends, so viewers open it quickly. On a large slide this is the long last step, so it is off by default.",
      recommended: false,
      value: parameterValue.ome_pyramid === true,
      onChange: (checked) => dispatch(experimentSlice.setOmePyramid(checked)),
    },
  ];

  return (
    <Box sx={{ display: "flex", flexDirection: "column" }}>
      {/* Performance Mode Section */}
      <Box sx={{ mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1.5, fontWeight: 600, display: "flex", alignItems: "center", gap: 1 }}>
          <SpeedIcon fontSize="small" />
          Acquisition Mode
        </Typography>

        {/* Performance Mode Toggle */}
        <Box
          sx={{
            display: "flex",
            alignItems: "flex-start",
            p: 2,
            border: `2px solid ${parameterValue.performanceMode ? theme.palette.warning.main : theme.palette.divider}`,
            borderRadius: 1,
            backgroundColor: parameterValue.performanceMode 
              ? alpha(theme.palette.warning.main, 0.08) 
              : "transparent",
            mb: 2,
          }}
        >
          <Switch
            checked={parameterValue.performanceMode || false}
            onChange={(e) => dispatch(experimentSlice.setPerformanceMode(e.target.checked))}
            color="warning"
            sx={{ mr: 1.5, mt: -0.5 }}
          />
          
          <Box sx={{ flex: 1 }}>
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
              <Typography variant="body2" sx={{ fontWeight: 600 }}>
                Performance Mode (Hardware Triggering)
              </Typography>
              {parameterValue.performanceMode && (
                <Chip
                  label="Active"
                  size="small"
                  color="warning"
                  sx={{ fontSize: "0.65rem", height: "18px" }}
                />
              )}
            </Box>
            <Typography variant="caption" color="textSecondary">
              Offloads timing-critical operations to the microcontroller for maximum speed. 
              Stage movement, illumination switching, and camera triggering are handled by hardware.
            </Typography>
          </Box>
        </Box>

        {/* Performance Mode Settings (shown when enabled) */}
        {parameterValue.performanceMode && (
          <Box
            sx={{
              p: 2,
              border: `1px solid ${theme.palette.divider}`,
              borderRadius: 1,
              backgroundColor: alpha(theme.palette.background.paper, 0.5),
            }}
          >
            {/* Trigger Mode Selection */}
            <Box sx={{ mb: 2 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 1 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Trigger Mode
                </Typography>
                <Tooltip title="Hardware trigger uses TTL signals for precise timing. Software trigger uses callbacks, offering more flexibility but slightly higher latency." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <FormControl size="small" fullWidth>
                <Select
                  value={parameterValue.performanceTriggerMode || "hardware"}
                  onChange={(e) => dispatch(experimentSlice.setPerformanceTriggerMode(e.target.value))}
                >
                  <MenuItem value="hardware">
                    <Box>
                      <Typography variant="body2">Hardware Trigger (External)</Typography>
                      <Typography variant="caption" color="textSecondary">
                        Camera triggered via TTL signal from microcontroller
                      </Typography>
                    </Box>
                  </MenuItem>
                  <MenuItem value="software">
                    <Box>
                      <Typography variant="body2">Software Trigger (Callback)</Typography>
                      <Typography variant="caption" color="textSecondary">
                        Camera triggered via software when receiving {"{"}"cam":1{"}"} signal
                      </Typography>
                    </Box>
                  </MenuItem>
                </Select>
              </FormControl>
            </Box>

            {/* Warning for software trigger mode */}
            {parameterValue.performanceTriggerMode === "software" && (
              <Box
                sx={{
                  mt: 2,
                  p: 1.5,
                  borderRadius: 1,
                  backgroundColor: alpha(theme.palette.info.main, 0.08),
                  display: "flex",
                  alignItems: "flex-start",
                  gap: 1,
                }}
              >
                <InfoIcon sx={{ fontSize: 16, color: theme.palette.info.main, mt: 0.25 }} />
                <Typography variant="caption" color="textSecondary">
                  Software trigger mode uses callbacks from the microcontroller to trigger the camera. 
                  This allows for more flexibility but may have slightly higher latency than hardware triggering.
                </Typography>
              </Box>
            )}
          </Box>
        )}

        {/* Timing Parameters - always visible for both normal and performance mode */}
        <Box
          sx={{
            mt: 2,
            p: 2,
            border: `1px solid ${theme.palette.divider}`,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.background.paper, 0.5),
          }}
        >
          <Typography variant="subtitle2" sx={{ mb: 1.5, fontWeight: 600 }}>
            Acquisition Timing
          </Typography>
          <Typography variant="caption" color="textSecondary" sx={{ mb: 2, display: "block" }}>
            Controls settle and exposure durations for both normal and performance mode.
          </Typography>

          <Box sx={{ display: "flex", gap: 2 }}>
            <Box sx={{ flex: 1 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  tPre (Settle After Move)
                </Typography>
                <Tooltip title="Settle time applied AFTER the final stage move (and after illumination switching), before the exposure starts. In normal mode this now runs after the stage stops in every illumination mode — including 'keep illumination on' — to damp vibration before capture." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <TextField
                type="number"
                size="small"
                fullWidth
                value={parameterValue.performanceTPreMs || 90}
                onChange={(e) => dispatch(experimentSlice.setPerformanceTPreMs(Number(e.target.value)))}
                InputProps={{
                  endAdornment: <Typography variant="caption" sx={{ ml: 1 }}>ms</Typography>,
                }}
                inputProps={{ min: 0, step: 10 }}
              />
              <Typography variant="caption" color="textSecondary" sx={{ mt: 0.5, display: "block" }}>
                Settle after the final move (damps vibration before exposure)
              </Typography>
            </Box>

            <Box sx={{ flex: 1 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  tPost (Exposure / Acquisition)
                </Typography>
                <Tooltip title="Duration of the exposure/acquisition phase. The camera captures for this duration before moving to the next action." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <TextField
                type="number"
                size="small"
                fullWidth
                value={parameterValue.performanceTPostMs || 50}
                onChange={(e) => dispatch(experimentSlice.setPerformanceTPostMs(Number(e.target.value)))}
                InputProps={{
                  endAdornment: <Typography variant="caption" sx={{ ml: 1 }}>ms</Typography>,
                }}
                inputProps={{ min: 0, step: 10 }}
              />
              <Typography variant="caption" color="textSecondary" sx={{ mt: 0.5, display: "block" }}>
                Exposure/acquisition time before next action
              </Typography>
            </Box>
          </Box>
        </Box>
      </Box>

      <Divider sx={{ mb: 3 }} />

      {/* Format Selection */}
      <Typography variant="subtitle2" sx={{ mb: 2, fontWeight: 600 }}>
        Output Formats
      </Typography>

      <Typography variant="body2" color="textSecondary" sx={{ mb: 2 }}>
        Select one or more output formats. Each one is written separately, and the disk, not the
        camera, sets the pace of a scan: one format is the fastest.
      </Typography>

      {/* Format Cards */}
      <Box sx={{ display: "flex", flexDirection: "column", gap: 1.5 }}>
        {formatOptions.map((format) => (
          <Box
            key={format.key}
            sx={{
              display: "flex",
              alignItems: "flex-start",
              p: 2,
              border: `1px solid ${format.value ? theme.palette.primary.main : theme.palette.divider}`,
              borderRadius: 1,
              backgroundColor: format.value 
                ? alpha(theme.palette.primary.main, 0.04) 
                : "transparent",
              transition: "all 0.2s ease-in-out",
            }}
          >
            <Switch
              checked={format.value || false}
              onChange={(e) => format.onChange(e.target.checked)}
              sx={{ mr: 1.5, mt: -0.5 }}
            />
            
            <Box sx={{ flex: 1 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
                <Typography variant="body2" sx={{ fontWeight: 600 }}>
                  {format.label}
                </Typography>
                {format.recommended && (
                  <Chip
                    label="Recommended"
                    size="small"
                    color="success"
                    variant="outlined"
                    sx={{ fontSize: "0.65rem", height: "18px" }}
                  />
                )}
                {format.value && (
                  <CheckCircleIcon 
                    sx={{ fontSize: 16, color: theme.palette.success.main, ml: "auto" }} 
                  />
                )}
              </Box>
              <Typography variant="caption" color="textSecondary">
                {format.description}
              </Typography>
            </Box>
          </Box>
        ))}
      </Box>

      {/* More than one format: every frame is written more than once */}
      {activeFormats.length > 1 && (
        <Box
          sx={{
            mt: 2,
            p: 1.5,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.warning.main, 0.08),
          }}
        >
          <Typography variant="caption" color="textSecondary">
            {activeFormats.length} formats: every frame is written {activeFormats.length} times. On the
            SD card the stage then waits for the disk; for speed keep one, or put the data folder on a
            USB SSD.
          </Typography>
        </Box>
      )}

      {/* Quick info about selected formats */}
      {activeFormats.length > 0 && (
        <Box
          sx={{
            mt: 2,
            p: 1.5,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.info.main, 0.08),
          }}
        >
          <Typography variant="caption" color="textSecondary">
            <strong>Selected:</strong> {activeFormats.join(" + ")}
          </Typography>
        </Box>
      )}

      {/* Warning if no format selected */}
      {activeFormats.length === 0 && (
        <Box
          sx={{
            mt: 2,
            p: 1.5,
            borderRadius: 1,
            backgroundColor: alpha(theme.palette.warning.main, 0.08),
          }}
        >
          <Typography variant="caption" color="warning.main">
            ⚠️ No output format selected. Images will only be displayed but not saved.
          </Typography>
        </Box>
      )}

      <Divider sx={{ my: 3 }} />

      {/* Shading (flat-field) correction of the stitched image: a reference of
          clear glass, taken at the start of the run where "Detect tissue"
          found glass (or here), else the stored one of the objective. */}
      <Typography variant="subtitle2" sx={{ mb: 1.5, fontWeight: 600 }}>
        Shading Correction (flat-field)
      </Typography>
      <Box
        sx={{
          display: "flex",
          alignItems: "flex-start",
          p: 2,
          mb: 3,
          border: `1px solid ${
            parameterValue.flatField ? theme.palette.primary.main : theme.palette.divider
          }`,
          borderRadius: 1,
          backgroundColor: parameterValue.flatField
            ? alpha(theme.palette.primary.main, 0.04)
            : "transparent",
        }}
      >
        <Switch
          checked={Boolean(parameterValue.flatField)}
          onChange={(e) => dispatch(experimentSlice.setFlatField(e.target.checked))}
          sx={{ mr: 1.5, mt: -0.5 }}
        />
        <Box sx={{ flex: 1 }}>
          <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.5 }}>
            Even brightness and colour across the tiles
          </Typography>
          <Typography variant="caption" color="textSecondary" sx={{ display: "block" }}>
            Divides the stitched image by a reference of clear glass, so tile corners are not
            darker and the seams carry no colour cast. For transmitted light. Individual tiles
            stay raw; the reference is saved with the run.
          </Typography>
          {parameterValue.flatField && (
            <Typography variant="caption" sx={{ display: "block", mt: 1 }}>
              {flatFieldSpot
                ? `Reference taken at the start of the run on clear glass at X ${Math.round(
                    flatFieldSpot.x,
                  )}, Y ${Math.round(flatFieldSpot.y)} µm.`
                : "Uses the stored reference of the current objective; without one the scan is not corrected. Detect tissue sets a clear-glass spot."}
            </Typography>
          )}
          {parameterValue.flatField && (
            <Box sx={{ display: "flex", gap: 1, mt: 1, flexWrap: "wrap" }}>
              <Button
                size="small"
                variant="outlined"
                onClick={() =>
                  dispatch(
                    experimentSlice.setFlatFieldSpot({ x: positionState.x, y: positionState.y }),
                  )
                }
              >
                Clear glass is here
              </Button>
              {flatFieldSpot && (
                <Button size="small" onClick={() => dispatch(experimentSlice.setFlatFieldSpot(null))}>
                  Use the stored reference
                </Button>
              )}
            </Box>
          )}
        </Box>
      </Box>

      {/* Post-processing: stitching. The plain "Stitched OME-TIFF" toggle above
          composites tiles by stage coordinates on the fly; Ashlar instead runs
          a feature-based registration after acquisition for seam-free mosaics. */}
      <Typography variant="subtitle2" sx={{ mb: 1.5, fontWeight: 600 }}>
        Post-Processing: Stitching
      </Typography>

      <Box
        sx={{
          display: "flex",
          alignItems: "flex-start",
          p: 2,
          border: `1px solid ${
            parameterValue.ome_write_ashlar_stitch
              ? theme.palette.primary.main
              : theme.palette.divider
          }`,
          borderRadius: 1,
          backgroundColor: parameterValue.ome_write_ashlar_stitch
            ? alpha(theme.palette.primary.main, 0.04)
            : "transparent",
        }}
      >
        <Switch
          checked={parameterValue.ome_write_ashlar_stitch && parameterValue.ome_write_individual_tiffs || false}
          onChange={(e) =>
            dispatch(experimentSlice.setOmeWriteAshlarStitch(e.target.checked))
          }
          sx={{ mr: 1.5, mt: -0.5 }}
        />
        <Box sx={{ flex: 1 }}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 0.5 }}>
            <Typography variant="body2" sx={{ fontWeight: 600 }}>
              Ashlar Stitching (feature-based)
            </Typography>
            {parameterValue.ome_write_ashlar_stitch  && parameterValue.ome_write_individual_tiffs &&  (
              <CheckCircleIcon
                sx={{ fontSize: 16, color: theme.palette.success.main, ml: "auto" }}
              />
            )}
          </Box>
          <Typography variant="caption" color="textSecondary">
            Runs Ashlar after acquisition to register overlapping tiles by image
            features, producing a high-quality seam-free mosaic. Complements the
            stage-coordinate "Stitched OME-TIFF" option above. Only available when 
          "Individual TIFFs" are enabled.
          </Typography>
        </Box>
      </Box>

      {parameterValue.ome_write_ashlar_stitch && parameterValue.ome_write_individual_tiffs && (
        <>
          {/* Timing expectation — stitching runs in the background and can be
              slow for large mosaics; make that explicit so users don't think
              the acquisition has hung. */}
          <Box
            sx={{
              mt: 1.5,
              p: 1.5,
              borderRadius: 1,
              backgroundColor: alpha(theme.palette.warning.main, 0.08),
              display: "flex",
              alignItems: "flex-start",
              gap: 1,
            }}
          >
            <WarningAmberIcon
              sx={{ fontSize: 16, color: theme.palette.warning.main, mt: 0.25 }}
            />
            <Typography variant="caption" color="textSecondary">
              Ashlar does not run on its own. Once the tiles are written, press
              "Stitch Now" in the experiment toolbar. Depending on the number of
              tiles and channels it may take several minutes.
            </Typography>
          </Box>

          {/* Ashlar parameters */}
          <Box sx={{ mt: 2, display: "flex", gap: 2, flexWrap: "wrap" }}>
            <Box sx={{ flex: "1 1 140px" }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Pixel Size
                </Typography>
                <Tooltip title="Physical pixel size (µm/px) used by Ashlar to convert stage coordinates into pixel offsets." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <TextField
                type="number"
                size="small"
                fullWidth
                value={parameterValue.ashlar_pixel_size ?? 1.0}
                onChange={(e) =>
                  dispatch(experimentSlice.setAshlarPixelSize(Number(e.target.value)))
                }
                InputProps={{
                  endAdornment: <Typography variant="caption" sx={{ ml: 1 }}>µm/px</Typography>,
                }}
                inputProps={{ min: 0, step: 0.01 }}
              />
            </Box>

            <Box sx={{ flex: "1 1 140px" }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Maximum Shift
                </Typography>
                <Tooltip title="Maximum per-tile corrective shift Ashlar is allowed to apply during alignment (ashlar -m)." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <TextField
                type="number"
                size="small"
                fullWidth
                value={parameterValue.ashlar_maximum_shift ?? 50.0}
                onChange={(e) =>
                  dispatch(experimentSlice.setAshlarMaximumShift(Number(e.target.value)))
                }
                InputProps={{
                  endAdornment: <Typography variant="caption" sx={{ ml: 1 }}>µm</Typography>,
                }}
                inputProps={{ min: 0, step: 1 }}
              />
            </Box>

            <Box sx={{ flex: "1 1 140px" }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 0.5 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Align Channel
                </Typography>
                <Tooltip title="Zero-based channel index Ashlar uses to align tiles (ashlar -c). Pick a channel with strong, stable features." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <TextField
                type="number"
                size="small"
                fullWidth
                value={parameterValue.ashlar_align_channel ?? 0}
                onChange={(e) =>
                  dispatch(experimentSlice.setAshlarAlignChannel(Number(e.target.value)))
                }
                inputProps={{ min: 0, step: 1 }}
              />
            </Box>
          </Box>
        </>
      )}

      {/* Advanced Settings */}
      <Accordion
        disableGutters
        sx={{
          mt: 2,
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
            {/* Compression options */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 1 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Compression (Zarr)
                </Typography>
                <Tooltip title="Blosc compression is used by default for OME-Zarr, providing fast read/write with ~2-4x size reduction." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <Typography variant="caption" color="textSecondary">
                OME-Zarr files use blosc compression by default for optimal balance of speed and size.
              </Typography>
            </Box>

            {/* Chunking options */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 1 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Chunking Strategy
                </Typography>
                <Tooltip title="Chunking splits data into tiles for efficient random access and parallel I/O. Default: 256×256 pixels per chunk." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <Typography variant="caption" color="textSecondary">
                Data is automatically chunked for efficient access patterns. Default chunk size: 256x256 pixels.
              </Typography>
            </Box>

            {/* Metadata */}
            <Box>
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mb: 1 }}>
                <Typography variant="caption" sx={{ fontWeight: 500 }}>
                  Metadata
                </Typography>
                <Tooltip title="OME-XML metadata includes channel names, pixel sizes, timestamps, objective info, and full acquisition parameters for reproducibility." arrow>
                  <InfoIcon sx={{ fontSize: 14, color: "text.disabled", cursor: "help" }} />
                </Tooltip>
              </Box>
              <Typography variant="caption" color="textSecondary">
                Full OME metadata is included automatically, containing acquisition parameters, 
                channel information, physical pixel sizes, and timestamps.
              </Typography>
            </Box>
          </Box>
        </AccordionDetails>
      </Accordion>

      {/* Metadata Preview (future feature placeholder) */}
      <Accordion
        disableGutters
        disabled
        sx={{
          mt: 1,
          boxShadow: "none",
          border: `1px solid ${theme.palette.divider}`,
          "&:before": { display: "none" },
          opacity: 0.5,
        }}
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="body2">Metadata Preview (Coming Soon)</Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Typography variant="caption" color="textSecondary">
            Preview the metadata that will be saved with your experiment.
          </Typography>
        </AccordionDetails>
      </Accordion>
    </Box>
  );
};

export default OutputDimension;
