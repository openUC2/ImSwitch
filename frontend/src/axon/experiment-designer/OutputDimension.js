import React, { useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Alert, Box, Button, Chip, MenuItem, Switch, TextField, Typography } from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";

import apiExperimentControllerGetCurrentExperimentParams from "../../backendapi/apiExperimentControllerGetCurrentExperimentParams";
import FreeNumberField from "../../components/FreeNumberField";
import InfoHint from "../../components/InfoHint";
import StrobeSettingsButton from "../../components/StrobeSettingsButton.jsx";
import useReadPosition from "../../hooks/useReadPosition";
import { useT } from "../../i18n";
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import { getFocusMapConfig } from "../../state/slices/FocusMapSlice";
import { DIMENSIONS } from "../../state/slices/ExperimentUISlice";
import { imageFormats, isStepOn, zParameters } from "./experimentSteps";

/** One choice: its switch, what it is in one line, the details behind the "i". */
const Choice = ({ title, text, info, checked, onChange, chip, children }) => {
  const theme = useTheme();
  return (
    <Box
      sx={{
        display: "flex",
        alignItems: "flex-start",
        px: 1.5,
        py: 1,
        border: `1px solid ${checked ? theme.palette.primary.main : theme.palette.divider}`,
        borderRadius: 1,
        backgroundColor: checked ? alpha(theme.palette.primary.main, 0.04) : "transparent",
      }}
    >
      <Switch
        checked={Boolean(checked)}
        onChange={(e) => onChange(e.target.checked)}
        inputProps={{ "aria-label": title }}
        sx={{ mr: 1 }}
      />
      <Box sx={{ flex: 1, minWidth: 0, pt: 0.5 }}>
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, minHeight: 28 }}>
          <Typography variant="body2" sx={{ fontWeight: 600 }}>
            {title}
          </Typography>
          {chip && <Chip label={chip} size="small" color="success" variant="outlined" />}
          <InfoHint>{info}</InfoHint>
        </Box>
        <Typography variant="body2" color="text.secondary">
          {text}
        </Typography>
        {children}
      </Box>
    </Box>
  );
};

const Group = ({ title, children }) => (
  <Box sx={{ mb: 3 }}>
    <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 600 }}>
      {title}
    </Typography>
    <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>{children}</Box>
  </Box>
);

const NumberField = ({ label, unit, info, value, onChange }) => (
  <Box sx={{ flex: "1 1 150px", display: "flex", alignItems: "center" }}>
    <FreeNumberField
      label={label}
      value={value}
      min={0}
      onCommit={onChange}
      InputProps={unit ? { endAdornment: <Typography variant="caption">{unit}</Typography> } : undefined}
    />
    <InfoHint>{info}</InfoHint>
  </Box>
);

/** How the images are saved, corrected and put together, and the settings for speed. */
const OutputDimension = () => {
  const t = useT();
  const dispatch = useDispatch();
  const params = useSelector(experimentSlice.getExperimentState).parameterValue;
  const experimentUI = useSelector(experimentUISlice.getExperimentUIState);
  const focusMapConfig = useSelector(getFocusMapConfig);
  const readPosition = useReadPosition();
  const set = (action) => (value) => dispatch(action(value));

  const formats = imageFormats(params, t);
  // The same image twice: "OME-TIFF" and "Stitched OME-TIFF" were two switches for one file
  const tiff = Boolean(params.ome_write_stitched_tiff || params.ome_write_tiff);
  const setTiff = (on) => {
    dispatch(experimentSlice.setOmeWriteStitchedTiff(on));
    dispatch(experimentSlice.setOmeWriteTiff(false));
  };
  const wholeImage = tiff || params.ome_write_zarr;
  const ashlar = Boolean(params.ome_write_ashlar_stitch && params.ome_write_individual_tiffs);
  const setAshlar = (on) => {
    dispatch(experimentSlice.setOmeWriteAshlarStitch(on));
    if (on) dispatch(experimentSlice.setOmeWriteIndividualTiffs(true)); // it stitches these
  };
  // Ashlar needs the pixel size: the one of the objective, until somebody types another
  useEffect(() => {
    if (!ashlar) return;
    apiExperimentControllerGetCurrentExperimentParams()
      .then((res) => res?.pixel_size_um && dispatch(experimentSlice.setAshlarPixelSizeCalibrated(res.pixel_size_um)))
      .catch(() => {});
  }, [ashlar, dispatch]);
  const overlap = Math.min(params.overlapWidth || 0, params.overlapHeight || 0);
  const glass = params.flatFieldX != null && params.flatFieldY != null;
  const strobed = Boolean(params.performanceStrobe);
  const notInFastScan = [
    zParameters(params, isStepOn(DIMENSIONS.Z_FOCUS, experimentUI)).autoFocus && t("autofocus"),
    !strobed && isStepOn(DIMENSIONS.FOCUS_MAP, experimentUI, focusMapConfig) && t("focus map"),
    !strobed && params.flatField && t("even brightness"),
  ].filter(Boolean);

  return (
    <Box>
      <Group title={t("Save the images as")}>
        <Choice
          title="OME-TIFF"
          chip={t("Recommended")}
          text={t("One image per slide or area, all fields put together. Opens in the viewer here, in Fiji and in QuPath.")}
          info={t("Compressed, with pixel size, channels, Z and time in the file. It is written after the scan, in the background: minutes for a whole slide. The next scan can start meanwhile.")}
          checked={tiff}
          onChange={setTiff}
        />
        <Choice
          title="OME-Zarr"
          text={t("The same image as a folder of many small files, ready when the scan ends. Opens in the viewer here and in napari.")}
          info={t("For very large images and for servers: a program reads only the part it shows. Compressed while the scan runs.")}
          checked={params.ome_write_zarr}
          onChange={set(experimentSlice.setOmeWriteZarr)}
        />
        <Choice
          title={t("Individual TIFFs")}
          text={t("Every field as a file of its own, just as the camera took it.")}
          info={t("For your own analysis, or to put the fields together later. The position is in the file name. Not compressed, so they take the most space.")}
          checked={params.ome_write_individual_tiffs}
          onChange={set(experimentSlice.setOmeWriteIndividualTiffs)}
        />
        {wholeImage && (
          <Choice
            title={t("Smaller copies for smooth zooming")}
            text={t("Adds the image in 1/2, 1/4 and 1/8 of its size, for programs that zoom slowly without them.")}
            info={t("Also called a resolution pyramid. It is made after the scan, for a whole slide this takes minutes. The viewer here works without it.")}
            checked={params.ome_pyramid === true}
            onChange={set(experimentSlice.setOmePyramid)}
          />
        )}
        {formats.length === 0 && (
          <Alert severity="warning">{t("Nothing is chosen: the images would not be saved.")}</Alert>
        )}
        {params.ome_write_individual_tiffs && wholeImage && (
          <Alert severity="info">
            {t("Every field is written twice, as a file and into the whole image. The disk sets the pace of a scan: one of the two is faster.")}
          </Alert>
        )}
      </Group>

      <Group title={t("Improve the whole image")}>
        <Choice
          title={t("Even brightness")}
          text={t("Brightens the darker corners of each field, so that no grid shows in the whole image. The colours stay natural: the middle of each field stays as the camera took it.")}
          info={t("Each field is divided by a picture of clear glass (shading or flat-field correction), each colour for itself, so the seams have no colour cast. For transmitted light. Individual TIFFs stay as they were taken, and the picture of the glass is saved with the run.")}
          checked={params.flatField}
          onChange={set(experimentSlice.setFlatField)}
        >
          {params.flatField && !wholeImage && (
            <Alert severity="warning" sx={{ mt: 1 }}>
              {t("Only for the whole image: choose OME-TIFF or OME-Zarr too.")}
            </Alert>
          )}
          {params.flatField && (
            <>
              <Typography variant="body2" sx={{ mt: 1 }}>
                {glass
                  ? t("The scan first takes a picture of clear glass at X {x}, Y {y} µm.", {
                      x: Math.round(params.flatFieldX),
                      y: Math.round(params.flatFieldY),
                    })
                  : t("Uses the picture of clear glass stored for this objective. Without one, nothing is corrected. “Detect tissue” also finds a clear place.")}
              </Typography>
              <Box sx={{ display: "flex", gap: 1, mt: 1, flexWrap: "wrap" }}>
                <Button
                  size="small"
                  variant="outlined"
                  onClick={() => {
                    const { x, y } = readPosition();
                    dispatch(experimentSlice.setFlatFieldSpot({ x, y }));
                  }}
                >
                  {t("The glass is clear here")}
                </Button>
                {glass && (
                  <Button size="small" onClick={() => dispatch(experimentSlice.setFlatFieldSpot(null))}>
                    {t("Use the stored picture")}
                  </Button>
                )}
              </Box>
            </>
          )}
        </Choice>
        <Choice
          title={t("Fine stitching (Ashlar)")}
          text={t("Fits the fields together by what they show where they overlap, like the pictures of a panorama. For when the edges do not match.")}
          info={t("Otherwise the fields are placed where the stage was. Ashlar is a separate program that moves each field by a few µm until the overlaps match. It needs individual TIFFs and fields that overlap (Tiling step, about 10 %).")}
          checked={ashlar}
          onChange={setAshlar}
        >
          {ashlar && (
            <>
              <Alert severity="info" sx={{ mt: 1 }}>
                {t("It does not start on its own: press “Stitch Now” at the top when the scan is done. It takes minutes.")}
              </Alert>
              {overlap < 0.05 && (
                <Alert severity="warning" sx={{ mt: 1 }}>
                  {t("The fields do not overlap yet: set about 10 % in the Tiling step.")}
                </Alert>
              )}
              <Box sx={{ mt: 1.5, display: "flex", gap: 1, flexWrap: "wrap" }}>
                <NumberField
                  label={t("Pixel Size")}
                  unit="µm/px"
                  info={t("Turns the stage positions into pixels. It is set from the objective.")}
                  value={params.ashlar_pixel_size ?? 1.0}
                  onChange={set(experimentSlice.setAshlarPixelSize)}
                />
                <NumberField
                  label={t("Maximum Shift")}
                  unit="µm"
                  info={t("How far a field may be moved at most.")}
                  value={params.ashlar_maximum_shift ?? 50.0}
                  onChange={set(experimentSlice.setAshlarMaximumShift)}
                />
                <NumberField
                  label={t("Align Channel")}
                  info={t("The channel to compare the fields by, counted from 0. Take one that shows a lot everywhere.")}
                  value={params.ashlar_align_channel ?? 0}
                  onChange={set(experimentSlice.setAshlarAlignChannel)}
                />
              </Box>
            </>
          )}
        </Choice>
      </Group>

      <Group title={t("Speed")}>
        <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", mb: 0.5 }}>
          <NumberField
            label={t("Wait after each move")}
            unit="ms"
            info={t("The stage still shakes a little when it stops. Blurred fields: wait longer. In a hurry: try less.")}
            value={params.performanceTPreMs || 90}
            onChange={set(experimentSlice.setPerformanceTPreMs)}
          />
        </Box>
        <Choice
          title={t("Performance mode")}
          text={t("The stage controller moves, switches the light and triggers the camera on its own, without waiting for the computer. Faster for large areas. Not sure? Leave it off.")}
          info={t("Also called hardware triggering. While such a scan runs, the live image stands still. Each area is scanned as its full rectangle, all of it at one height, unless the scan is strobed. Lights with different exposures, planes at uneven distances and patterns of the LED matrix need the computer: such a scan runs in the normal mode, and a message says so.")}
          checked={params.performanceMode}
          onChange={set(experimentSlice.setPerformanceMode)}
        >
          {params.performanceMode && (
            <>
              {notInFastScan.length > 0 && (
                <Alert severity="warning" sx={{ mt: 1 }}>
                  {t("Not used in performance mode: {what}.", { what: notInFastScan.join(", ") })}
                </Alert>
              )}
              <Box sx={{ display: "flex", alignItems: "center", mt: 1.5 }}>
                <TextField
                  select
                  size="small"
                  fullWidth
                  label={t("At each field")}
                  value={strobed ? "flash" : "stop"}
                  onChange={(e) => dispatch(experimentSlice.setPerformanceStrobe(e.target.value === "flash"))}
                >
                  <MenuItem value="stop">{t("The stage stops")}</MenuItem>
                  <MenuItem value="flash">{t("The stage keeps moving, a flash takes the picture (strobed scan)")}</MenuItem>
                </TextField>
                <InfoHint>
                  {t("Strobed, the stage travels through each line of fields without a stop. The flash is so short that the pictures are sharp. Every line has the height of the focus map there. A long scan is as fast as the drive saves the images.")}
                </InfoHint>
              </Box>
              {strobed && (
                <Box sx={{ display: "flex", alignItems: "center", gap: 0.5, mt: 1 }}>
                  <Typography variant="body2">
                    {t("For one light. The length of its flash sets the brightness, not the exposure time. Calibrate the flash with the objective of the scan:")}
                  </Typography>
                  <StrobeSettingsButton />
                </Box>
              )}
              {!strobed && <Box sx={{ display: "flex", gap: 1, mt: 1.5, flexWrap: "wrap" }}>
                <Box sx={{ flex: "2 1 220px", display: "flex", alignItems: "center" }}>
                  <TextField
                    select
                    size="small"
                    fullWidth
                    label={t("Camera trigger")}
                    value={params.performanceTriggerMode || "hardware"}
                    onChange={(e) => dispatch(experimentSlice.setPerformanceTriggerMode(e.target.value))}
                  >
                    <MenuItem value="hardware">{t("By cable from the controller")}</MenuItem>
                    <MenuItem value="software">{t("By the computer, no cable needed")}</MenuItem>
                  </TextField>
                  <InfoHint>
                    {t("By cable is the most exact. Without a cable the controller tells the computer at each field, and the computer triggers the camera: a little slower.")}
                  </InfoHint>
                </Box>
                <NumberField
                  label={t("Time for each image")}
                  unit="ms"
                  info={t("From the trigger until the stage moves on. It waits longer when the camera needs longer.")}
                  value={params.performanceTPostMs || 50}
                  onChange={set(experimentSlice.setPerformanceTPostMs)}
                />
              </Box>}
            </>
          )}
        </Choice>
      </Group>
    </Box>
  );
};

export default OutputDimension;
