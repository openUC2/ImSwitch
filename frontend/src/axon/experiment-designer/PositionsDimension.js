import React, { useRef, useCallback, useMemo, useState } from "react";
import { useDispatch, useSelector } from "react-redux";
import {
  Box,
  Typography,
  Button,
  TextField,
  IconButton,
  Tooltip,
  Checkbox,
  FormControlLabel,
} from "@mui/material";
import { useTheme, alpha } from "@mui/material/styles";
import AddLocationIcon from "@mui/icons-material/AddLocation";
import MyLocationIcon from "@mui/icons-material/MyLocation";
import HeightIcon from "@mui/icons-material/Height";
import DeleteIcon from "@mui/icons-material/Delete";
import SaveAltIcon from "@mui/icons-material/SaveAlt";
import FileUploadIcon from "@mui/icons-material/FileUpload";

import InfoPopup from "../InfoPopup";
import ConfirmDialog from "../../mobile/components/ConfirmDialog.jsx";
import apiPositionerControllerMovePositionerXYZ from "../../backendapi/apiPositionerControllerMovePositionerXYZ.js";

import { isScanned } from "../CoordinateCalculator";
import * as experimentSlice from "../../state/slices/ExperimentSlice";
import * as positionSlice from "../../state/slices/PositionSlice";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import { DIMENSIONS } from "../../state/slices/ExperimentUISlice";

/**
 * One line of the position list: scan checkbox, #, name, X, Y, Z, then the
 * row's buttons. The header uses it too (without buttons), so the columns line
 * up. The fields never shrink below what X/Y/Z need; when the buttons do not
 * fit beside them they wrap onto a second line, right-aligned.
 */
const FIELD_COLUMNS =
  "20px 24px minmax(64px, 1.4fr) minmax(64px, 1fr) minmax(64px, 1fr) minmax(56px, 1fr)";
const FIELDS_MIN_WIDTH = 332; // the minimum widths above plus the column gaps
const ACTIONS_WIDTH = 100; // three small icon buttons and the gap before Remove

const PositionRow = ({ fields, actions = null, sx }) => (
  <Box sx={{ display: "flex", flexWrap: "wrap", alignItems: "center", columnGap: 1, px: 1, ...sx }}>
    <Box
      sx={{
        display: "grid",
        gridTemplateColumns: FIELD_COLUMNS,
        columnGap: 1,
        alignItems: "center",
        flex: `1 0 ${FIELDS_MIN_WIDTH}px`,
      }}
    >
      {fields}
    </Box>
    <Box sx={{ display: "flex", justifyContent: "flex-end", width: ACTIONS_WIDTH, ml: "auto" }}>
      {actions}
    </Box>
  </Box>
);

/**
 * PositionsDimension - Position list for the experiment.
 *
 * Positions are picked on the Plate Map viewport (always visible to the left in
 * the WellPlate workspace) and edited here: name + X/Y/Z are editable inline,
 * the stage can be driven to a row, and the list saves/loads as CSV. This is the
 * single position editor — the old standalone "Points" tab was merged into it.
 */
const PositionsDimension = () => {
  const theme = useTheme();
  const dispatch = useDispatch();

  const infoPopupRef = useRef();
  const fileInputRef = useRef();

  const experimentState = useSelector(experimentSlice.getExperimentState);
  const flatPv = experimentState.parameterValue || {};
  const glassSpot =
    flatPv.flatFieldX != null && flatPv.flatFieldY != null
      ? { x: flatPv.flatFieldX, y: flatPv.flatFieldY }
      : null;
  const positionState = useSelector(positionSlice.getPositionState);
  // Goto drives at the plate map's XY speed (the XY speed selector), like a click in Move mode
  const moveSpeedXY = useSelector(
    (s) => Number(wellSelectorSlice.getWellSelectorState(s)?.moveCameraSpeedXY) || 20000,
  );
  const skipClearConfirm = useSelector(experimentUISlice.getSkipClearPositionsConfirm);
  const [clearDialogOpen, setClearDialogOpen] = useState(false);
  const [dontAskAgain, setDontAskAgain] = useState(false);

  const pointList = useMemo(() => experimentState.pointList || [], [experimentState.pointList]);
  // Rows checked for the scan; unchecked ones stay listed and on the plate map.
  const checkedCount = pointList.filter(isScanned).length;

  // Keep the dimension summary / configured flag in sync with the point count.
  React.useEffect(() => {
    const pointCount = pointList.length;
    const summary =
      pointCount === 0
        ? "No positions defined"
        : checkedCount < pointCount
          ? `${checkedCount} of ${pointCount} positions`
          : pointCount === 1
            ? "1 position"
            : `${pointCount} positions`;

    dispatch(experimentUISlice.setDimensionSummary({ dimension: DIMENSIONS.POSITIONS, summary }));
    dispatch(
      experimentUISlice.setDimensionConfigured({
        dimension: DIMENSIONS.POSITIONS,
        configured: checkedCount > 0,
      }),
    );
  }, [pointList, checkedCount, dispatch]);

  // One row, or every row when index is null, in or out of the scan.
  const handleScanChecked = useCallback(
    (index, checked) =>
      dispatch(
        experimentSlice.setPointsExcluded({
          indices: index == null ? undefined : [index],
          excluded: !checked,
        }),
      ),
    [dispatch],
  );

  // Add the current stage XY as a new point.
  const handleAddCurrentPosition = useCallback(() => {
    dispatch(
      experimentSlice.createPoint({
        x: positionState.x,
        y: positionState.y,
        z: positionState.z,
        name: `Position ${pointList.length + 1}`,
        shape: "",
      }),
    );
    infoPopupRef.current?.showMessage(`Added position: X=${positionState.x}, Y=${positionState.y}`);
  }, [dispatch, positionState.x, positionState.y, positionState.z, pointList.length]);

  // Inline-edit a single field of a point (name / x / y / z).
  const handlePointChanged = useCallback(
    (index, field, value) => {
      const updated = pointList.map((p, idx) => (idx === index ? { ...p, [field]: value } : p));
      dispatch(experimentSlice.setPointList(updated));
    },
    [pointList, dispatch],
  );

  // Number-field edit: ignore intermediate empty/NaN so pointList stays numeric.
  const handleNumberChanged = useCallback(
    (index, field, raw) => {
      if (raw === "") return;
      const num = parseFloat(raw);
      if (Number.isNaN(num)) return;
      handlePointChanged(index, field, num);
    },
    [handlePointChanged],
  );

  // Drive the stage to a stored position (absolute move). `includeZ` controls
  // whether Z is moved too: the plain move stays in-plane (XY only) so focus
  // isn't disturbed, while "incl. Z" also drives Z to the stored value.
  const handleGoto = useCallback((point, includeZ = false) => {
    // One request for the whole move so the axes cannot race each other.
    apiPositionerControllerMovePositionerXYZ({
      x: point.x,
      y: point.y,
      ...(includeZ && point.z != null && point.z !== "" ? { z: point.z } : {}),
      isAbsolute: true,
      speed: moveSpeedXY,
    }).catch((e) => console.error("Goto failed", e));
    infoPopupRef.current?.showMessage(
      `Moving stage to ${point.name || "position"}${includeZ ? " (incl. Z)" : " (XY only)"}`,
    );
  }, [moveSpeedXY]);

  const handleRemovePosition = useCallback(
    (index) => dispatch(experimentSlice.removePoint(index)),
    [dispatch],
  );

  const handleClearAll = useCallback(() => {
    dispatch(experimentSlice.setPointList([]));
    infoPopupRef.current?.showMessage("All positions cleared");
  }, [dispatch]);

  const handleClearAllClick = useCallback(() => {
    if (skipClearConfirm) {
      handleClearAll();
      return;
    }
    setDontAskAgain(false);
    setClearDialogOpen(true);
  }, [skipClearConfirm, handleClearAll]);

  const handleClearConfirm = useCallback(() => {
    if (dontAskAgain) {
      dispatch(experimentUISlice.setSkipClearPositionsConfirm(true));
    }
    setClearDialogOpen(false);
    handleClearAll();
  }, [dontAskAgain, dispatch, handleClearAll]);

  // Save positions to CSV (name + xyz + well/area so they round-trip).
  const handleSavePositions = useCallback(() => {
    if (pointList.length === 0) {
      infoPopupRef.current?.showMessage("No positions to save");
      return;
    }
    const header = "name,x,y,z,wellId,areaType";
    const rows = pointList.map(
      (p) => `${p.name || ""},${p.x},${p.y},${p.z ?? ""},${p.wellId || ""},${p.areaType || ""}`,
    );
    const csv = [header, ...rows].join("\n");

    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "positions.csv";
    link.click();
    URL.revokeObjectURL(url);
    infoPopupRef.current?.showMessage(`Saved ${pointList.length} positions to CSV`);
  }, [pointList]);

  const handleLoadPositions = useCallback(() => fileInputRef.current?.click(), []);

  const handleFileSelected = useCallback(
    (event) => {
      const file = event.target.files?.[0];
      if (!file) return;

      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const lines = e.target.result.split("\n").filter((l) => l.trim().length > 0);
          if (lines.length < 2) {
            infoPopupRef.current?.showMessage("CSV file is empty or has no data rows");
            return;
          }
          const header = lines[0].split(",").map((h) => h.trim().toLowerCase());
          const nameIdx = header.indexOf("name");
          const xIdx = header.indexOf("x");
          const yIdx = header.indexOf("y");
          const zIdx = header.indexOf("z");
          const wellIdx = header.indexOf("wellid");
          const areaIdx = header.indexOf("areatype");

          if (xIdx === -1 || yIdx === -1) {
            infoPopupRef.current?.showMessage("CSV must have 'x' and 'y' columns");
            return;
          }

          const newPoints = [];
          for (let i = 1; i < lines.length; i++) {
            const cols = lines[i].split(",").map((c) => c.trim());
            const x = parseFloat(cols[xIdx]);
            const y = parseFloat(cols[yIdx]);
            if (Number.isNaN(x) || Number.isNaN(y)) continue;
            const z = zIdx >= 0 ? parseFloat(cols[zIdx]) : NaN;
            newPoints.push({
              name: nameIdx >= 0 ? cols[nameIdx] || `Position ${i}` : `Position ${i}`,
              x,
              y,
              ...(Number.isNaN(z) ? {} : { z }),
              shape: "",
              wellId: wellIdx >= 0 ? cols[wellIdx] || "" : "",
              areaType: areaIdx >= 0 ? cols[areaIdx] || "" : "",
            });
          }
          // Append imported positions to the existing list (don't replace).
          dispatch(experimentSlice.setPointList([...pointList, ...newPoints]));
          infoPopupRef.current?.showMessage(
            `Imported ${newPoints.length} position(s) — appended to ${pointList.length} existing.`,
          );
        } catch (err) {
          console.error("Failed to parse CSV:", err);
          infoPopupRef.current?.showMessage("Failed to parse CSV file");
        }
      };
      reader.readAsText(file);
      event.target.value = "";
    },
    [dispatch, pointList],
  );

  return (
    <Box sx={{ display: "flex", flexDirection: "column", height: "100%" }}>
      {/* Hint: positions are selected on the always-visible Plate Map viewport */}
      <Box
        sx={{
          p: 1.5,
          mb: 2,
          border: `1px solid ${theme.palette.info.main}`,
          borderRadius: 1,
          backgroundColor: alpha(theme.palette.info.main, 0.08),
        }}
      >
        <Typography variant="body2" color="textSecondary">
          📍 Select positions on the <strong>Plate Map</strong> viewport. They appear here
          instantly — edit the name and X/Y/Z below, or drive the stage to a row. Only
          checked rows are scanned.
        </Typography>
      </Box>

      {/* Add current stage position */}
      <Button
        size="small"
        variant="outlined"
        startIcon={<AddLocationIcon />}
        onClick={handleAddCurrentPosition}
        fullWidth
        sx={{ mb: 2 }}
      >
        Add Current Stage Position
      </Button>

      {/* Save / Load CSV */}
      <Box sx={{ display: "flex", gap: 1, mb: 2 }}>
        <Tooltip title="Export all positions to a CSV file on disc">
          <span style={{ flex: 1, display: "flex" }}>
            <Button
              size="small"
              variant="outlined"
              fullWidth
              startIcon={<SaveAltIcon />}
              onClick={handleSavePositions}
              disabled={pointList.length === 0}
            >
              Export (CSV)
            </Button>
          </span>
        </Tooltip>
        <Tooltip title="Import positions from a CSV file and append them to the current list">
          <Button
            size="small"
            variant="outlined"
            fullWidth
            startIcon={<FileUploadIcon />}
            onClick={handleLoadPositions}
            sx={{ flex: 1 }}
          >
            Import (append)
          </Button>
        </Tooltip>
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.txt"
          style={{ display: "none" }}
          onChange={handleFileSelected}
        />
      </Box>

      {/* Editable position list. Each row's buttons follow its fields and
          wrap onto a second line when the inspector is too narrow for both,
          instead of sliding out of view behind a horizontal scroll bar. */}
      {pointList.length > 0 && (
        <Box sx={{ mb: 2 }}>
          <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center", mb: 1 }}>
            <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
              Positions (
              {checkedCount < pointList.length
                ? `${checkedCount} of ${pointList.length} to scan`
                : pointList.length}
              )
            </Typography>
            <Button size="small" color="error" variant="text" onClick={handleClearAllClick}>
              Clear All
            </Button>
          </Box>
          {glassSpot && (
            // "Detect tissue" remembers a clear-glass spot for a shading
            // (flat-field) reference. With the switch on, the run first takes
            // 9 fields there; shown here since it moves the stage like a
            // position would. Off by default.
            <Box
              sx={{
                display: "flex",
                alignItems: "center",
                gap: 1,
                mb: 1,
                px: 1,
                py: 0.5,
                border: `1px dashed ${theme.palette.info.main}`,
                borderRadius: 1,
              }}
            >
              <FormControlLabel
                sx={{ flex: 1, mr: 0 }}
                control={
                  <Checkbox size="small" checked={!!flatPv.flatField}
                    onChange={(e) => dispatch(experimentSlice.setFlatField(e.target.checked))} />
                }
                label={
                  <Typography variant="body2">
                    Shading reference on clear glass before the scan, at X {Math.round(glassSpot.x)},
                    Y {Math.round(glassSpot.y)} µm (9 fields)
                  </Typography>
                }
              />
              <Tooltip title="Move the stage to the glass spot (XY)">
                <IconButton size="small" onClick={() => handleGoto({ ...glassSpot, name: "the glass spot" })}>
                  <MyLocationIcon fontSize="small" />
                </IconButton>
              </Tooltip>
              <Tooltip title="Take the glass spot here, where the stage is">
                <IconButton size="small"
                  onClick={() => dispatch(experimentSlice.setFlatFieldSpot({ x: positionState.x, y: positionState.y }))}>
                  <AddLocationIcon fontSize="small" />
                </IconButton>
              </Tooltip>
              <Tooltip title="Forget the glass spot">
                <IconButton size="small" onClick={() => dispatch(experimentSlice.setFlatFieldSpot(null))}>
                  <DeleteIcon fontSize="small" />
                </IconButton>
              </Tooltip>
            </Box>
          )}
          <Box
            sx={{
              maxHeight: 320,
              overflowY: "auto",
              overflowX: "hidden",
              border: `1px solid ${theme.palette.divider}`,
              borderRadius: 1,
            }}
          >
            <PositionRow
              sx={{
                position: "sticky",
                top: 0,
                zIndex: 1,
                py: 0.5,
                bgcolor: "background.paper",
                borderBottom: `1px solid ${theme.palette.divider}`,
                "& > div > span": { typography: "caption", fontWeight: 600 },
              }}
              fields={[
                <Tooltip key="scan" title="Scan all / none">
                  <Checkbox
                    size="small"
                    sx={{ p: 0 }}
                    checked={checkedCount === pointList.length}
                    indeterminate={checkedCount > 0 && checkedCount < pointList.length}
                    onChange={() => handleScanChecked(null, checkedCount < pointList.length)}
                    inputProps={{ "aria-label": "Scan all or none" }}
                  />
                </Tooltip>,
                <span key="n">#</span>,
                <span key="name">Name</span>,
                ...["X", "Y", "Z"].map((axis) => (
                  <span key={axis} style={{ textAlign: "right", paddingRight: 16 }}>
                    {axis} (µm)
                  </span>
                )),
              ]}
            />
            {pointList.map((point, idx) => (
              <PositionRow
                key={point.id || idx}
                sx={{
                  borderBottom: `1px solid ${theme.palette.divider}`,
                  "&:last-of-type": { borderBottom: 0 },
                  "&:hover": { bgcolor: "action.hover" },
                  // left out of the scan: greyed, like its outline on the plate map
                  ...(isScanned(point)
                    ? {}
                    : { "& .MuiTypography-root, & .MuiInputBase-input": { color: "text.disabled" } }),
                }}
                fields={[
                  <Checkbox
                    key="scan"
                    size="small"
                    sx={{ p: 0 }}
                    checked={isScanned(point)}
                    onChange={(e) => handleScanChecked(idx, e.target.checked)}
                    inputProps={{ "aria-label": `Scan ${point.name || `row ${idx + 1}`}` }}
                  />,
                  <Typography key="n" variant="body2">
                    {idx + 1}
                  </Typography>,
                  <TextField
                    key="name"
                    value={point.name || ""}
                    onChange={(e) => handlePointChanged(idx, "name", e.target.value)}
                    variant="standard"
                    size="small"
                    fullWidth
                    InputProps={{ disableUnderline: true, sx: { fontSize: "0.8rem" } }}
                  />,
                  ...["x", "y", "z"].map((axis) => (
                    <TextField
                      key={axis}
                      value={point[axis] ?? ""}
                      onChange={(e) => handleNumberChanged(idx, axis, e.target.value)}
                      type="number"
                      variant="standard"
                      size="small"
                      fullWidth
                      placeholder={axis === "z" ? "—" : undefined}
                      InputProps={{ disableUnderline: true, sx: { fontSize: "0.8rem" } }}
                      inputProps={{ style: { textAlign: "right" }, "aria-label": `${axis.toUpperCase()} (µm)` }}
                    />
                  )),
                ]}
                actions={
                  <>
                    <Tooltip title="Move stage here — XY only (keeps current focus)">
                      <IconButton size="small" onClick={() => handleGoto(point, false)}>
                        <MyLocationIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                    <Tooltip title="Move stage here — including Z">
                      <IconButton size="small" onClick={() => handleGoto(point, true)}>
                        <HeightIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                    <Tooltip title="Remove position">
                      <IconButton size="small" onClick={() => handleRemovePosition(idx)} sx={{ ml: 1 }}>
                        <DeleteIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                  </>
                }
              />
            ))}
          </Box>
        </Box>
      )}

      <ConfirmDialog
        open={clearDialogOpen}
        danger
        title="Clear all positions?"
        text={`This removes all ${pointList.length} positions and areas from the experiment. This cannot be undone.`}
        confirmLabel="Clear All"
        onCancel={() => setClearDialogOpen(false)}
        onConfirm={handleClearConfirm}
      >
        <FormControlLabel
          sx={{ mt: 1 }}
          control={
            <Checkbox
              checked={dontAskAgain}
              onChange={(e) => setDontAskAgain(e.target.checked)}
            />
          }
          label="Don't ask me again"
        />
      </ConfirmDialog>

      <InfoPopup ref={infoPopupRef} />
    </Box>
  );
};

export default PositionsDimension;
