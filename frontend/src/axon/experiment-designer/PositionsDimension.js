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
import useReadPosition from "../../hooks/useReadPosition";
import * as wellSelectorSlice from "../../state/slices/WellSelectorSlice";
import * as experimentUISlice from "../../state/slices/ExperimentUISlice";
import { useT } from "../../i18n";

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
  const t = useT();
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
  const readPosition = useReadPosition();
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
    const { x, y, z } = readPosition();
    dispatch(
      experimentSlice.createPoint({
        x,
        y,
        z,
        name: `Position ${pointList.length + 1}`,
        shape: "",
      }),
    );
    infoPopupRef.current?.showMessage(t("Added position: X={x}, Y={y}", { x, y }));
  }, [dispatch, readPosition, pointList.length, t]);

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
      includeZ
        ? t("Moving stage to {name} (incl. Z)", { name: point.name || t("position") })
        : t("Moving stage to {name} (XY only)", { name: point.name || t("position") }),
    );
  }, [moveSpeedXY, t]);

  const handleRemovePosition = useCallback(
    (index) => dispatch(experimentSlice.removePoint(index)),
    [dispatch],
  );

  const handleClearAll = useCallback(() => {
    dispatch(experimentSlice.setPointList([]));
    infoPopupRef.current?.showMessage(t("All positions cleared"));
  }, [dispatch, t]);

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
      infoPopupRef.current?.showMessage(t("No positions to save"));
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
    infoPopupRef.current?.showMessage(t("Saved {pointList} positions to CSV", { pointList: pointList.length }));
  }, [pointList, t]);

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
            infoPopupRef.current?.showMessage(t("CSV file is empty or has no data rows"));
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
            infoPopupRef.current?.showMessage(t("CSV must have 'x' and 'y' columns"));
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
            t("Imported {newPoints} position(s) — appended to {pointList} existing.", { newPoints: newPoints.length, pointList: pointList.length }),
          );
        } catch (err) {
          console.error("Failed to parse CSV:", err);
          infoPopupRef.current?.showMessage(t("Failed to parse CSV file"));
        }
      };
      reader.readAsText(file);
      event.target.value = "";
    },
    [dispatch, pointList, t],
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
          📍 {t("Select positions on the Plate Map. They appear here at once: edit the name and X/Y/Z below, or drive the stage to a row. Only checked rows are scanned.")}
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
        {t("Add Current Stage Position")}
      </Button>

      {/* Save / Load CSV */}
      <Box sx={{ display: "flex", gap: 1, mb: 2 }}>
        <Tooltip title={t("Export all positions to a CSV file on disc")}>
          <span style={{ flex: 1, display: "flex" }}>
            <Button
              size="small"
              variant="outlined"
              fullWidth
              startIcon={<SaveAltIcon />}
              onClick={handleSavePositions}
              disabled={pointList.length === 0}
            >
              {t("Export (CSV)")}
            </Button>
          </span>
        </Tooltip>
        <Tooltip title={t("Import positions from a CSV file and append them to the current list")}>
          <Button
            size="small"
            variant="outlined"
            fullWidth
            startIcon={<FileUploadIcon />}
            onClick={handleLoadPositions}
            sx={{ flex: 1 }}
          >
            {t("Import (append)")}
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
              {t("Positions")} (
              {checkedCount < pointList.length
                ? t("{checkedCount} of {pointList} to scan", { checkedCount, pointList: pointList.length })
                : pointList.length}
              )
            </Typography>
            <Button size="small" color="error" variant="text" onClick={handleClearAllClick}>
              {t("Clear All")}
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
                    {t("Even brightness: picture of clear glass before the scan, at X {x}, Y {y} µm (9 fields)", { x: Math.round(glassSpot.x), y: Math.round(glassSpot.y) })}
                  </Typography>
                }
              />
              <Tooltip title={t("Move the stage to the glass spot (XY)")}>
                <IconButton size="small" onClick={() => handleGoto({ ...glassSpot, name: t("the glass spot") })}>
                  <MyLocationIcon fontSize="small" />
                </IconButton>
              </Tooltip>
              <Tooltip title={t("Take the glass spot here, where the stage is")}>
                <IconButton size="small"
                  onClick={() => {
                    const { x, y } = readPosition();
                    dispatch(experimentSlice.setFlatFieldSpot({ x, y }));
                  }}>
                  <AddLocationIcon fontSize="small" />
                </IconButton>
              </Tooltip>
              <Tooltip title={t("Forget the glass spot")}>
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
                <Tooltip key="scan" title={t("Scan all / none")}>
                  <Checkbox
                    size="small"
                    sx={{ p: 0 }}
                    checked={checkedCount === pointList.length}
                    indeterminate={checkedCount > 0 && checkedCount < pointList.length}
                    onChange={() => handleScanChecked(null, checkedCount < pointList.length)}
                    inputProps={{ "aria-label": t("Scan all or none") }}
                  />
                </Tooltip>,
                <span key="n">#</span>,
                <span key="name">{t("Name")}</span>,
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
                    inputProps={{ "aria-label": t("Scan {name}", { name: point.name || t("row {idx}", { idx: idx + 1 }) }) }}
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
                    <Tooltip title={t("Move stage here — XY only (keeps current focus)")}>
                      <IconButton size="small" onClick={() => handleGoto(point, false)}>
                        <MyLocationIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                    <Tooltip title={t("Move stage here — including Z")}>
                      <IconButton size="small" onClick={() => handleGoto(point, true)}>
                        <HeightIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                    <Tooltip title={t("Remove position")}>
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
        title={t("Clear all positions?")}
        text={t("This removes all {pointList} positions and areas from the experiment. This cannot be undone.", { pointList: pointList.length })}
        confirmLabel={t("Clear All")}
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
          label={t("Don't ask me again")}
        />
      </ConfirmDialog>

      <InfoPopup ref={infoPopupRef} />
    </Box>
  );
};

export default PositionsDimension;
