// Stored STORM runs: localize them again (here, in webSMLM or both), and see how good they are
// and how far the sample drifted.
import React, { useCallback, useEffect, useState } from "react";
import { useSelector } from "react-redux";
import {
  Alert, Box, Button, CircularProgress, IconButton, Menu, MenuItem, Paper, Table, TableBody, TableCell,
  TableContainer, TableHead, TableRow, Tooltip, Typography,
} from "@mui/material";
import { FolderOpen, Refresh } from "@mui/icons-material";
import * as api from "../../backendapi/apiSTORMReconController";
import { getConnectionSettingsState } from "../../state/slices/ConnectionSettingsSlice";
import { openInFileManager } from "../../utils/openInFileManager";
import { number } from "./RunCharts";

const POLL_MS = 1500;
const AGAIN = [
  ["here", "ImSwitch", { process_locally: true, websmlm: false }],
  ["websmlm", "webSMLM, in this browser", { process_locally: false, websmlm: true }],
  ["both", "Both, to compare", { process_locally: true, websmlm: true }],
];

/** onAgain(request): localize a run again; running: a run or such an analysis is going on */
export default function Recordings({ running, onAgain, errorText }) {
  const { ip, apiPort } = useSelector(getConnectionSettingsState);
  const [runs, setRuns] = useState(null);
  const [report, setReport] = useState(null); // {state, run, numbers, picture, error}
  const [shown, setShown] = useState(null); // run whose report is open
  const [menu, setMenu] = useState(null); // {anchor, run}
  const [error, setError] = useState(null);

  const load = useCallback(
    () => api.apiSTORMListRuns().then(setRuns).catch((e) => setError(errorText(e))),
    [errorText],
  );
  useEffect(() => { load(); }, [load, running]);

  const measuring = report?.state === "running";
  useEffect(() => {
    if (!measuring) return undefined;
    const id = setInterval(async () => {
      try {
        const now = await api.apiSTORMGetReport();
        setReport(now);
        if (now.state === "done") load();
      } catch (e) {
        setError(errorText(e));
      }
    }, POLL_MS);
    return () => clearInterval(id);
  }, [measuring, load, errorText]);

  const measure = async (run) => {
    setShown(run.name);
    if (run.quality) return;
    try {
      setError(null);
      setReport(await api.apiSTORMReport(run.table));
    } catch (e) {
      setShown(null);
      setError(errorText(e));
    }
  };
  if (!runs) return error ? <Alert severity="error">{error}</Alert> : <CircularProgress size={24} />;
  const open = runs.find((r) => r.name === shown);
  const quality = open?.quality;
  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
      {error && <Alert severity="error" onClose={() => setError(null)}>{error}</Alert>}
      {open && (
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
            <Typography variant="subtitle1" sx={{ flex: 1, wordBreak: "break-all" }}>{open.name}</Typography>
            <Button size="small" onClick={() => setShown(null)}>Close</Button>
          </Box>
          {quality ? (
            <>
              <Box component="ul" sx={{ my: 1, pl: 2.5 }}>
                {quality.findings.map((text) => <Typography key={text} component="li" variant="body2">{text}</Typography>)}
              </Box>
              {open.picture && (
                <Box component="img" alt={`Quality and drift of ${open.name}`}
                  src={`${ip}:${apiPort}/imswitch/data${encodeURI(open.picture)}`} sx={{ width: "100%", borderRadius: 1 }} />
              )}
              <Typography variant="caption" color="text.secondary" component="div">
                The table and the picture without the drift lie next to the recording (*_corrected).
              </Typography>
            </>
          ) : report?.state === "error" ? (
            <Alert severity="error">{report.error}</Alert>
          ) : (
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, py: 2 }}>
              <CircularProgress size={18} /><Typography variant="body2">Measuring quality and drift…</Typography>
            </Box>
          )}
        </Paper>
      )}
      <TableContainer component={Paper} variant="outlined" sx={{ maxHeight: "65vh" }}>
        <Table size="small" stickyHeader sx={{ "& .MuiTableCell-root": { px: 1 } }}>
          <TableHead>
            <TableRow>
              <TableCell>Recording</TableCell>
              <TableCell align="right">Frames</TableCell>
              <TableCell align="right">Localizations</TableCell>
              <TableCell align="right">Drift (nm)</TableCell>
              <TableCell align="right">
                <Tooltip arrow title="Fourier ring correlation, without and with the drift taken out">
                  <span>Resolution (nm)</span>
                </Tooltip>
              </TableCell>
              <TableCell align="right">
                <IconButton size="small" onClick={load} aria-label="Read the list again"><Refresh fontSize="small" /></IconButton>
              </TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {!runs.length && (
              <TableRow><TableCell colSpan={6}>
                <Typography variant="body2" color="text.secondary">Nothing recorded yet.</Typography>
              </TableCell></TableRow>
            )}
            {runs.map((run) => (
              <TableRow key={run.name} hover selected={run.name === shown}>
                <TableCell sx={{ wordBreak: "break-all", minWidth: "11rem" }}>{run.name}</TableCell>
                <TableCell align="right">{number(run.frames, 0)}</TableCell>
                <TableCell align="right">{number(run.localizations, 0)}</TableCell>
                <TableCell align="right">{number(run.quality?.drift, 0)}</TableCell>
                <TableCell align="right">
                  {run.quality?.resolution
                    ? `${number(run.quality.resolution, 0)} → ${number(run.quality.resolution_corrected, 0)}` : "–"}
                </TableCell>
                <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>
                  <Button size="small" disabled={!run.table || measuring} onClick={() => measure(run)}>
                    {run.quality ? "Report" : "Quality, drift"}
                  </Button>
                  <Button size="small" disabled={!run.stack || running}
                    onClick={(e) => setMenu({ anchor: e.currentTarget, run })}>
                    Localize again
                  </Button>
                  <IconButton size="small" onClick={() => openInFileManager(run.folder)} aria-label={`Show ${run.name} in the File Manager`}>
                    <FolderOpen fontSize="small" />
                  </IconButton>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
      <Menu open={Boolean(menu)} anchorEl={menu?.anchor} onClose={() => setMenu(null)}>
        {AGAIN.map(([key, label, request]) => (
          <MenuItem key={key} onClick={() => { onAgain({ path: menu.run.folder, ...request }); setMenu(null); }}>{label}</MenuItem>
        ))}
      </Menu>
    </Box>
  );
}
