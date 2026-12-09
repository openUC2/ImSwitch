// src/components/aufgaben/AufgabenCallDialog.jsx
// "Call from outside": the cURL command and the imswitchclient lines that run a saved job
// or macro, with its parameters. The text is selectable, and Copy works over plain http too
// (utils/copyText), because it copies while the click is handled.
import React, { useEffect, useState } from "react";
import {
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import ContentCopyOutlined from "@mui/icons-material/ContentCopyOutlined";

import { buildCall } from "./aufgabenCall";
import { copyText } from "../../utils/copyText";
import { useT } from "../../i18n";

const describe = (spec) => {
  const parts = [];
  if (spec.choices?.length) parts.push(spec.choices.join(" | "));
  else if (spec.minimum != null || spec.maximum != null)
    parts.push(`${spec.minimum ?? ""} .. ${spec.maximum ?? ""}`);
  else parts.push(spec.type);
  if (spec.unit) parts.push(spec.unit);
  return parts.join("  ");
};

const Snippet = ({ label, text }) => {
  const t = useT();
  const [state, setState] = useState(""); // "", "copied", "failed"
  useEffect(() => setState(""), [text]);
  const copy = async () => setState((await copyText(text)) ? "copied" : "failed");
  return (
    <Box>
      <Stack direction="row" alignItems="center" spacing={1} sx={{ mb: 0.5 }}>
        <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>
          {label}
        </Typography>
        {state && (
          <Typography variant="caption" color={state === "copied" ? "success.main" : "warning.main"}>
            {state === "copied" ? t("Copied") : t("Select the text and press Ctrl+C")}
          </Typography>
        )}
        <Button size="small" startIcon={<ContentCopyOutlined />} onClick={copy}>
          {t("Copy")}
        </Button>
      </Stack>
      <TextField
        value={text}
        multiline
        fullWidth
        size="small"
        onFocus={(e) => e.target.select()}
        InputProps={{ readOnly: true, sx: { fontFamily: "monospace", fontSize: 12 } }}
      />
    </Box>
  );
};

// call: { name, job, values, saved } - the job's file name, its document, the values the
// operator set, false for a bundled example
const AufgabenCallDialog = ({ call, onClose }) => {
  const t = useT();
  if (!call) return null;
  const { name, job, values = {}, saved = true } = call;
  const built = buildCall(name, job, values, saved);
  const parameters = Object.entries(job?.parameters || {});
  const isMacro = !!job?.metadata?.macro && saved;
  return (
    <Dialog open onClose={onClose} maxWidth="md" fullWidth>
      <DialogTitle>
        {t("Run {name} from outside", { name: job?.name || name })}
      </DialogTitle>
      <DialogContent>
        <Stack spacing={2}>
          <Typography variant="body2" color="text.secondary">
            {isMacro
              ? t("Starts the macro as its Live View button does. Parameters left out keep the macro's defaults.")
              : t("Starts this job as the Start button does. Parameters left out keep their defaults.")}
          </Typography>
          {parameters.length > 0 && (
            <Table size="small">
              <TableBody>
                {parameters.map(([key, spec]) => (
                  <TableRow key={key}>
                    <TableCell sx={{ fontFamily: "monospace" }}>{key}</TableCell>
                    <TableCell>{spec.title || ""}</TableCell>
                    <TableCell sx={{ color: "text.secondary" }}>{describe(spec)}</TableCell>
                    <TableCell sx={{ fontFamily: "monospace" }}>
                      {JSON.stringify(key in built.values ? built.values[key] : spec.default)}
                      {key in built.values ? "" : ` (${t("default")})`}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
          <Snippet label="cURL" text={built.curl} />
          <Snippet label={t("Python (imswitchclient)")} text={built.python} />
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>{t("Close")}</Button>
      </DialogActions>
    </Dialog>
  );
};

export default AufgabenCallDialog;
