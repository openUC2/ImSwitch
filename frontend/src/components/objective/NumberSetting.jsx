// src/components/objective/NumberSetting.jsx
// A number (`text`: a name) that is stored when it is confirmed (Enter, or leaving the field): no
// save button per value. Escape brings the stored value back.
import React, { useEffect, useRef, useState } from "react";
import { InputAdornment, TextField } from "@mui/material";

// with the decimal sign of the texts around it; both signs can be typed
const shown = (value) =>
  value === null || value === undefined ? "" : Number(value).toLocaleString(undefined, { useGrouping: false, maximumFractionDigits: 3 });

export default function NumberSetting({ label, value, unit, onSave, min = 0, max = Infinity, helper, disabled, required, presets, text = false, sx }) {
  const [draft, setDraft] = useState(null); // null: shows the stored value
  const cancelled = useRef(false);
  useEffect(() => setDraft(null), [value]);

  const parsed = text ? String(draft ?? "").trim() : Number(String(draft ?? "").replace(",", "."));
  const valid = draft === null || (draft.trim() !== "" && (text || (Number.isFinite(parsed) && parsed >= min && parsed <= max)));
  const commit = () => {
    if (cancelled.current) {
      cancelled.current = false;
      return;
    }
    if (draft !== null && valid && parsed !== (text ? value : Number(value ?? NaN))) {
      // refused by the backend: the stored value shows again
      Promise.resolve(onSave(parsed)).finally(() => setDraft(null));
    }
    else if (draft !== null && valid) setDraft(null);
  };

  return (
    <TextField
      label={label}
      size="small"
      value={draft ?? (text ? value ?? "" : shown(value))}
      disabled={disabled}
      error={!valid || (required && !(Number(value) > 0) && draft === null)}
      helperText={helper}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.target.blur();
        else if (e.key === "Escape") {
          cancelled.current = true;
          setDraft(null);
          e.target.blur();
        }
      }}
      InputProps={{ endAdornment: <InputAdornment position="end">{unit}</InputAdornment> }}
      inputProps={{ inputMode: text ? "text" : "decimal", "aria-label": label, ...(presets ? { "data-keypad-presets": presets } : {}) }}
      sx={sx}
    />
  );
}
