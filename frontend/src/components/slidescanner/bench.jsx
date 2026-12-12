// The Slide Scanner's instrument look (optikit "Bench"): hairlines, mono values,
// openUC2 blue as the one accent. No Material buttons, cards or chips.
import React from "react";
import { Box } from "@mui/material";

export const C = {
  navy: "#023773",
  accent: "#023773",
  accentSoft: "#E4ECF6",
  green: "#85B918",
  teal: "#1F9C7C",
  page: "#FAF9F9",
  surface: "#FFFFFF",
  sunken: "#F2F1F1",
  line: "#E1E0E0",
  ink: "#141B24",
  ink2: "#5C5C5C",
  warn: "#B45309",
  error: "#B42318",
};
export const MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
export const SANS = 'Roboto, "Helvetica Neue", Arial, sans-serif';

export const Label = ({ children, sx }) => (
  <Box
    component="span"
    sx={{
      fontFamily: MONO,
      fontSize: 10,
      letterSpacing: ".08em",
      textTransform: "uppercase",
      color: C.ink2,
      ...sx,
    }}
  >
    {children}
  </Box>
);

export const Value = ({ children, sx, title }) => (
  <Box
    component="span"
    title={title}
    sx={{ fontFamily: MONO, fontSize: 13, color: C.ink, fontVariantNumeric: "tabular-nums", ...sx }}
  >
    {children}
  </Box>
);

/** A block of the side panel: hairline above, its label, then its content. */
export const Section = ({ title, aside, children, sx }) => (
  <Box sx={{ borderTop: `1px solid ${C.line}`, px: 2, py: 1.5, ...sx }}>
    {(title || aside) && (
      <Box sx={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", mb: 1 }}>
        <Label>{title}</Label>
        {aside}
      </Box>
    )}
    {children}
  </Box>
);

/** Label left, control right, one line. */
export const Row = ({ label, children }) => (
  <Box
    sx={{
      display: "grid",
      gridTemplateColumns: "92px 1fr",
      alignItems: "center",
      columnGap: 1,
      minHeight: 34,
    }}
  >
    <Label>{label}</Label>
    <Box sx={{ display: "flex", alignItems: "center", gap: 1, minWidth: 0 }}>{children}</Box>
  </Box>
);

export const Btn = ({ primary, danger, small, sx, children, ...props }) => (
  <Box
    component="button"
    type="button"
    sx={{
      fontFamily: SANS,
      fontSize: small ? 12 : 13,
      fontWeight: 500,
      height: small ? 26 : 32,
      px: small ? 1 : 1.5,
      borderRadius: "6px",
      border: `1px solid ${primary ? C.accent : danger ? C.error : C.line}`,
      background: primary ? C.accent : C.surface,
      color: primary ? "#fff" : danger ? C.error : C.ink,
      cursor: "pointer",
      whiteSpace: "nowrap",
      "&:hover:not(:disabled)": { borderColor: primary ? C.accent : C.ink2 },
      "&:disabled": { opacity: 0.45, cursor: "default" },
      "&:focus-visible": { outline: `2px solid ${C.accentSoft}`, outlineOffset: 1 },
      ...sx,
    }}
    {...props}
  >
    {children}
  </Box>
);

const fieldSx = {
  fontFamily: MONO,
  fontSize: 13,
  height: 28,
  px: 1,
  minWidth: 0,
  border: `1px solid ${C.line}`,
  borderRadius: "6px",
  background: C.surface,
  color: C.ink,
  "&:focus": { outline: `2px solid ${C.accentSoft}`, borderColor: C.accent },
  "&:disabled": { color: C.ink2, background: C.sunken },
};

export const Input = ({ sx, ...props }) => (
  <Box component="input" sx={{ ...fieldSx, width: "100%", ...sx }} {...props} />
);

/** <select> over ``options`` [{value, label}]; values are kept as strings by the DOM. */
export const Select = ({ value, onChange, options, sx, ...props }) => (
  <Box
    component="select"
    value={value}
    onChange={(e) => onChange(e.target.value)}
    sx={{ ...fieldSx, pr: 0.5, ...sx }}
    {...props}
  >
    {options.map((o) => (
      <option key={String(o.value)} value={o.value}>
        {o.label}
      </option>
    ))}
  </Box>
);

/** Tabs of the header: text with a rule under the open one. */
export const Tab = ({ active, children, ...props }) => (
  <Box
    component="button"
    type="button"
    sx={{
      fontFamily: SANS,
      fontSize: 13,
      fontWeight: 500,
      height: "100%",
      px: 1.5,
      border: 0,
      borderBottom: `2px solid ${active ? "#fff" : "transparent"}`,
      background: "transparent",
      color: active ? "#fff" : "rgba(255,255,255,.7)",
      cursor: "pointer",
      "&:hover": { color: "#fff" },
    }}
    {...props}
  >
    {children}
  </Box>
);

/** A thin progress rule. */
export const Meter = ({ value, color = C.accent }) => (
  <Box sx={{ height: 4, background: C.sunken, borderRadius: 2, overflow: "hidden" }}>
    <Box
      sx={{
        height: "100%",
        width: `${Math.round(Math.max(0, Math.min(1, value || 0)) * 100)}%`,
        background: color,
        transition: "width .4s",
      }}
    />
  </Box>
);

export const Note = ({ children, tone, sx }) => (
  <Box
    sx={{
      fontFamily: SANS,
      fontSize: 12,
      lineHeight: 1.45,
      color: tone === "error" ? C.error : tone === "warn" ? C.warn : C.ink2,
      ...sx,
    }}
  >
    {children}
  </Box>
);
