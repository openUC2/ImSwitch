import { useState } from "react";
import {
  Box,
  ButtonBase,
  Collapse,
  Table,
  TableBody,
  TableCell,
  TableRow,
  Typography,
} from "@mui/material";
import ChevronRightIcon from "@mui/icons-material/ChevronRight";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import {
  LABEL_MAP,
  formatSimpleValue,
  formatValue,
  groupAcquisitionAttributes,
} from "../utils/metadataFormat";

// The image metadata the details pane and the image preview show: the known keys
// as label/value rows, then the image description (OME / ImSwitch JSON) below.

// The rows for the known keys that have a value (the description comes separately)
export const metadataRows = (metadata) =>
  Object.keys(LABEL_MAP)
    .filter((key) => key !== "description" && metadata?.[key] != null)
    .map((key) => ({ label: LABEL_MAP[key], value: formatValue(key, metadata[key]) }))
    .filter(({ value }) => value != null);

export const MetadataTable = ({ rows, compact = false }) => (
  <Table
    size="small"
    sx={{
      "& td, & th": {
        px: 0.5,
        py: compact ? 0.25 : 0.5,
        fontSize: compact ? "0.75rem" : "0.8125rem",
        verticalAlign: "top",
      },
      "& tr:last-of-type > *": { borderBottom: 0 },
    }}
  >
    <TableBody>
      {rows.map(({ label, value }) => (
        <TableRow key={label}>
          <TableCell
            component="th"
            scope="row"
            sx={{ width: "1%", pr: 1.5, whiteSpace: "nowrap", color: "text.secondary" }}
          >
            {label}
          </TableCell>
          <TableCell sx={{ overflowWrap: "anywhere" }}>{value}</TableCell>
        </TableRow>
      ))}
    </TableBody>
  </Table>
);

const CollapsibleSection = ({ title, children }) => {
  const [open, setOpen] = useState(false);
  return (
    <Box sx={{ border: 1, borderColor: "divider", borderRadius: 1, overflow: "hidden" }}>
      <ButtonBase
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        sx={{
          width: "100%",
          justifyContent: "flex-start",
          gap: 0.5,
          px: 0.5,
          py: 0.25,
          typography: "caption",
          fontWeight: 500,
          color: "text.secondary",
          textAlign: "left",
          bgcolor: "action.hover",
          "&:hover": { bgcolor: "action.selected" },
        }}
      >
        {open ? <ExpandMoreIcon fontSize="small" /> : <ChevronRightIcon fontSize="small" />}
        <span>{title}</span>
      </ButtonBase>
      <Collapse in={open} unmountOnExit>
        <Box sx={{ px: 1, py: 0.5, display: "flex", flexDirection: "column", gap: 0.5 }}>
          {children}
        </Box>
      </Collapse>
    </Box>
  );
};

const simpleRows = (entries) =>
  entries.map(([label, value]) => ({ label, value: formatSimpleValue(value) }));

// The image description: JSON objects become a table and one section per nested object
export const DescriptionBlock = ({ value }) => {
  let parsed = value;
  if (typeof value === "string") {
    try {
      parsed = JSON.parse(value);
    } catch {
      parsed = value;
    }
  }
  if (typeof parsed !== "object" || parsed === null) {
    return (
      <Typography variant="body2" sx={{ overflowWrap: "anywhere" }}>
        {String(parsed)}
      </Typography>
    );
  }

  const topLevel = [];
  const nested = [];
  for (const entry of Object.entries(parsed)) {
    const v = entry[1];
    (typeof v === "object" && v !== null && !Array.isArray(v) ? nested : topLevel).push(entry);
  }

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}>
      {topLevel.length > 0 && <MetadataTable rows={simpleRows(topLevel)} />}
      {nested.map(([sectionName, sectionData]) => (
        <CollapsibleSection key={sectionName} title={sectionName}>
          {sectionName === "AcquisitionAttributes" ? (
            Object.entries(groupAcquisitionAttributes(sectionData)).map(([group, entries]) => (
              <CollapsibleSection key={group} title={group}>
                <MetadataTable
                  compact
                  rows={entries.map(({ label, value: v }) => ({
                    label,
                    value: formatSimpleValue(v),
                  }))}
                />
              </CollapsibleSection>
            ))
          ) : (
            <MetadataTable compact rows={simpleRows(Object.entries(sectionData))} />
          )}
        </CollapsibleSection>
      ))}
    </Box>
  );
};
