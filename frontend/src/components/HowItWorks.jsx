import React from "react";
import { Box, ButtonBase, Collapse, Paper, Typography } from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import useStoredState from "../hooks/useStoredState";
import { useT } from "../i18n";

/**
 * What a procedure does, above its controls: open on the first visit, and folded away for
 * good with one click. ``children`` is the text or the steps.
 */
const HowItWorks = ({ id, children }) => {
  const t = useT();
  const [open, setOpen] = useStoredState(`imswitch.howItWorks.${id}`, true);
  return (
    <Paper variant="outlined" sx={{ mb: 2, borderLeft: 3, borderLeftColor: "info.main" }}>
      <ButtonBase
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        sx={{ width: "100%", justifyContent: "space-between", px: 2, py: 1 }}
      >
        <Typography variant="subtitle2">{t("How it works")}</Typography>
        <ExpandMoreIcon
          color="action"
          sx={{ transform: open ? "rotate(180deg)" : "none", transition: "transform .2s" }}
        />
      </ButtonBase>
      <Collapse in={open}>
        <Box sx={{ px: 2, pb: 1.5, typography: "body2", "& ol": { m: 0, pl: 2.5 } }}>{children}</Box>
      </Collapse>
    </Paper>
  );
};

export default HowItWorks;
