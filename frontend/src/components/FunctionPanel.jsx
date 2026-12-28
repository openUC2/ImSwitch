import React from "react";
import { Box, ButtonBase, Collapse, Typography } from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import InfoHint from "./InfoHint";
import useStoredState from "../hooks/useStoredState";

/**
 * One function on the right of the Live View (stage, autofocus, light ...). A click on its
 * title folds it away; this browser remembers what is folded.
 *
 * A folded panel is not drawn until it is opened once; after that it stays alive, so a
 * running autofocus survives folding.
 *
 * @param {string} id - unique name for remembering the state
 * @param {node} info - explanation, shown behind an "i"
 */
const FunctionPanel = ({ id, icon, title, info, children, ...box }) => {
  const [open, setOpen] = useStoredState(`imswitch.panel.${id}`, true);
  return (
    <Box mb={open ? 3 : 1} {...box}>
      <Box sx={{ display: "flex", alignItems: "center", mb: open ? 1 : 0 }}>
        <ButtonBase
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          sx={{
            flex: 1,
            fontSize: "inherit", // the theme's text sizes are relative; a button starts smaller
            justifyContent: "flex-start",
            gap: 1,
            py: 0.5,
            borderRadius: 1,
            "&:hover": { bgcolor: "action.hover" },
          }}
        >
          {icon}
          <Typography variant="h6">{title}</Typography>
          <ExpandMoreIcon
            color="action"
            sx={{ ml: "auto", mr: 0.5, transform: open ? "rotate(180deg)" : "none", transition: "transform .2s" }}
          />
        </ButtonBase>
        {info && <InfoHint>{info}</InfoHint>}
      </Box>
      <Collapse in={open} mountOnEnter>
        {children}
      </Collapse>
    </Box>
  );
};

export default FunctionPanel;
