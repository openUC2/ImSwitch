// The plate map's "New overview": one click takes a new picture of the chosen
// slides (all four unless the arrow says otherwise) with the overview camera
// and shows it on the map; slides not taken again keep their last picture.
// Only in setups with an overview camera; its calibration lives in the
// Overview tab.
import React, { useState } from "react";
import { useDispatch } from "react-redux";
import {
  Box,
  Button,
  ButtonGroup,
  Checkbox,
  CircularProgress,
  Divider,
  ListSubheader,
  Menu,
  MenuItem,
  Tooltip,
} from "@mui/material";
import PhotoCameraIcon from "@mui/icons-material/PhotoCamera";
import ArrowDropDownIcon from "@mui/icons-material/ArrowDropDown";

import { setNotification } from "../state/slices/NotificationSlice";
import { ALL_SLIDES, slideList, useOverviewCamera, useTakeTrayOverview } from "./useTrayOverview";
import { useT } from "../i18n";

const NOTIFY = { success: "success", warning: "warning", error: "error" };
const SLIDES_KEY = "wp2-overviewSlides";

const savedSlides = () => {
  try {
    const s = JSON.parse(localStorage.getItem(SLIDES_KEY));
    const ok = Array.isArray(s) && s.filter((n) => ALL_SLIDES.includes(n));
    return ok && ok.length ? ok : ALL_SLIDES;
  } catch (e) {
    return ALL_SLIDES;
  }
};

const TrayOverviewButton = ({ disabled = false }) => {
  const t = useT();
  const dispatch = useDispatch();
  const { camera, reload } = useOverviewCamera();
  const { busy, take } = useTakeTrayOverview();
  const [slides, setSlides] = useState(savedSlides);
  const [menuAnchor, setMenuAnchor] = useState(null);

  if (!camera?.name) return null;

  const choose = (next) => {
    if (!next.length) return; // at least one slide
    const sorted = [...next].sort((a, b) => a - b);
    setSlides(sorted);
    localStorage.setItem(SLIDES_KEY, JSON.stringify(sorted));
  };
  const all = slides.length === ALL_SLIDES.length;
  const problems = camera.problems || [];
  const help = !camera.calibrated
    ? t("The overview camera is not calibrated: calibrate it in the Overview tab first.")
    : problems.length
      ? problems.join(" ")
      : [
          t("A new picture of {slides} from the overview camera, shown on the map.", { slides: slideList(slides, t) }),
          !all && t("The other slides keep their last picture."),
          t("The stage drives to a few X/Y positions and back; Z goes to the height of the calibration (away from the objective) and back. The arrow chooses the slides."),
        ].filter(Boolean).join(" ");

  const onClick = async () => {
    const { severity, text } = await take(slides);
    dispatch(
      setNotification({
        message: text,
        type: NOTIFY[severity] || "info",
        autoHideDuration: severity === "error" ? 12000 : 5000,
      }),
    );
    reload();
  };

  const off = disabled || busy || !camera.calibrated;
  return (
    <>
      {/* The span keeps the tooltip on a disabled button; hovering asks again
          (Z or the camera may have changed since the map opened). */}
      <Tooltip title={help} arrow>
        <Box component="span" onMouseEnter={() => !busy && reload()}>
          <ButtonGroup
            size="small"
            variant="outlined"
            color={camera.calibrated && problems.length ? "warning" : "primary"}
            disabled={off}
          >
            <Button
              startIcon={busy ? <CircularProgress size={16} /> : <PhotoCameraIcon />}
              onClick={onClick}
              sx={{ whiteSpace: "nowrap" }}
            >
              {busy ? t("Taking overview…") : all ? t("New overview") : t("New overview: {slides}", { slides: slideList(slides, t) })}
            </Button>
            <Button
              aria-label={t("Choose the slides")}
              onClick={(e) => setMenuAnchor(e.currentTarget)}
              sx={{ px: 0.25, minWidth: 0 }}
            >
              <ArrowDropDownIcon fontSize="small" />
            </Button>
          </ButtonGroup>
        </Box>
      </Tooltip>
      <Menu anchorEl={menuAnchor} open={Boolean(menuAnchor)} onClose={() => setMenuAnchor(null)}>
        <ListSubheader sx={{ lineHeight: "32px" }}>{t("Slides to take")}</ListSubheader>
        {ALL_SLIDES.map((n) => {
          const on = slides.includes(n);
          return (
            <MenuItem
              key={n}
              dense
              onClick={() => choose(on ? slides.filter((s) => s !== n) : [...slides, n])}
            >
              <Checkbox size="small" checked={on} sx={{ p: 0, mr: 1 }} />
              {t("Slide {n}", { n })}
            </MenuItem>
          );
        })}
        <Divider />
        <MenuItem dense disabled={all} onClick={() => choose(ALL_SLIDES)}>
          {t("All slides")}
        </MenuItem>
      </Menu>
    </>
  );
};

export default TrayOverviewButton;
