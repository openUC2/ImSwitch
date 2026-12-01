import { Toolbar, Typography, IconButton, Box } from "@mui/material";
import MenuOpen from "@mui/icons-material/MenuOpen";
import { useSelector } from "react-redux";
import SettingsMenu from "./SettingsMenu.jsx";
import StorageButton from "../StorageButton.js";
import * as uc2Slice from "../../state/slices/UC2Slice.js";
import { SYSTEM_PAGE_KEYS } from "../SystemPage.jsx";

/**
 * ImSwitch TopBar Component
 */
const TopBar = ({
  isMobile,
  sidebarVisible,
  setSidebarVisible,
  selectedPlugin,
  onSettingsNavigate,
  onStorageChange,
  // 48 px instead of 64 px: on a 480 px tall touchscreen every row counts.
  dense = false,
  // Height in px (App: 64 or 48 times the UI size); the content starts below it.
  height,
}) => {
  // Get backend connection status
  const uc2State = useSelector(uc2Slice.getUc2State);
  const isBackendConnected = uc2State.backendConnected;
  // The system pages are tabs of one "System" page.
  const pageTitle = SYSTEM_PAGE_KEYS.includes(selectedPlugin)
    ? "System"
    : selectedPlugin;
  return (
    <Box
      sx={(theme) => ({
        width: "100%",
        background: theme.palette.background.paper,
        color: theme.palette.text.primary,
        borderBottom: "1px solid",
      })}
    >
      <Toolbar
        variant="dense"
        sx={{
          width: "100%",
          display: "flex",
          alignItems: "center",
          px: dense ? 1 : 2,
          minHeight: height ?? (dense ? 48 : 64),
        }}
      >
        <>
          {isMobile ? (
            <IconButton
              edge="start"
              color="inherit"
              onClick={() => setSidebarVisible(!sidebarVisible)}
              sx={{ mr: 2 }}
            >
              <MenuOpen sx={{ transform: "scaleX(-1)" }} />
            </IconButton>
          ) : (
            <></>
          )}
        </>

        <Typography
          variant="h6"
          sx={{
            flexGrow: 1,
            fontWeight: "bold",
            fontSize: isMobile || dense ? "1rem" : "1.25rem",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
          }}
        >
          {isMobile || dense ? pageTitle : `ImSwitch UI - ${pageTitle}`}
        </Typography>

        <StorageButton
          onStorageChange={onStorageChange}
          disabled={!isBackendConnected}
        />
        <SettingsMenu onNavigate={onSettingsNavigate} />
      </Toolbar>
    </Box>
  );
};

export default TopBar;
