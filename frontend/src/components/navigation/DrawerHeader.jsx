import { Avatar, Box, ButtonBase, IconButton, Tooltip, Typography } from "@mui/material";
import { useTheme } from "@mui/material/styles";
import MenuOpen from "@mui/icons-material/MenuOpen";
import { useT } from "../../i18n";

/** The logo is the home button: it leads to all apps. */
function DrawerHeader({ sidebarVisible, setSidebarVisible, isMobile, onHome }) {
  const t = useT();
  const theme = useTheme();
  return (
    <Box
      sx={{
        display: "flex",
        alignItems: "center",
        justifyContent: sidebarVisible ? "space-between" : "center",
        px: 2,
        py: 1.5,
        minHeight: 64 * (theme.uiScale ?? 1),
        borderBottom: `1px solid ${theme.palette.divider}`,
        background: theme.palette.background.paper,
        zIndex: 2,
      }}
    >
      <Tooltip title={t("All apps")} placement="right">
        <ButtonBase
          onClick={onHome}
          aria-label={t("All apps")}
          sx={{ display: "flex", alignItems: "center", gap: 1, p: 0.5, m: -0.5, borderRadius: 1 }}
        >
          <Avatar
            src={`${process.env.PUBLIC_URL}/logo192.png`}
            sx={{ width: 36 * (theme.uiScale ?? 1), height: 36 * (theme.uiScale ?? 1) }}
          />
          {sidebarVisible && (
            <Typography
              variant="h6"
              sx={{ fontWeight: "bold", fontSize: isMobile ? "1rem" : "1.15rem" }}
            >
              openUC2
            </Typography>
          )}
        </ButtonBase>
      </Tooltip>
      <IconButton
        onClick={() => setSidebarVisible(!sidebarVisible)}
        size="large"
        edge="end"
        sx={{ ml: 1 }}
        aria-label={sidebarVisible ? t("Close sidebar") : t("Open sidebar")}
      >
        {sidebarVisible ? (
          <MenuOpen />
        ) : (
          <MenuOpen sx={{ transform: "scaleX(-1)" }} />
        )}
      </IconButton>
    </Box>
  );
}

export default DrawerHeader;
