import { useEffect } from "react";
import { useDispatch, useSelector } from "react-redux";
import { Box, Typography } from "@mui/material";
import { red } from "@mui/material/colors";
import * as uc2Slice from "../state/slices/UC2Slice.js";
import { getWebSocketState } from "../state/slices/WebSocketSlice.js";
import apiUC2ConfigControllerGetBusStatus from "../backendapi/apiUC2ConfigControllerGetBusStatus";
import { useT } from "../i18n";

// A solid red bar along the bottom of every page (also the kiosk) while the hardware
// emergency stop is pressed. The press and the release arrive as sigBusStatusUpdate
// (WebSocketHandler -> UC2Slice). The state is also read whenever the server, the board
// or the socket (re)connects, since a button pressed before the page opened sends it no
// event, and after each change, since the release event does not say whether bus power
// came back.
const EmergencyStopBar = () => {
  const t = useT();
  const dispatch = useDispatch();
  const { emergencyActive, backendConnected, uc2Connected } = useSelector(uc2Slice.getUc2State);
  const socketConnected = useSelector(getWebSocketState)?.connected;

  useEffect(() => {
    if (!backendConnected || !uc2Connected) return undefined;
    let current = true; // a later read supersedes this one
    apiUC2ConfigControllerGetBusStatus()
      .then((status) => {
        if (current && status && typeof status === "object") {
          dispatch(uc2Slice.setBusStatus(status));
        }
      })
      .catch(() => {}); // no UC2 board in this setup
    return () => {
      current = false;
    };
  }, [backendConnected, uc2Connected, socketConnected, emergencyActive, dispatch]);

  if (!emergencyActive) return null;

  return (
    <Box
      role="alert"
      sx={{
        position: "fixed",
        left: 0,
        right: 0,
        bottom: 0,
        // above dialogs too: nothing on the screen may hide it
        zIndex: (theme) => theme.zIndex.modal + 1,
        bgcolor: red[800],
        color: "#fff",
        px: 2,
        py: 1,
        borderTop: `2px solid ${red[900]}`,
      }}
    >
      <Typography variant="subtitle1" component="p" sx={{ fontWeight: 700, lineHeight: 1.3 }}>
        {t("Emergency stop pressed")}
      </Typography>
      <Typography variant="body2" component="p">
        {t("Bus power is off: motors, lights and lasers have no power, and the stage positions are lost.")}
      </Typography>
      <Typography variant="body2" component="p">
        {t("To continue: release the button, switch the bus power on if it stays off, then home the stage.")}
      </Typography>
    </Box>
  );
};

export default EmergencyStopBar;
