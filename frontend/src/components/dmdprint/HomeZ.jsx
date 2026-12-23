// Homing in a setup with a DMD: locked, because a printing plate or a vat may stand in the way of
// an axis that runs until it meets its switch. Here Z can be homed once both are out; the next
// print locks it again (PositionerController.setHomingAllowed).
import React, { useCallback, useEffect, useState } from "react";
import { Alert, Button, FormControlLabel, Stack, Switch } from "@mui/material";
import apiPositionerControllerGetHomingStatus from "../../backendapi/apiPositionerControllerGetHomingStatus";
import apiPositionerControllerHomeAxis from "../../backendapi/apiPositionerControllerHomeAxis";
import apiPositionerControllerSetHomingAllowed from "../../backendapi/apiPositionerControllerSetHomingAllowed";

/** ``nonce``: another value asks the stage again (it costs it a few answers, so not all the time). */
const HomeZ = ({ act, disabled, nonce }) => {
  const [homing, setHoming] = useState(null);
  const refresh = useCallback(() => apiPositionerControllerGetHomingStatus().then(setHoming).catch(() => {}), []);
  useEffect(() => { refresh(); }, [refresh, nonce]);
  const allow = (allowed) => act(async () => {
    if (allowed && !window.confirm("Homing drives an axis until it meets its switch.\n\nAre the vat and the printing plate "
      + "out, and is nothing in the way of the stage and the objective?")) return;
    setHoming(await apiPositionerControllerSetHomingAllowed(allowed));
  });
  const homeZ = () => act(async () => {
    if (!window.confirm("Home Z now? Z moves until it meets its switch.")) return;
    await apiPositionerControllerHomeAxis("Z");
    setTimeout(refresh, 15000);  // about when it has arrived
  });
  const homed = homing?.homed?.Z;
  return (
    <>
      {homed === false && (
        <Alert severity="warning">
          Z was not homed since the microscope was switched on, so a zero layer from before no longer fits. With the vat and the
          plate out: allow homing, home Z, then put them back.
        </Alert>
      )}
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <FormControlLabel label="Allow homing (vat and plate are out)"
          control={<Switch size="small" checked={Boolean(homing) && !homing.homingLocked} disabled={disabled || !homing} onChange={(e) => allow(e.target.checked)} />} />
        <Button size="small" variant="outlined" disabled={disabled || !homing || Boolean(homing.homingLocked)} onClick={homeZ}>Home Z</Button>
      </Stack>
    </>
  );
};

export default HomeZ;
