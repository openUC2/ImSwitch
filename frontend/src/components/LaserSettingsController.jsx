/**
 * Laser Settings Controller Component
 *
 * Shows the firmware PWM parameters of every laser (current value, max value,
 * resolution, frequency) next to the ImSwitch value range, and lets the user
 * change PWM frequency / resolution on the device.
 */

import React, { useState, useEffect, useCallback } from "react";
import {
  Box,
  Button,
  Table,
  TableHead,
  TableBody,
  TableRow,
  TableCell,
  TextField,
  Alert,
} from "@mui/material";
import apiLaserControllerGetLaserNames from "../backendapi/apiLaserControllerGetLaserNames.js";
import apiLaserControllerGetLaserValueRanges from "../backendapi/apiLaserControllerGetLaserValueRanges.js";
import apiLaserControllerGetLaserPWMSettings from "../backendapi/apiLaserControllerGetLaserPWMSettings.js";
import apiLaserControllerSetLaserPWMSettings from "../backendapi/apiLaserControllerSetLaserPWMSettings.js";
import { InfoTitle } from "./InfoHint";
import { useT } from "../i18n";

const LaserSettingsController = () => {
  const t = useT();
  const [lasers, setLasers] = useState([]); // [{name, range, pwm, freq, res}]
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      const names = await apiLaserControllerGetLaserNames();
      const rows = await Promise.all(
        names.map(async (name) => {
          const [range, pwm] = await Promise.all([
            apiLaserControllerGetLaserValueRanges(name).catch(() => null),
            apiLaserControllerGetLaserPWMSettings(name).catch(() => null),
          ]);
          return { name, range, pwm, freq: pwm?.LASERFreq ?? "", res: pwm?.LASERRes ?? "" };
        })
      );
      setLasers(rows);
      setError(null);
    } catch (e) {
      setError(t("Could not load lasers: {message}", { message: e.message }));
    }
  }, [t]);

  useEffect(() => {
    load();
  }, [load]);

  const edit = (name, key, value) =>
    setLasers((ls) => ls.map((l) => (l.name === name ? { ...l, [key]: value } : l)));

  const apply = async (l) => {
    try {
      await apiLaserControllerSetLaserPWMSettings(l.name, Number(l.freq), Number(l.res));
      await load();
    } catch (e) {
      setError(t("Could not set PWM for {name}: {message}", { name: l.name, message: e.message }));
    }
  };

  return (
    <Box sx={{ p: 2 }}>
      <InfoTitle variant="h5"
        info={
          <>
            {t("PWM parameters reported by the firmware. Max value = 2^resolution (fully on). Applying new PWM settings switches the laser off; CAN lasers are read-only.")}
          </>
        }
      >
        {t("Laser Settings")}
      </InfoTitle>
      {error && <Alert severity="error">{error}</Alert>}
      <Table size="small">
        <TableHead>
          <TableRow>
            <TableCell>{t("Laser")}</TableCell>
            <TableCell>ID</TableCell>
            <TableCell>{t("ImSwitch range")}</TableCell>
            <TableCell>{t("Value")}</TableCell>
            <TableCell>{t("Max")}</TableCell>
            <TableCell>{t("Resolution (bit)")}</TableCell>
            <TableCell>{t("Frequency (Hz)")}</TableCell>
            <TableCell />
          </TableRow>
        </TableHead>
        <TableBody>
          {lasers.map((l) => {
            const remote = l.pwm?.node !== undefined;
            return (
              <TableRow key={l.name}>
                <TableCell>{l.name}</TableCell>
                <TableCell>
                  {l.pwm?.LASERid ?? "–"}
                  {remote && ` (CAN ${l.pwm.node})`}
                </TableCell>
                <TableCell>{l.range ? `${l.range[0]} – ${l.range[1]}` : "–"}</TableCell>
                {l.pwm && !l.pwm.error ? (
                  <>
                    <TableCell>{l.pwm.LASERval}</TableCell>
                    <TableCell>{l.pwm.LASERmax}</TableCell>
                    <TableCell>
                      <TextField
                        size="small"
                        type="number"
                        value={l.res}
                        disabled={remote}
                        inputProps={{ min: 1, max: 16 }}
                        onChange={(e) => edit(l.name, "res", e.target.value)}
                      />
                    </TableCell>
                    <TableCell>
                      <TextField
                        size="small"
                        type="number"
                        value={l.freq}
                        disabled={remote}
                        onChange={(e) => edit(l.name, "freq", e.target.value)}
                      />
                    </TableCell>
                    <TableCell>
                      {!remote && (
                        <Button size="small" variant="outlined" onClick={() => apply(l)}>
                          {t("Apply")}
                        </Button>
                      )}
                    </TableCell>
                  </>
                ) : (
                  <TableCell colSpan={5}>
                    {l.pwm?.error || t("Not reported (non-ESP32 laser or old firmware/uc2rest)")}
                  </TableCell>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <Button sx={{ mt: 2 }} variant="contained" onClick={load}>
        {t("Refresh")}
      </Button>
    </Box>
  );
};

export default LaserSettingsController;
