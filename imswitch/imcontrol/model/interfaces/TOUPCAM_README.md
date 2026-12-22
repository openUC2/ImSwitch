# ToupTek (Toupcam) camera integration

Support for ToupTek/Toupcam USB cameras (including astro/microscopy models
sold as ToupCam, RisingCam, Meade, Omegon etc. that use `libtoupcam`),
integrated the same way as the HIK camera: SDK pull-mode callback into a small
ring buffer, hardware ROI/crop, software/external trigger, and automatic
reconnect on USB drop.

## Components

| File | Purpose |
|---|---|
| `toupcamcamera.py` | `CameraToupcam` interface (mirrors `CameraHIK` API) |
| `toupcamsdk/toupcam.py` | official vendor ctypes wrapper (v60.31631.20260606, marked ImSwitch patch in `__initlib`) |
| `toupcamsdk/libloader.py` | finds the native lib per OS/arch (linux x64/arm64/armhf, macOS, Windows) |
| `toupcamsdk/install_toupcam_libs.py` | copies native libs from a downloaded vendor SDK into `toupcamsdk/lib/` |
| `toupcamsdk/99-toupcam.rules` | udev rules for USB access on Linux |
| `../managers/detectors/ToupCamManager.py` | detector manager (mock fallback: `MockCameraTIS`) |

## Native library resolution order

1. `IMSWITCH_TOUPCAM_LIB` — full path to `libtoupcam.so`/`.dylib`/`toupcam.dll`
2. `TOUPCAM_SDK_DIR` (or `IMSWITCH_TOUPCAM_SDK`) — unpacked vendor SDK folder
3. bundled libs in `toupcamsdk/lib/<platform>/` (populated by the install script)
4. system paths (`/usr/local/lib`, `/usr/lib`, multiarch dirs, homebrew)
5. wrapper default (next to `toupcam.py`, then the system loader search path)

On linux/arm64 the loader picks the `glibc` build (Raspberry Pi OS) and falls
back to `musl` (Alpine) automatically.

## Setup

1. Download the SDK from touptek.com (toupcamsdk.zip) and unpack it.
2. Copy the native libraries into the package (once per checkout):

   ```bash
   python imswitch/imcontrol/model/interfaces/toupcamsdk/install_toupcam_libs.py /path/to/toupcamsdk
   # or for a checkout that will be deployed to a Raspberry Pi as well:
   python .../install_toupcam_libs.py /path/to/toupcamsdk --platforms mac linux/x64 linux/arm64
   ```

   Alternatively skip the copy and set `TOUPCAM_SDK_DIR=/path/to/toupcamsdk`.

3. Linux only — install the udev rules once and replug the camera:

   ```bash
   sudo cp imswitch/imcontrol/model/interfaces/toupcamsdk/99-toupcam.rules /etc/udev/rules.d/
   ```

4. Setup configuration (see `example_toupcam.json`):

   ```json
   "detectors": {
     "WidefieldCamera": {
       "managerName": "ToupCamManager",
       "managerProperties": {
         "cameraListIndex": 0,
         "isRGB": false,
         "binning": 1,
         "supportedBinnings": [1, 2, 3, 4],
         "readSaveTemperature": true,
         "toupcam": {
           "exposure": 100,
           "gain": 100,
           "blacklevel": 0,
           "frame_rate": -1,
           "target_temperature": -30
         }
       },
       "forAcquisition": true
     }
   }
   ```

## Notes

- **Bit depth**: mono cameras run in RAW mode at the highest supported bit
  depth (16-bit container) by default; `pixel_format` = `mono8`/`mono16`
  switches it. RGB models (`isRGB: true`) deliver RGB24.
- **Gain** is in Toupcam native percent: 100 = 1x, 200 = 2x, etc. The manager
  reports the hardware min/max, which the UI uses to bound the input.
- **Binning** is averaged digital binning (`supportedBinnings`, default
  `[1, 2, 3, 4]`). It changes the delivered frame size; the manager reads the
  new size back from the SDK and the viewers are told to re-fit.
- **Trigger**: `Continous` (free run), `Internal trigger` (software trigger,
  used by `snapSync`/deterministic grabs), `External trigger` (hardware input).
- **TEC models** additionally expose `temperature` (read-only),
  `target_temperature` and `fan_speed` parameters. The target is re-applied
  after a reconnect, so the sensor stays at the requested temperature.
- **The stream of a TEC model is never stopped while the camera is open.**
  `Toupcam_Stop()` cuts the TEC drive: on an MTR3CMOS09000KMA (fw
  4.6.7.20221118) the TEC voltage fell from 5.8 V to 0 V within a minute of
  `Stop()`, while `TOUPCAM_OPTION_TEC` still read 1 and the target read back
  correctly. Snaps that start and stop the stream every few seconds took the
  sensor from -30 C to +6 C in two minutes. So the stream is started once, at
  open, and "stopping" (`stop_live` / `suspend_live`, i.e. live view off, the
  end of a snap) *parks* it in software-trigger mode with nothing triggered:
  no exposures, no frames, cooler driven. `start_live` switches back to the
  requested trigger mode; frames that arrive within one exposure of that were
  started before it and are dropped. Through the same snap cycle the parked
  sensor stayed within 1 C. Conversion gain, low-noise mode, low power mode,
  pixel format and ROI still restart the stream (the SDK only picks them up
  between streams), but only when the value actually changes - re-applying the
  same settings before every run costs nothing. `close()` stops it for real.
  Models without a TEC, or without software trigger, start and stop as before.
- **Low power mode** (`low_power`; setup key `"lowPower": true`) is the SDK's
  `TOUPCAM_OPTION_LOW_POWERCONSUMPTION`. **Not tested on a camera yet.** The SDK
  does not say what it switches off. It may be Sony's low dark current mode,
  which powers down readout amplifiers during a long integration; on an IMX571
  it cut the dark current from 0.009 to 0.001 e-/pixel/s at 0 C (arXiv
  2611.34182).
  - ImSwitch leaves the camera's own default unless the setup or a script sets
    it. The SDK has no capability flag for it, so the parameter appears only
    if the camera answers when the option is read at start-up (`lowPower=` in
    the start-up log).
  - A read-back of `true` only says that the SDK took the setting. Whether it
    helps has to be measured: the dark ladder in
    `imnotebook/BIOPHOTON/E2_touptek_ptc_calibration.ipynb` runs with the mode
    off and on.
  - `low_power_expotime` in the camera status is
    `TOUPCAM_OPTION_LOW_POWER_EXPOTIME` as the SDK returns it ("Enable if
    exposure time is greater than the set value", no unit given). ImSwitch only
    reads it: it may decide at which exposures the mode is active.
- **Cooling headroom**: with the sensor powered (stream running) the TEC of the
  MTR3CMOS09000KMA runs at its 6.1 V maximum and levels off around -25 C at
  ~21 C room temperature, so a -30 C target is not held during acquisition. A
  saturated cooler does not regulate - the sensor then follows the room - so
  for a constant temperature choose a target a few degrees warmer than what it
  reaches at full power. `tec_voltage_v` / `tec_voltage_max_v` in the camera
  status (and the stall warning) show when it is at full power.
- **Temperature monitor**: a background thread polls the sensor temperature
  every 5 s for as long as the camera is open (the cooler runs then too, so the
  check cannot wait for an acquisition).
  - **TEC write spacing**: a TEC write (`TOUPCAM_OPTION_TEC`,
    `put_Temperature`) that reaches the camera within a few ms of a sensor
    temperature or TEC-voltage read is lost. The camera acknowledges it, but
    the cooler ends up off, and a lost `TEC=1` even switches off a running
    cooler. On the MTR3CMOS09000KMA (SDK 60.32226) 0 and 20 ms between read
    and write failed every time, 100 ms and more never did. `set_temperature()`
    used to read the sensor right before switching the cooler on, and the
    keep-alive ran right after the monitor's read, so the sensor sat at ambient
    with 0 V on the TEC. All TEC reads and writes now share a lock, and a write
    waits `TEC_WRITE_SETTLE_S` (200 ms) after the last read.
  - **Readback is SDK cache**: `TOUPCAM_OPTION_TEC` and `_TECTARGET` (so
    `tec_on` / `tec_target_c` in the log) never go to the camera; they report
    what was last written, even if the camera dropped it. Whether the cooler is
    really driven shows in `tec_voltage_v` (about 0 V = not driven).
  - **TEC keep-alive**: the target is re-written to the camera every 60 s, as a
    backstop for a write that got lost anyway.
  - **Target range**: `set_temperature()` clamps to the model's own range
    (`TOUPCAM_OPTION_TECTARGET_RANGE`, logged at startup) and warns when it
    has to. An out-of-range target is accepted by the SDK and read back
    unchanged, but the cooler may then not regulate at all - which is exactly
    what a sensor stuck at ambient with `tec_on=1` looks like.
  - **Stall warning**: if the sensor stays more than 5 C above the target for
    5 minutes with the cooler on, one warning says so (and `tec_stalled`
    appears in the camera status), instead of the problem only showing up as
    noisy images days later.
  - **Over-temperature cutoff**: two consecutive readings at or above
    `TEMPERATURE_SHUTDOWN_C` (30 C by default) switch the cooler *and* the
    window heater off - a sensor that hot means the
    heat is not getting out (stalled fan, blocked vents, failing TEC), and the
    cooler's own dissipation then makes it worse. The cooler is re-armed at the
    cached target once the camera falls back 5 C below that cutoff, at most
    3 times;
    after that it stays off until a target temperature is set again, which is
    also the manual override. `tec_over_temperature` in the camera status says
    whether the cutoff is currently tripped.
  - **Log** (`"readSaveTemperature": true`): while the stream runs - acquiring
    or parked, so on a TEC model the whole time the camera is open - the sensor
    temperature, TEC target, state and voltage, fan, heater, exposure, the
    streaming/parked state and the cutoff flag are appended every 5 s to
    `recordings/<YYYY-MM-DD>/toupcam_temperature_log.csv` in the data folder -
    the same folder the day's snaps go to. Off by default.
- **Window heater** is **off** unless the setup asks for it (`"heat": 5`, or
  `true` for the model's maximum level). It fights the cooler, and fogging is
  only a risk at low target temperatures.
- **Reconnect**: on `TOUPCAM_EVENT_DISCONNECTED` (USB drop) a background
  thread reopens the camera, re-applies the cached settings and resumes
  streaming.
- The INDI / INDIGO astronomy stacks ship their own copies of this same
  vendor library; they are NOT needed here — the official SDK libraries are
  sufficient (and preferred, since they match the vendored wrapper version).
