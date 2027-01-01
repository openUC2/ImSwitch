# Telescope: DWARF 3 in ImSwitch

ImSwitch shows the pictures of a DWARFLAB DWARF 3 smart telescope, moves its mount and
sends it to a star or nebula, which the telescope then follows. The
telescope stays on its own WiFi or on yours; ImSwitch on a Raspberry Pi (or any computer) in
the same network talks to it, and you reach ImSwitch from anywhere in your Tailscale network.
The telescope itself does not join the tailnet.

State: the camera manager ran with a real RTSP stream (VLC as the server) through ImSwitch's
live view, including the loss and the return of the stream. The mount control ran against a
WebSocket server that plays the telescope, and its bytes are checked against Dwarfium's own
test value and Google's protobuf library. The Telescope page ran in the browser with the
simulated mount. **Nothing here has run against a telescope yet.** Stacking, taking raw
frames, exposure and gain, and star overlays are not in ImSwitch.

## Parts

| Part | File | What it does |
|---|---|---|
| `RTSPCamManager` | `imswitch/imcontrol/model/managers/detectors/RTSPCamManager.py` | Any network video stream as an ImSwitch camera: live view, snap, recording |
| `telescope.py` | `imswitch/imcontrol/model/telescope.py` | The DWARF's WebSocket protocol (`DwarfMount`) and a simulated mount (`MockMount`) |
| `TelescopeController` | `imswitch/imcontrol/controller/controllers/TelescopeController.py` | The HTTP endpoints |
| Telescope page | `frontend/src/components/TelescopeController.jsx` | The app "Telescope" (App Manager): live picture, jog pad, focus, GoTo |
| Example setup | `imswitch/_data/user_defaults/imcontrol_setups/example_dwarf3_telescope.json` | Tele and wide camera plus the mount |

## Set up

1. Switch the telescope on. Either join its own WiFi (`DWARF3_XXXXXX`; the telescope is
   `192.168.88.1` there) or put it on your WiFi once with the DWARFLAB app (STA mode) and note
   its IP address.
2. Close the DWARFLAB app. The telescope obeys one client at a time.
3. Copy `example_dwarf3_telescope.json` and replace `192.168.88.1` in the three places (two
   `url`, one `host`) when the telescope is on your WiFi.
4. Start ImSwitch with it:

```bash
python -m imswitch --no-ssl --http-port 8001 --config-file /path/to/example_dwarf3_telescope.json
```

Without a telescope set `"driver": "mock"` in the `telescope` block (and remove the keys of
the DWARF: `host`, `port`, `onConnect`) and point a detector's `url` at any video file or
stream.

## The Telescope page

App Manager → Telescope. It shows when the setup has a `telescope` block.

- **Picture**: the tele or the wide camera (MJPEG), with a crosshair for the middle. How
  sharp it is, is the camera's `defaultStreamSettings.subsampling_factor` in the setup
  (2 in the example: every second pixel).
- **Move**: drag the round pad and hold. The mount moves that way, faster the further you
  drag, up to "Fastest", and stops when you let go. "Stop" stops a jog, a focus run and a
  GoTo that is on its way.
- **Focus**: one step, or a run for as long as the button is held.
- **GoTo and follow**: a target from a short list, or right ascension (hours) and
  declination (degrees), and where the telescope stands (longitude, latitude; kept in the
  browser, or `longitude` / `latitude` in the setup). The chip at the top says how far the
  telescope is: autofocus, calibration, goto, tracking. "Stop following" ends it.

## Cameras: `RTSPCamManager`

| Property | Default | Meaning |
|---|---|---|
| `url` | | `rtsp://<ip>:554/ch0/stream0` is the DWARF's tele camera, `ch1/stream0` its wide camera. Also HTTP MJPEG or a file |
| `isRGB` | true | Colour frames; false gives grey ones |
| `width`, `height` | 1920, 1080 | Size reported until the first frame arrives |
| `cameraEffPixelsize` | 1 | µm per pixel; no meaning for a telescope |
| `timeoutS` | 5 | Give up opening or reading after this time |
| `reconnectS` | 2 | Pause before the stream is opened again |

A stream that is not there does not stop ImSwitch: the camera shows a black picture (later
the last frame), opens the stream again every `reconnectS`, and `getCameraHealth` reports it
as stalled while the live view runs. The live view streams either camera
(`startLiveView`, `mjpeg_stream?detectorName=Wide`); `snapNumpyToFastAPI` takes ImSwitch's
current detector, which is the first one of the setup (`Tele`). The stream is
decoded all the time, also when nobody watches, which costs CPU on a Raspberry Pi. Exposure
and gain are the telescope's and cannot be set here yet.

RTSP runs over TCP. For UDP or less delay set `OPENCV_FFMPEG_CAPTURE_OPTIONS` before ImSwitch
starts, e.g. `fflags;nobuffer|flags;low_delay`.

## Mount: the `telescope` block

| Key | Default | Meaning |
|---|---|---|
| `driver` | `dwarf` | `dwarf` or `mock` |
| `host` | | The telescope's IP address |
| `port` | 9900 | Its WebSocket port |
| `holdS` | 1 | A jog or focus run ends this long after the last call that asked for it |
| `angleOffsetDeg`, `mirror` | 0, false | Turn and mirror the jog directions until "up" is up in the picture |
| `longitude`, `latitude` | | Where the telescope stands, degrees, east and north positive: the place a GoTo uses when the call names none |
| `shootingMode` | 2 | `dwarf` only: the mode a GoTo asks for; Dwarfium's value |
| `timeoutS` | 5 | Wait this long for a reply |
| `onConnect` | `[]` | Commands sent after every connect, see below |
| `minorVersion`, `deviceId`, `clientId` | 20, 4, Dwarfium's | The protocol's envelope; change only for other firmware |
| `maxSpeedDegS` | 10 | `mock` only: degrees per second at speed 1 |

A key that is not in this table stops the block from loading (`getTelescopeStatus` says why).

`onConnect` in the example is what Dwarfium sends before it shows a preview:

| Entry | Dwarfium's name | Effect |
|---|---|---|
| module 4, cmd 13004, `{1: true}` | `setMasterLock` | This client takes control. The DWARFLAB app loses it |
| module 14, cmd 16404, `{3: {1: 1}}` | `enterCamera` | Camera mode, RTSP encoding |
| module 1, cmd 10050, `{1: 1}` | `telePreviewQuality` | Starts the tele stream |
| module 2, cmd 12036, `{1: 1}` | `widePreviewQuality` | Starts the wide stream |

## Endpoints (`/imswitch/api/TelescopeController/…`)

Angles are in degrees in the tele camera's picture: 0 is right, 90 is up, counter-clockwise.
Speeds are fractions of the mount's fastest, above 0 and at most 1.

| Endpoint | What it does |
|---|---|
| `getTelescopeStatus()` | `connected`, `error`, `control`, `moving`, `focusing`, `holdS`, `position`, `location`, `sky` (`{phase, state, target}` of a GoTo), `attitude` and `focus` as the telescope reports them. Sends nothing |
| `jogTelescope(angle, speed=0.5)` | Moves at a constant speed. Call it again at least every `holdS` seconds, else the mount stops |
| `nudgeTelescope(angle, speed=0.5)` | One short move, as a tap on the app's arrow keys |
| `focusTelescope(direction, continuous=false)` | One focus step in direction 0 or 1, or a run that ends like a jog |
| `gotoTelescope(ra, dec, name, lon, lat, nearSun=false)` | Turns to right ascension `ra` (hours) and declination `dec` (degrees, J2000) and follows that place. The DWARF's "one-click GoTo": it focuses and calibrates itself first if it has to, which takes minutes and turns the mount all around. Returns when the telescope has taken the order |
| `stopTelescopeGoto()` | Ends a GoTo and the following |
| `stopTelescope()` | Stops jog, focus and a GoTo that is still on its way; the following of a reached target goes on |

Refusals are HTTP errors with `{reason, message}`: 503 `unreachable` or `timeout`, 409
`refused` with the telescope's error number in `code`, 422 for a value out of range.

```python
import requests, time
B = "http://localhost:8001/imswitch/api/TelescopeController"
print(requests.get(f"{B}/getTelescopeStatus").json())
for _ in range(6):                       # three seconds to the right, slowly
    requests.get(f"{B}/jogTelescope", params={"angle": 0, "speed": 0.2}).raise_for_status()
    time.sleep(0.5)
requests.get(f"{B}/stopTelescope")
```

## Limits

- **The Sun.** Nothing here knows where the telescope points. Never jog towards the Sun
  without the telescope's solar filters on its lenses. A GoTo to a place within 20 degrees
  of the Sun is refused unless `nearSun` says the filters are on; the way there is the
  telescope's own choice and is not checked.
- **The clock.** A GoTo needs the telescope's clock to be right. The DWARFLAB app sets it;
  ImSwitch does not.
- **No position.** The telescope does not report where it points over the commands used
  here, so there are no absolute moves and no travel limits. `position` is filled only by the
  simulated mount.
- **A lost connection.** A jog ends when ImSwitch sends the stop. If the network between
  ImSwitch and the telescope fails during a jog, the stop is sent as soon as it is back;
  whether the telescope stops by itself meanwhile is not known. Jog slowly over a weak link.
- **One client.** With the example's `onConnect` ImSwitch asks for control, which the
  DWARFLAB app then loses; an app that holds the telescope refuses ImSwitch (so
  Astrocontroller's README). `control` in the status says who has it.
- **Firmware.** DWARFLAB publishes no description of the protocol. An update of the
  telescope can change it.

## First run with a telescope

These are the things the tests could not show. Check them in this order, at low speed:

1. `getTelescopeStatus`: `connected` true, then `control` true.
2. The live view of `Tele` and `Wide` shows pictures. If not, the `onConnect` commands were
   refused: the ImSwitch log has a line per command.
3. `nudgeTelescope(angle=90, speed=0.2)`: the picture's content moves down (the telescope
   looks up). If it moves another way, set `angleOffsetDeg` and `mirror`.
4. `jogTelescope` once without repeating: the mount stops after `holdS`.
5. `focusTelescope(0)` and `(1)`: note which one is towards infinity.
6. At night, a GoTo to a bright star: `sky` goes through calibration and goto to tracking,
   and the star stays in the middle. Watch `attitude` meanwhile: if the telescope reports
   it, pitch and yaw are its pointing, which the star overlay below can use.

## Where the protocol comes from

The message numbers and fields are those of [Dwarfium](https://github.com/stevejcl/dwarfium)'s
protocol package [dwarfii_api](https://github.com/acocalypso/dwarfii_api)
(`src/current_protocol.ts`), which took them from
[dwarfAlp](https://github.com/acocalypso/dwarfAlp). ImSwitch sends only commands from that
package's list of current ones and writes the few messages by hand
(`telescope.encode`), so it needs no protobuf package. The unit tests compare the bytes with
Dwarfium's test value and with what Google's protobuf library writes.

What ImSwitch took from Dwarfium (MIT): the command numbers and fields, the commands it
sends on connect, the one-click GoTo, and how its joystick reads a drag
(`CameraJoystick.tsx`). Its components themselves are tied to its own state and protocol
package, so the page here is written with ImSwitch's MUI parts. Dwarfium still has what
ImSwitch lacks: object catalogues, stacking sessions, schedules, mosaics, the sky map.

## Star overlays: not built, and how they would be

Names of stars and nebulae over the live picture need to know which piece of sky a frame
shows: its middle, its scale and how it is turned. A GoTo target gives the middle only
roughly, and a mount that turns in azimuth and altitude rotates the picture all night.
The dependable way is to plate-solve a frame (find its stars in a catalogue, e.g. with
`tetra3` or ASTAP on the Pi), which gives all three from the picture itself, and then to
draw the catalogue's objects that lie in the field. That needs a solver, a star catalogue
(new dependencies) and a telescope to test with.
