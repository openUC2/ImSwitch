# LED panel

A 64 x 32 RGB LED panel on the side of a FRAME shows what the microscope does: the running
experiment or Aufgaben job with its steps and progress, the SiLA command that holds the
instrument, the emergency stop and, while nothing runs, an advert (logo, website, running
text, animations of cubes and of a microscope scanning a plate). An Adafruit Matrix Portal S3
drives the panel as CAN node 32; ImSwitch reaches it through the CAN master on USB.

| Part | File |
| --- | --- |
| what the panel shows (no ImSwitch imports) | `imswitch/imcontrol/model/ledpanel.py` |
| REST API; follows experiments, jobs and SiLA | `imswitch/imcontrol/controller/controllers/LedPanelController.py` |
| setup block | `ledPanel` in `imswitch/imcontrol/model/SetupInfo.py` |
| virtual panel (node 32 of the virtual board) | `imswitch/imcontrol/model/managers/rs232/VirtualESP32Manager.py` |
| web app: System > LED panel | `frontend/src/components/LedPanelSettings.jsx`, `frontend/src/backendapi/apiLedPanelController.js` |
| tests | `imswitch/imcontrol/_test/unit/test_ledpanel_presenter.py`, `test_ledpanel_controller.py`, `frontend/src/components/LedPanelSettings.test.js` |
| firmware, protocol, current limit | uc2-esp32 `DOCS/LED_PANEL_DISPLAY.md`, env `UC2_canopen_slave_ledpanel_release` |
| Python without ImSwitch | UC2-REST `ESP32.display.panel(node=32)` (`uc2rest/ledpanel.py`) |
| mechanics | TechnicalDocs-openUC2-FRAME, module `FRAME - 6212 - LED Matrix Sidecar` |

`LedPanelController` is loaded when the setup has a `ledPanel` block, whether or not
`availableWidgets` lists it.

## Try it without hardware

The virtual microscope has a panel: `example_virtual_microscope.json` has a `ledPanel` block,
and its virtual board answers for node 32 like the real panel. Brightness and advert are saved
into the setup file that was loaded, so copy the setup into a scratch folder first (create the
folders before the start; a folder that does not exist is ignored):

```bash
mkdir -p <scratch>/cfg/imcontrol_setups <scratch>/data
cp imswitch/_data/user_defaults/imcontrol_setups/example_virtual_microscope.json <scratch>/cfg/imcontrol_setups/
python -m imswitch --no-ssl --http-port 8001 --config-folder <scratch>/cfg --data-folder <scratch>/data --config-file <scratch>/cfg/imcontrol_setups/example_virtual_microscope.json
```

Then System > LED panel in the web app, or:

```bash
curl -s "http://localhost:8001/imswitch/api/LedPanelController/getLedPanelStatus"
curl -s "http://localhost:8001/imswitch/api/LedPanelController/showLedPanelMessage?title=Hello&status=Demo%20at%203%20pm&holdS=20"
```

## Setup block

```json
"ledPanel": {
    "node": 32,
    "autostart": true,
    "brightness": 255,
    "advert": {
        "text": ["openUC2 FRAME", "Open-source modular microscopy"],
        "url": "openuc2.com",
        "scenes": ["logo", "cubes", "scope", "ticker"]
    }
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | true | false: ImSwitch sends nothing to the panel (the status still answers) |
| `node` | 32 | CAN node of the panel, reached through the master; `null` when the panel board itself is the setup's USB board |
| `autostart` | true | follow what runs from the start; false: the advert until `setLedPanelAuto(true)` |
| `brightness` | 255 | 0-255; the panel's current limit applies at any value |
| `idleS` | 300 | the panel goes back to the advert by itself after this many seconds without a command (ImSwitch stopped); also how long a status line stays |
| `interleaveS` | 0 | alternate status and advert, each this long; 0: status only |
| `flip` | false | turn the picture by 180° (panel mounted the other way up) |
| `lingerS` | 30 | a finished run's result stays this long, then the advert |
| `minIntervalS` | 0.5 | at most one command this often |
| `retryS` | 30 | wait after the panel did not answer (300 s when the setup has no UC2 board) |
| `sources` | all on | what not to follow, e.g. `{"experiment": false}`; names below |
| `advert` | null | `text` (up to 4 lines of 47 characters, shown as running text), `url` (31), `scenes` (`logo`, `cubes`, `scope`, `ticker`, in the order given); null keeps what the panel has |
| `name` | null | under the logo, up to 31 characters; null: the machine's name, as on the status OLED's title line (`$UC2_DEVICE_NAME`, else the host name, which is the Wi-Fi hotspot's name on openUC2 OS); `""`: none. Needs panel firmware that knows `name` (uc2-esp32 `feat/ledpanel-name`); older firmware ignores it |

## What it shows

In "Auto", ImSwitch shows the first of these that is active:

| Source | Shows | Ends |
| --- | --- | --- |
| `alarm` | "E-STOP" in red, from the board's emergency stop | when the stop is released |
| `manual` | a message from the web app or `showLedPanelMessage` | after `holdS`, or `clearLedPanelMessage` |
| `sila` | the SiLA command that holds the microscope, a plate hand-over, "recovery required" | `lingerS` after the command |
| `aufgaben` | the job's name, its top-level steps as a workflow, the running step, progress, questions, the result | `lingerS` after the job |
| `experiment` | the experiment's name, the step ExperimentController announces on the status line, progress, pause, the result | `lingerS` after the experiment |
| `line` | other text on the status line, e.g. a flat-field reference | `idleS`, or when the line is cleared |

Nothing active: the advert, which the panel draws by itself. ImSwitch sends a command only when
something changed, at most every `minIntervalS`, everything again once a minute (a panel that
restarted catches up), and waits `retryS` after the panel did not answer.

`setLedPanelMode` sets a fixed mode instead: `advert`, `status`, `workflow`, `test` (colour
fields and the current estimate, about 10 s, again and again) or `off` (dark); `auto` goes back
to following what runs. In a fixed mode only a message shows; experiments, jobs, SiLA and
the E-stop do not. Neither the mode nor `setLedPanelAuto` is saved: after a restart the
setup's `autostart` decides.

The panel lights the room around the microscope, not the sample. For fluorescence or SMLM in a
dark room set it to `off` or turn the brightness down.

## API

Under `/imswitch/api/LedPanelController/`:

| Endpoint | Does |
| --- | --- |
| `getLedPanelStatus` | what ImSwitch shows: `configured`, `enabled`, `auto`, `node`, `brightness`, `advert`, `name`, `connected` (the last command was answered; null before the first), `lastError`, `source`, `display` (the object it sends), `messageLeftS`. Sends nothing |
| `getLedPanelState` | the panel's own state, read from it: `present`, `mode`, `brightness`, `limited` (the current limit dimmed the last frame), `idleFallback`, `lastRejected`, `updates`; `{}` without an answer |
| `setLedPanelAuto(enabled)` | follow what runs, or show the advert only |
| `setLedPanelMode(mode)` | `auto`, `advert`, `status`, `workflow`, `test`, `off` |
| `showLedPanelMessage(status, title, detail, level, progress, holdS)` | a message above everything but the E-stop: title 31 characters, status and detail 63 (a long status scrolls), level `info`, `run`, `ok`, `warn`, `error`, progress 0-100 (-1: no bar), `holdS` 0: until cleared |
| `clearLedPanelMessage` | removes the message |
| `setLedPanelBrightness(brightness)` | 0-255, on the panel and in the setup file |
| `setLedPanelAdvert` (POST `{text, url, scenes}`) | advert content, on the panel and in the setup file; keys left out stay |
| `sendLedPanelCommand` (POST, a display object) | any object of the firmware protocol, at most 1000 bytes as JSON. While ImSwitch follows what runs its next change replaces it: call `setLedPanelAuto(false)` first |

## How a command reaches the panel

ImSwitch sends `{"task": "/display_act", "node": 32, ...}` to the setup's UC2 board, the CAN
master on USB. The master writes the JSON into the panel's object 0x2A00; `/display_get` reads
its state word 0x2A01. A panel that is not on the bus answers at once with "display node not on
the bus (no answer to 0x2A01)": the status then shows `connected: false` with that error, and
ImSwitch tries again after `retryS`. The protocol, the objects and the current limit are in the
firmware's `DOCS/LED_PANEL_DISPLAY.md`.
