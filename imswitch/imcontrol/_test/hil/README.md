# Hardware-in-the-loop (HIL) tests

Tests of a running ImSwitch on a real microscope, through its HTTP API only.
They sit next to `../unit/` (no server) and `../api/` (headless server), but never import ImSwitch: they need only `pytest`, `requests`, `pillow`, `numpy`, `reportlab` and `pypdf`.

**They move the stage and switch light.**
Each test file says at the top of its docstring what it checks and what it does to the rig.

| Test | Checks | Hardware |
|---|---|---|
| `board_link` | ImSwitch talks to the UC2 board, and the board runs the master firmware | reads |
| `firmware_server` | the firmware server has firmware files, and each board runs the server's version | reads |
| `camera_capture` | each camera takes a picture as large as its sensor | reads |
| `motor_axis_move` | each axis moves 10 µm and back, and ImSwitch reports the position it moved to | **moves** (10 µm) |
| `motor_state` | the board says where each axis is and which one moves, 500 times at rest and while X moves | **moves** (X, up to 15 mm) |
| `motor_stop` | a Stop ends a move of X whenever it comes, and the move says so; 200 times | **moves** (X, up to 2 mm) |
| `stage_scan` | a second scan is refused and the first ends where it was planned to; a Stop ends a scan | **moves** (X and Y, less than 1 mm) |
| `motor_ends` | a move to where X is, a Stop at rest, and moves into and off the end switch of X | **moves** (homes X, into its end switch) |
| `stage_homing` | "Safe Global Homing" (`startFrameHoming`) homes Z, X and Y and reports each as done | **moves** (to the end stops, then to the transport position) |
| `z_limit` | with each lens in the beam Z goes up to the Z limit in 50 µm steps and no further, and the refusal names the lens that sets the limit | **moves** (turret, Z past the focus), only with `--sample-out` |
| `lens_change` | an objective change close to the sample: the turret turns with Z back, and Z comes up again only as far as it may | **moves** (turret, Z past the focus), only with `--sample-out` |
| `lightsource` | each laser and LED switches on and off; every camera sees each LED go on and off | **light** |
| `ledmatrix` | every camera sees the LED matrix go on and off | **light** |
| `performance_mode` | a scan that the board does alone, triggering the camera through the computer or by cable: a picture for every trigger, each of the field its name says | **moves** (X and Y, less than 1 mm), **light** |
| `focus_map` | a slide scanned with each lens over a focus map: every picture is taken at the height measured there, and the Z limit follows the slide | **moves** (turret, X and Y over 3 mm, Z around the focus), **light**, only with `--sample-in` |
| `frame_calibration` | the FRAME calibration runs from start to end; needs the calibration target in the holder | **moves** (homes, turret), **light**, **writes the setup** (backup: `setup_before_frame_calibration.json`) |

Hardware a setup does not have skips its tests.
Hardware that is there but does not work fails.
A camera of the setup that ImSwitch serves as a mock fails `camera_capture`: the real one did not start.

They run in the order of the table: the boards, the cameras, the motors, the lights, a scan with all of them, then the calibration.
The homing ends at the transport position, and the light tests run there.
The order is the list `ORDER` in `conftest.py`.

A light test has one case per light, not one per camera.
It passes only when every camera of the setup sees the light go on and go off again.
A camera that ImSwitch serves as a mock, that cannot report its status or that cannot give frames is left out and named in the report.

Some tests do not start after a failure; they are skipped and say which test failed.
The table is `NEEDS` in `conftest.py`:

- `motor_state`, `motor_stop`, `stage_scan`, `motor_ends` and `stage_homing` need `motor_axis_move`.
- `z_limit` and `lens_change` need `motor_axis_move` and `stage_homing`, and `lens_change` needs `z_limit`.
- `performance_mode` needs `camera_capture`, `motor_axis_move`, `stage_scan` and `lightsource`.
- `focus_map` needs `camera_capture`, `motor_axis_move`, `z_limit`, `lens_change` and `lightsource`.
- `frame_calibration` needs `board_link`, `camera_capture`, `motor_axis_move`, `stage_homing`, `z_limit`, `lens_change` and the two light tests.
  It does not need `firmware_server`: a board on another firmware version fails that test, but can still be calibrated.
  Only `--sync-firmware` stops every test, when the flashing fails.

`z_limit` and `lens_change` bring a lens past its focus, close to where a sample would be.
They are skipped unless you say that nothing is in the sample holder (`--sample-out`).
`focus_map` is the other way round: it needs a slide that is in focus at the stored foci (`--sample-in`).
The calibration needs its target in the holder, so run them on their own.

`motor_axis_move` compares positions, which are the firmware's step count.
`motor_state`, `motor_stop`, `stage_scan` and `motor_ends` test the board's motion commands with X and Y of an ESP32 stage.
`motor_ends` sends X into its end switch by the board's own commands, past the travel range that ImSwitch keeps.
`performance_mode` can tell whether a picture shows its field only with a sample in the light; without one it checks the numbers and the names, and says so in a note.
`stage_homing` presses the same button as the FRAME settings page and checks the same per-axis "done".
"Done" means that the board found the end switch of the axis and stands at 0; an axis without a switch has made its homing steps.
The turret (A) is homed by the calibration.
The calibration homes again and checks every axis, reads the position back after every move, follows X and Y in the observation camera, focuses with Z and switches the objective.
A step the calibration skips (e.g. the second objective on a rig with one) is listed in the test's output as not tested.

## Run

```bash
python -m imswitch.imcontrol._test.hil REPORT_DIR [TEST ...] [--sync-firmware] [--sample-out | --sample-in]
```

```bash
python -m imswitch.imcontrol._test.hil out                            # everything
python -m imswitch.imcontrol._test.hil out board_link camera_capture  # only these tests
python -m imswitch.imcontrol._test.hil out --sync-firmware            # FLASHES every board first
python -m imswitch.imcontrol._test.hil out z_limit lens_change --sample-out  # nothing in the holder
python -m imswitch.imcontrol._test.hil out focus_map --sample-in      # a slide in the holder
```

`TEST` is the name from the table: `board_link` runs `test_board_link.py`.

It waits until ImSwitch answers and its setup is readable.
A camera that does not start is a problem in the report; the tests run anyway.
`REPORT_DIR` receives:

| File | Holds |
|---|---|
| `hil-report.pdf` | the report to read: what was tested, one line per test, then every test with what failed, its notes, its cases and its photos, then the PDFs the tests appended (the calibration's own report) |
| `summary.md` | the setup, the counts, a table with one row per test file, one line per failure and the notes of the tests, for the CI run's page |
| `setup_before_frame_calibration.json` | the setup as it was before the calibration; only when the calibration ran |
| `frame_calibration.pdf` | the calibration's own report, also appended to `hil-report.pdf`; only when the calibration ran |

Both reports name the setup file the rig ran with.
A test finds the folder in the environment variable `HIL_REPORT_DIR`.
Use a new folder for every run: the two reports are replaced, but a file a test saved there in an older run stays.

While the tests run, the log shows one line per test with the number of tests done (`[12/31]`).
The calibration takes minutes and prints a line when each of its steps starts and ends (`calibration  4/10  First objective: ...`).

Exit code: `0` all passed, `1` a test failed, `2` the tests could not run (not ready, firmware sync failed, unknown test, everything skipped, the PDF could not be written).

The test rig (os-rpi, `.github/hil/`) runs exactly this command inside the ImSwitch container.
That one line is all the two repositories share, so the tests always belong to the ImSwitch version under test.

From a laptop against a rig, without ImSwitch installed:

```bash
IMSWITCH_URL=http://<pi>/imswitch python imswitch/imcontrol/_test/hil out board_link
```

While writing a test, plain pytest works too and shows more:

```bash
cd imswitch/imcontrol/_test/hil
IMSWITCH_URL=http://<pi>/imswitch pytest test_camera_capture.py -s
```

## Files

Every `test_*.py` is one test and stands on its own: its settings are at its top, its helper functions below them.
No test imports another one.
Deleting a test is deleting its file.

What the tests share has nothing to do with what they check:

| File | Holds |
|---|---|
| `hil_client.py` | HTTP (`get_json`, `post_json`, `wait_until`), `setup()`, `parametrize_from_rig` |
| `hil_report.py` | `attach(label, image)`, `note(text)`, `append_pdf(title, data)`, the results of the run, `summary.md` |
| `hil_pdf.py` | `hil-report.pdf` |
| `conftest.py` | the order of the tests (`ORDER`); which test needs which (`NEEDS`); `live`; marks the tests `hardware`; skips everything when ImSwitch is not reachable |
| `__main__.py` | the command above |
| `firmware_sync.py` | `--sync-firmware` |

## Which hardware a test uses

There is no list of the rig's hardware here.
The tests read it from the setup file ImSwitch runs with: `ImSwitchConfig/imcontrol_setups/<name>.json`, where `<name>` is the `setupFileName` in `ImSwitchConfig/config/imcontrol_options.json`.
`client.setup_file()` returns the name, `client.setup()` the content as a dict.
ImSwitch parses the file before it answers, so a field the file leaves out comes back with ImSwitch's default (e.g. `"forAcquisition": false`).

| Setup | Used for |
|---|---|
| `detectors`, `forAcquisition` | the cameras; `true` is an acquisition detector, `false` the observation camera |
| `lasers`, `valueRangeMax` | the lasers and LEDs, and the value they are switched on with |
| `LEDMatrixs` | whether there is an LED matrix |
| `positioners`, `axes` | the stage axes |
| `objective` | whether there is an objective turret |

So a rig with other hardware needs another setup file in ImSwitch, not other tests.

## Writing a test

Copy the test that is closest to the new one, rename it `test_<name>.py`, and change it.
It runs with the others from then on, after the tests listed in `ORDER` (`conftest.py`); add its name there to give it another place.
A test file has:

1. a docstring: first a paragraph saying in plain words what it checks, then what it does to the rig (MOVES REAL HARDWARE, SWITCHES LIGHT, Only reads) and anything else worth knowing;
2. its settings, as constants;
3. its helper functions and fixtures;
4. the tests, whose steps read top to bottom.

- Call ImSwitch with `client.get_json("/Controller/method", {"param": value})`.
- Take what the rig has from `client.setup()`, and thresholds, distances and timeouts from the constants at the top of the file.
- Add to the test's part of the report with `attach("label", image)` for a photo and `hil_report.note("...")` for a line of text.
  `hil_report.append_pdf("title", data)` puts a whole PDF behind the pages of the tests.
  The report code knows no test by name.
- The first paragraph of the docstring is what the report shows under "What it checks" (`hil_report.py`).
  Write it as you would say it to a colleague.
- A test that runs for minutes takes the fixture `live` and prints its progress with `live("step 4/10 ...")`; a plain `print` only shows when the test fails.
- Whatever a test switches on or moves, it puts back, also when it fails (`try/finally`, or a fixture with `yield`).
- Code that a second test needs is copied, not shared: a test must stay readable and removable by itself.

## The calibration in the report

The test waits until the calibration's thread has ended, then fetches its PDF with `getFrameCalibrationReportPdf` and checks the run's `startedAt` before and after, so the report of another run is never taken.
The PDF is appended to `hil-report.pdf` as ImSwitch wrote it (`hil_report.append_pdf`).
It is also saved on its own as `frame_calibration.pdf` in the report folder, so it is there even when `hil-report.pdf` could not be written.
When it cannot be fetched, the `frame_calibration` part of the report shows that as an error.

The fixtures of `test_frame_calibration.py` put the rig back, each on its own: the calibration is stopped, the light goes off (the calibration leaves it on), the settings go back, and then the report is collected.

The calibration's result stays in the instrument's setup, also after os-rpi has restored the deployment.
A calibration that fails may have written a part of it; `setup_before_frame_calibration.json` is there to go back by hand.
Nothing is rolled back automatically.

os-rpi passes three environment variables that the report shows: `HIL_TARGET` (the image or pallet under test), `HIL_IMAGES` (every image of the pallet under test, one per line) and `HIL_RUN_URL` (the Actions run).
A run from a laptop has none of them.
