# Hand-over to the Mac: protocol 3 on the hardware (2026-12-29)

How to get the new motion stack onto a Mac, put its firmware on the boards, and test it at the
microscope. For the person at the microscope, or a Claude Code session on the Mac working with them.

What was built and why: `HANDOVER_PI_MOTION_STACK.md`. Every message between computer and board:
`DOCS/SERIAL_PROTOCOL.md` in uc2-esp32.

| Repository | Branch | At least | Pull request |
|---|---|---|---|
| openUC2/ImSwitch | `feat/protocol-3` | `2c4deeb8` | #350 |
| openUC2/UC2-REST | `feat/protocol-3` | `d0e0b1a` | #160 |
| youseetoo/uc2-esp32 | `feat/protocol-3` | `7a2b3b78` | #142 |

The three belong together. None of them works with the old version of another, and that is on purpose:
the program says so instead of moving a motor by a guess.

**At the microscope** the rules of `AGENTS.md`, section 0, hold. Ask the person there before homing, a Z
move of more than a few µm, a lens change, a laser or LED, and before flashing. A refused move is an answer:
never switch a limit off to get past it. One program at a time uses the serial port.

## 1. Get the branches

The Mac may still have uncommitted work on `feat/slide-scanner`, so look first. The three folders lie side
by side in what follows.

```bash
cd ImSwitch && git status                  # commit or stash what is there, then:
git fetch && git switch feat/protocol-3 && git pull --ff-only

cd ../UC2-REST && git status
git fetch && git switch feat/protocol-3 && git pull --ff-only

cd ../uc2-esp32 && git status
git fetch && git switch feat/protocol-3 && git pull --ff-only && git submodule update --init --recursive
```

## 2. Install

```bash
cd ../ImSwitch
uv sync --frozen --extra dev                # dev = pytest, for the tests of section 6
.venv/bin/python -c "from uc2rest.protocol import PROTOCOL; print(PROTOCOL)"        # has to say 3

npm --prefix ./frontend install
npm --prefix ./frontend run build           # the web app is not in git
```

UC2-REST 0.3 is not on PyPI yet, so `uv sync` takes it from its branch, at the commit in `uv.lock`. To change
UC2-REST yourself, put your folder in its place with `uv pip install --no-deps -e ../UC2-REST`; the next
`uv sync` or `uv run` undoes that.

With the Hik camera on Apple Silicon, use the Intel environment of the README instead, and `.venv-x86` for
`.venv` in everything below:

```bash
UV_PROJECT_ENVIRONMENT=.venv-x86 uv sync --frozen --extra dev --python cpython-3.13-macos-x86_64
```

## 3. Put the firmware on the boards

GitHub has built the images of every board, so the Mac needs no toolchain. Choose one of three ways.

| Hardware | What it needs |
|---|---|
| The FRAME on the Pi (berry-muscle) | All nine boards have protocol 3 since 2026-12-29. For the gamepad lock and the pause of a scan, the main board needs the newer image; for the test `firmware_server` all boards need the same one |
| Any other microscope | All boards. The main board takes 15 s over USB, every other one about 50 s over the CAN bus |
| A board on the bench | One image, see section 4 |

**ImSwitch does it.** Start a server with the images:

```bash
docker run --rm -p 8090:80 ghcr.io/youseetoo/firmware-image-server:pr-142
```

Name it in the setup file, and start ImSwitch (section 5):

```json
"uc2Config": { "firmwareServerUrl": "http://localhost:8090/firmware" }
```

Boards that cannot talk to this ImSwitch are updated by themselves 20 s after the start, and a window shows
how far it is. Boards that are only older are updated with the gear at the top right, **System &
connection**, **Board & firmware**, **Update firmware…**

**A script does it**, with ImSwitch closed:

```bash
cd ../uc2-esp32
gh run download 52557607135 -R youseetoo/uc2-esp32 -p 'firmware-images-*' -D build/github
../ImSwitch/.venv/bin/python tools/flash_frame.py build/github/firmware-images-*
```

If more than one USB port is there, add `--port /dev/cu.usbserial-0001` or whatever its name is. `--nodes`
without a number flashes the main board alone; the script then ends by listing the boards that still have
another version, which is right in this case. It cannot see on a Mac whether another program uses the port.

**Your own build** needs PlatformIO 6.2.0 and ccache: `tools/build_frame_images.sh`, then the same script with
`build/fw-images` as the folder.

Never interrupt the main board while it is written: it has no second copy, and only another USB flash helps
then. Do not use the images with `_merged` in their name on a FRAME: they wipe the number that a board has on
the bus.

## 4. Test a board without ImSwitch

This needs a board on USB and its power supply, no microscope. It works for the HAT, the UC2 v4, and the v4
with the CAN bus, and finds out by itself which one is there.

```bash
cd ../UC2-REST
../ImSwitch/.venv/bin/python -m unittest -v uc2rest.boardtest
```

It turns every motor by 32 steps and back (10 µm on a FRAME), switches the LEDs on for half a second, and
restarts the board. Lasers stay off and nothing is homed. On a FRAME, take the sample out first.

To flash a v4 and test it in one go:

```bash
G=../uc2-esp32/build/github
UC2_FLASH=$G/firmware-images-UC2_4/esp32_UC2_4.bin ../ImSwitch/.venv/bin/python -m unittest -v uc2rest.boardtest
UC2_FLASH=$G/firmware-images-UC2_canopen_master/esp32_UC2_canopen_standalone_v4_release.bin ../ImSwitch/.venv/bin/python -m unittest -v uc2rest.boardtest
```

The first is the v4 without the CAN bus, the second the one with it. On the bench, `UC2_STEPS=3200` makes the
motors turn once, so that one sees them. `UC2_HOME=XY` homes these axes, `UC2_LASER=50` switches the lasers
on. All settings are described at the top of `uc2rest/boardtest.py`.

**This test has never run on a board**, only on the real firmware in a simulator, where its 22 tests pass or
are skipped for want of the part. The first run on each of the three boards is worth more than any other.

## 5. Start ImSwitch

```bash
cd ../ImSwitch
.venv/bin/python main.py          # then http://localhost:8001/imswitch/ui/index.html
```

`"serialport": "auto"` in the setup file finds the board. A name that this computer does not have counts as
"auto", so an old setup starts, too. If no board answers, the page offers **Search all ports**.

**ImSwitch moves the microscope at its start** when the motor boards have restarted since (power, flashing): it
homes Z, then the turret, and turns the turret to the first lens. Take the sample out before the first start.

For the FRAME of the Pi, take its setup file from the Pi. The calibrated values are in the working copy there
and not on the branch:

```bash
scp pi@ADDRESS:ImSwitch/imswitch/_data/user_defaults/imcontrol_setups/FRAME-berry-muscle.json ~/ImSwitchConfig/imcontrol_setups/
```

The path of its observation camera (`cameraDevicePath`) only counts on Linux. A Mac opens the camera with the
number `cameraListIndex`: if the picture shows you instead of the slides, it is the camera of the Mac, so try
the next number.

The first start writes the lenses of a setup file in a new form (`objective.slots`) and keeps the old file beside
it, with `.before-objective-records` at the end of its name.

## 6. Test at the microscope

ImSwitch runs in one terminal, the tests in another. Each run writes a folder with `hil-report.pdf` and
`summary.md`. What every test does to the microscope is in `imswitch/imcontrol/_test/hil/README.md`.

```bash
.venv/bin/python -m imswitch.imcontrol._test.hil out/1 board_link firmware_server camera_capture motor_axis_move
```

Go down this list, and stop at the first failure:

| Step | Tests | What moves | Before it |
|---|---|---|---|
| 1 | `board_link firmware_server camera_capture motor_axis_move` | every axis 10 µm and back | nothing |
| 2 | `stage_homing` | Z, X and Y to their end switches, then to the transport position | sample out |
| 3 | `motor_state motor_stop stage_scan motor_ends` | X up to 15 mm, 200 times up to 2 mm, a small scan in X and Y, X into its end switch | step 2 |
| 4 | `z_limit lens_change --sample-out` | the turret, and Z past the focus of both lenses | sample out, both lenses in |
| 5 | `lightsource ledmatrix` | nothing; every light goes on and off | eyes away from the lasers |
| 6 | `performance_mode` | X and Y less than 1 mm, with light | step 3 and 5 |
| 7 | `frame_calibration` | everything; it writes the setup file | the calibration slides in the holder |
| 8 | `focus_map --sample-in` | the turret, X and Y over 3 mm, Z around the focus, with light | a slide that is in focus at the stored positions |

On the FRAME of the Pi only step 1 has run with protocol 3: 15 of 15 passed. By hand, all axes were homed and
moved there and the lens was changed six times, and every move ended where it should. Steps 2 to 6 and 8
passed with simulated boards, so without real motors and light. Step 7 has not run with protocol 3 at all.

By hand, because no test covers it:

1. Take the gamepad and move X while a scan runs. Nothing may happen, and after the scan it moves again.
2. Start a scan in performance mode, press Pause, wait, and continue. Every picture has to be there.
3. Pull the USB cable and put it back. The page has to show the board as disconnected, and **Reconnect UC2 Board**
   on the tab **Board & firmware** has to bring it back with its positions.
4. Switch the power of the motors off and on again. ImSwitch has to refuse to bring the lens closer to the sample
   until Z is homed.
5. Change the lens to one that was never lit. The light has to stay on.

## 7. What to write down

For every step: passed or not, the numbers in `summary.md`, and the text of the failing step. With a failure
keep the folder of the run, and the log of ImSwitch in `~/ImSwitchConfig/logs`. `"debug": true` in the
`managerProperties` of the ESP32 in the setup file writes every line to and from the board into that log.
The table "Open" in `HANDOVER_PI_MOTION_STACK.md`, section 7, is where the results go.

## 8. Back to the old state

Old ImSwitch, old UC2-REST and old firmware belong together, too:

```bash
git switch feat/slide-scanner && uv sync --frozen        # brings UC2-REST 0.2 back
npm --prefix ./frontend run build
```

Give a setup file its old form back: the copy that ends with `.before-objective-records`. The old firmware is in
the releases of youseetoo/uc2-esp32 (the newest is `v2026.01.19-4`, as long as protocol 3 is not released) and in
the web flasher, https://youseetoo.github.io. Write it to the main board first, over USB; the old ImSwitch then
updates the others over the CAN bus.

## 9. When something does not work

| What you see | Why | What to do |
|---|---|---|
| `ImportError` from `uc2rest` at the start | the old UC2-REST is installed | the first `uv sync` of section 2, on the branch `feat/protocol-3` |
| "Its firmware does not fit this ImSwitch" | a board with the old firmware | wait for the automatic update, or section 3 |
| The update says that the images do not fit | the firmware source is an old release | `firmwareServerUrl` as in section 3 |
| No board is found, but its port exists | another program has the port open, or the power of the board is off | close serial monitors and a second ImSwitch, `lsof /dev/cu.usbserial*` names them |
| A move is refused with `limit` | the axis is at the end of its travel, or Z at the limit of a lens | move the other way; the page **Objective Controller** says which lens sets the limit |
| A move is refused with `busy` | a scan or a homing runs | wait, or press Stop |
| An answer says `unreachable` | the board of this axis or light is silent | its cable and power; **Check firmware versions** lists who answers |
| The web app asks for things that do not exist | it is an old build | build it again, reload the page with Shift |
