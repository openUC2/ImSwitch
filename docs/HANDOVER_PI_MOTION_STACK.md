# Hand-over: one simpler motion stack for the FRAME (2026-12-28)

For a Claude Code session on the FRAME's Raspberry Pi, with the microscope attached. It works in
three repositories:

| Repository | What it is | State read on the Mac |
|---|---|---|
| ImSwitch (`openUC2/ImSwitch`) | microscope server and web app | `feat/slide-scanner` at `261a584f`, plus uncommitted work (section 3) |
| UC2-REST (`openUC2/UC2-REST`) | Python library that talks to the board over USB serial | `origin/master` at `9e8b270`, tag `v0.2.0.55` |
| uc2-esp32 (`youseetoo/uc2-esp32`) | firmware of the master and of every CAN board | `origin/main` at `4db90be7` |

Everything below was read from code on a Mac. **Nothing was run on hardware**, and no firmware was
built. Line numbers are of the commits above.

Read first, in this order:

1. `AGENTS.md` of ImSwitch, section 0 (hard rules).
2. `.claude/skills/uc2-esp32-firmware/SKILL.md` of the firmware repository, with
   `references/build-flash-test.md` and `references/canopen.md`.
3. `docs/LIMITS_AND_OBJECTIVE_MODEL.md` (the limits and the objective records, decided).
4. `imswitch/imcontrol/_test/hil/README.md` (the tests that run on the rig).

## 1. Goal

The user's direction, in their order of weight:

- Make the firmware and the serial stack **simpler**, and the tracking of position and arrival
  **robust**. No compatibility layer: firmware, UC2-REST and ImSwitch change together. UC2-REST must
  notice at connect that a board does not fit and say that it has to be reflashed.
- Replace the old handshake. The identity string `UC2_Feather` is obsolete.
- Remove code that does the same thing in two places, in all three repositories.
- Build the limits and objective model of `docs/LIMITS_AND_OBJECTIVE_MODEL.md`.
- Find out whether the performance mode of the multidimensional acquisition works on this FRAME, and
  make it work.
- Bring the pages of the web app that deal with limits and objectives together.
- Test everything end to end on the FRAME.

Not now:

- The PS game controller, and with it travel limits on the motor boards. Section 9 holds the rules
  for when that comes.
- A sensor that measures the allowed volume. The model leaves one place for it
  (`LIMITS_AND_OBJECTIVE_MODEL.md`, 4.2).

## 2. Rules

- **Hardware.** `AGENTS.md` section 0 holds. Ask the operator before homing, before any Z move of more
  than a few µm, before a lens change, before switching a laser or LED on, and before flashing. A
  refused move (409) is the answer; never switch a limit off to get past it. One owner of the serial
  port: stop ImSwitch before a script talks to the board.
- **Each repository has its own rules.** In uc2-esp32: no `Co-Authored-By` and no agent attribution
  in commits, stage files by name, the repository is public. In ImSwitch: as its `AGENTS.md` says.
- **Branches.** Work on a branch in each repository, with the same name in all three, for example
  `feat/protocol-3`. **Never push to `master` of UC2-REST:** every push there is published to PyPI at
  once (`.github/workflows/release-on-push.yml`), and ImSwitch's `uc2-rest>=` would take it.
- Commit and push only when the user asks.
- Smallest diffs, reuse what exists, delete rather than add. Keep the tests that run without hardware
  passing, and add one for every fix.
- Report with numbers, the message of the failing step, and what was checked on hardware and what
  was not.

## 3. What is where

On the Mac, uncommitted in ImSwitch on `feat/slide-scanner` (the user commits and pushes; check with
`git log --oneline -3` and `git status` on the Pi):

- fixes of unit tests (frontend and two backend tests);
- the live view: detail windows up to the sensor size, a stream settings button on the image;
- `docs/LIMITS_AND_OBJECTIVE_MODEL.md`, `docs/limits_model_reference.py` (since then
  `imswitch/imcontrol/model/stage_limits.py`), this document.

UC2-REST and uc2-esp32 were only read. The checkouts on the Mac are old; take both fresh from GitHub
(`git clone --recursive` for the firmware: `main/cJSON` is a submodule).

## 4. First: what is on this rig

Nothing in this section moves or flashes anything. Write the answers into the table and keep it in
this file: every later step refers to it. Read on the Pi on 2026-12-28, before any change; what the
boards run since then is in section 7, "State".

| Fact | How to read it | Value |
|---|---|---|
| Pi model, OS, free disk and RAM | `cat /proc/device-tree/model`, `uname -m`, `df -h`, `free -h` | Raspberry Pi 5 Model B Rev 1.1, aarch64, Debian with kernel 6.12.47; 31 GB of 117 GB free; 8 GB RAM, about 4.5 GB available. One heavy job at a time: parallel builds stopped the Pi for an hour on 2026-12-26 |
| How ImSwitch runs (container of the openUC2 OS, or a checkout) and how it is restarted | `docker ps`, `systemctl`, `ps aux` | From the checkout: `.venv/bin/python main2.py`, stopped and started by hand. The container of the openUC2 OS (`imswitch-server-1`, `ghcr.io/openuc2/imswitch:26.1.0-beta.0`) is stopped |
| ImSwitch commit that runs, and where its checkout is | `git log -1` there | `/home/pi/ImSwitch`, `feat/slide-scanner` at `f2913dea` |
| UC2-REST that ImSwitch imports (version, or an editable checkout) | `python -c "import uc2rest, sys; print(uc2rest.__file__)"` in ImSwitch's environment | 0.2.0.55 from PyPI, in `/home/pi/ImSwitch/.venv` (Python 3.13) |
| Setup file in use | `UC2ConfigController/getCurrentSetupFilename` | `FRAME-berry-muscle.json` in `imswitch/_data/user_defaults/imcontrol_setups/` |
| Serial port of the master | `UC2ConfigController/listSerialPorts` | `/dev/ttyUSB0` (CP2102, 921600 baud). The setup names `/dev/cu.usbserial-0001`, a port of a Mac: today only the scan of all ports finds the board |
| Firmware version and image of the master and of every CAN node | `UC2ConfigController/checkFirmwareUpdates` | master `v2026.1.0-beta.0-17-g4809683-t20261220145005-dirty`; nodes 10 to 13 and 30 `v2026.0.0-beta.5` (2026-11-26); node 60 `v2026.0.0-beta.5-5-g20207d6-t20261130143844`. Images `esp32_UC2_canopen_*_release.bin` of their role; node 10 runs the motor image without an axis. **No motor board has the position fix of 2026-12-19 (`bc6d881e`)** |
| CAN nodes present (expected: 10, 11, 12, 13 motors; 20 laser; 30 LED; 31 strip; 32 panel; 60 GPIO) | the same answer | 10, 11, 12, 13, 30, 60. Not there: 20, 31, 32 |
| `stageOffsetPositionZ` of the setup (the model assumes 0) | `UC2ConfigController/readSetupFile` | 0 (X 715.1, Y 6865.7, A 0) |
| `backlash<axis>` of the setup (section 6.6) | the same | 0 on X, Y, Z and A, so the open question of 6.6 does not arise. The calibration measured 5.3 µm on X and 2.8 µm on Y and does not apply them (`applyBacklash` is false) |
| Is the camera's trigger input wired to GPIO27 of the master? | look, or ask the operator | No, tried on 2026-12-30: 80 pulses of the master, no change on any input of the camera, no picture. Trigger by the computer: 10 of 10 |
| Firmware server in use (`uc2Config.firmwareServerUrl`, or a release) | `UC2ConfigController/getOTAFirmwareServer` | `firmware-image-server` of the openUC2 OS on this Pi (`http://localhost/firmware/`), version `v2026.1.0-beta.0`; `uc2Config` of the setup is empty |

If the Z offset is not 0, stop and ask the user before work package 4.

Then the baseline, before any change, so that later failures can be told from old ones:

```bash
python -m imswitch.imcontrol._test.hil out-baseline board_link firmware_server camera_capture motor_axis_move
```

`motor_axis_move` moves each axis by 10 µm: ask first. Keep `out-baseline/summary.md`.

## 5. Building and flashing firmware

### 5.1 What exists already

| Piece | Where | Does |
|---|---|---|
| CI build of every FRAME image | `uc2-esp32/.github/workflows/build-frame.yaml` | builds all `UC2_canopen_*_release` environments, the motor one once per axis; writes `version.json` with size and sha256 per image; publishes the container `firmware-image-server` (also for arm64) |
| Firmware update in ImSwitch | `imswitch/imcontrol/model/canbus/`, `docs/FIRMWARE_VERSIONING.md` | `checkFirmwareUpdates`, `startFirmwareUpdate`: checks each download against `version.json`, sends it over CAN (up to 3 attempts), counts a board as done only when it reports the new version; the master last, over USB |
| Sync before the rig tests | `python -m imswitch.imcontrol._test.hil out --sync-firmware` | brings every board to the server's version through the update above |
| OTA through the master without ImSwitch | `uc2-esp32/tools/ota/canopen_ota_serial.py` | one node, one image |

So flashing is solved as long as the three parts speak the same protocol. Two things are missing: a
build on the Pi, and a way to flash when the protocol changes.

Images and what they are for:

| Board | Build environment | Image |
|---|---|---|
| Master (classic ESP32, node 1) | `UC2_canopen_master_release` | `esp32_UC2_canopen_master_release.bin` |
| Motor boards (XIAO ESP32-S3; A, X, Y, Z = nodes 10 to 13) | `UC2_canopen_slave_motor_release`, built four times with `PLATFORMIO_BUILD_FLAGS="-DCAN_AXIS_ID=CAN_ID_MOT_<A\|X\|Y\|Z>"` | `esp32_UC2_canopen_slave_motor_release_mot<A\|X\|Y\|Z>.bin` |
| Laser (20), LED (30) | `UC2_canopen_slave_laser_release`, `UC2_canopen_slave_led_release` | `esp32_<environment>.bin` |
| LED strip (31), LED panel (32), GPIO (60) | `UC2_canopen_slave_gpio_led_release`, `UC2_canopen_slave_ledpanel_release`, `UC2_canopen_slave_gpio_release` | `esp32_<environment>.bin` |

Which image a node runs is in its scan answer (`fwImage`). Do not guess: a second motor environment
exists (`UC2_canopen_slave_accelmotor_release`), and a wrong image on a board needs a USB cable to
undo (5.4).

### 5.2 A build on the Pi

**It works** (2026-12-28): `tools/build_frame_images.sh` builds all images on the Pi, in about 7 minutes once
the toolchains are there. How to set it up is in `references/build-flash-test.md` of the firmware
repository. Below is the plan it came from.

```bash
sudo apt install -y ccache git python3-venv
python3 -m venv ~/pio && ~/pio/bin/pip install "platformio==6.1.*" "esptool==4.*"
git clone --recursive https://github.com/youseetoo/uc2-esp32 && cd uc2-esp32
~/pio/bin/pio run -e UC2_canopen_master_release
```

- Write the exact versions of PlatformIO and esptool that worked into the build script; the `*` above
  is only for the first try.
- `ccache` has to be on the PATH: most environments name it as compiler launcher, and the build fails
  at the first file without it.
- The platform versions are pinned in `platformio.ini` on purpose (`platform-espressif32` v6.3.2 for
  the master, `espressif32@6.9.0` for the XIAO boards). Keep them.
- Not pinned today, so two builds of one commit can differ: `pip install platformio esptool` in CI,
  two libraries taken from the head of a git repository (`Adafruit_NeoPixel`, `youseetoo/AccelStepper`),
  and several `^` version ranges. **Pin them** (exact versions, git libraries by commit), in
  `platformio.ini` and in the workflow. That is part of work package 1.
- Build one environment at a time in one checkout: a script copies that environment's `PinConfig.h`
  to `main/PinConfig.h` before each build.

**One build script for CI and the Pi.** Today the steps that turn a build into the published images
are shell lines inside `build-frame.yaml` (per-axis loop, file names, `tools/write_fw_manifest.py`).
Move them into one script, `tools/build_frame_images.sh`, that writes `build/fw-images/` with the
images and `version.json`, and let the workflow call it. Then the Pi and CI build the same way, and
`version.json` gives every image its sha256.

### 5.3 Giving the images to ImSwitch

ImSwitch lists a firmware server by asking for JSON (`GET <url>/` with `Accept: application/json`,
`model/canbus/firmware_server.py:163`), which is what Caddy's file browser answers. A plain
`python -m http.server` does not.

```bash
docker run --rm -p 8090:80 -v "$PWD/build/fw-images:/srv" caddy:2 caddy file-server --browse --root /srv --listen :80
```

```bash
curl -s -H 'Accept: application/json' http://localhost:8090/ | head -c 300
```

Then `UC2ConfigController/setOTAFirmwareServer?server_url=http://<host>:8090`, and
`checkFirmwareUpdates` shows each board against the build. If the openUC2 OS on the Pi already runs a
`firmware-image-server`, putting the folder behind it is the same thing; write into section 4 which
one is used.

Without a build of your own: `docker run --rm -p 8090:80 ghcr.io/youseetoo/firmware-image-server:pr-142` serves
what GitHub has built for the pull request, under `/firmware`. ImSwitch's updater read its 44 images and their
version on the Pi (2026-12-29).

### 5.4 Flashing

**While firmware and UC2-REST speak the same protocol:** ImSwitch's update, or the rig tests with
`--sync-firmware`. Nothing to build.

**When the protocol changes** (work package 2), the old UC2-REST cannot talk to a new master, and the
new one refuses an old master. Flashing then must not depend on the motion protocol. It does not have
to: a USB flash is esptool, and the OTA through the master has lines of its own (`/ota_start`,
`ota_status`, `ota_rx`). The order is therefore the reverse of ImSwitch's update:

1. Stop ImSwitch (one owner of the port).
2. Master over USB with esptool: the app image at `0x10000`. Its partition table has one app and no
   OTA slot, so USB is its only way.
3. Wait until the new master answers the handshake of section 6.3.
4. Each CAN node through that master with `tools/ota/canopen_ota_serial.py --port <port> --baud 921600
   --node <id> --binary <image>`. Before sending, compare the node's `fwImage` with the file name.
5. Scan, and compare every node's version with `version.json`. Only then start ImSwitch.

Put these five steps into one script in the firmware repository, `tools/flash_frame.py`, which takes
the folder of 5.2: it belongs to the firmware commit it flashes, and it is what UC2-REST's error
message points to. Keep the protocol of the OTA lines unchanged in work package 2, so that a new
master can still update an old motor board. Check exactly that on one node before all others.

**What can go wrong, as read from the code:**

| Case | What happens | What to do |
|---|---|---|
| OTA to a motor board breaks off, or power is lost | the old image stays (two app slots) | repeat |
| The new image has a good checksum but does not start, or is the image of another role | **the board is gone from the bus.** There is no rollback (`CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE` is not set), and nothing compares the image with the node | USB-C cable on that board: bootloader at `0x0`, partitions at `0x8000`, `boot_app0` at `0xd000`, app at `0x10000`; if esptool does not connect, hold BOOT and tap RESET |
| A merged image is written at `0x0` | the board's stored values are gone: its CAN node id, its position, its end-switch lock | use the app-only images for updates; a merged one only for a new or dead board, and set the node id afterwards |
| The master's flash is interrupted | the master needs a USB reflash | never interrupt it; ImSwitch's cancel does not |
| A motor board restarts | its position is kept, "homed" is not. Firmware before uc2-esp32 `a9cd18e9` came back with 0 | home before relying on Z |

To make it reliable, in work package 1:

- Rollback on the XIAO boards: an image that does not get onto the CAN bus within some seconds after
  its first start falls back to the one before.
- The node refuses an image whose role is not its own (the image name is in the binary as
  `UC2_FW_IMAGE`; the host sends it with `/ota_start`).

## 6. The new serial protocol

No compatibility: the old forms go, in the firmware, in UC2-REST and in ImSwitch, in one step.

### 6.1 What is wrong today

| Fact | Where |
|---|---|
| A board counts as UC2 when any line after `/state_get` contains `++`. `identity="UC2_Feather"` is stored and never compared | UC2-REST `mserial.py:368-398`, `:47` |
| No protocol or version number exists, on either side | firmware `State.h:10-14`; UC2-REST |
| A named port that fails falls back to a scan of all ports, and then to a mock, without an error | `mserial.py:156-161` |
| Three ways to learn that a move ended: counting answer frames, `use_qid_done` (off, and it would break every `_get`), polling the position | `mserial.py:587-696`, `motor.py:984-1005` |
| A failure comes back as a string (`"No response received"`, `"Failed to Send"`), "nothing to do" too | `mserial.py`, `motor.py:881` |
| No frame within 1 s ends the wait whatever the timeout, and the flag it leaves aborts the next command of any thread | `mserial.py:682-697` |
| A frame without a qid is filed under the last qid seen; qids wrap at 254 | `mserial.py:501-509`, `:400` |
| Any line that contains the word "error" resets the reader | `mserial.py:471-479` |
| Many getters fail on every call, because the answer is a list and they read it as a dict (`get_motors`, `get_soft_limits`, `isBusy`, the encoder functions) | `motor.py:1571`, `:1084`, `:294` |
| Answers are wrapped as `++`, JSON, `--` and a NUL byte; four places write that framing themselves, past the output queue | firmware `SerialProcess.cpp:268-290`; `HomeMotor.cpp:906`, `FocusScan.cpp:108`, `MessageController.cpp:203`, `LedController.cpp:1280` |
| Errors of the firmware carry no qid; an unknown task answers with qid -1 | `SerialProcess.cpp:462-546`, `:920` |
| A full input queue (16) or output queue (10) drops a message with only a log line | `SerialProcess.cpp:386`, `:290` |
| A move's qid ends after 30 s as `timeout`, however long the move is; the later `done` is ignored | `QidRegistry.h:12`, `QidRegistry.cpp:149` |
| Position and arrival: section 2 of `LIMITS_AND_OBJECTIVE_MODEL.md` | |

### 6.2 Lines and three kinds of message

- In both directions: one JSON object per line, and nothing else on that port in a release image. No
  `++`, no `--`, no NUL byte. A line that does not parse is dropped and counted (debug images print
  log lines).
- Every request carries a `qid`: a positive integer the host counts up, without wrapping.

What the board sends is one of three kinds, told apart by one key:

| Kind | Has | When |
|---|---|---|
| **reply** | `qid`, `ok` | exactly one per request, as soon as it is read and checked. `"ok": 1` with the data of a `_get`; or `"ok": 0` with `"error"` (one word from a fixed list: `bad_request`, `unknown_task`, `busy`, `limit`, `unreachable`, `estop`) and a `"message"` for people |
| **end** | `qid`, `end` | exactly one per request that was accepted and takes time: a move, a jog, homing, a scan. `"end"` says how it ended: `reached`, `stopped`, `limit` (end switch), `replaced` (a newer command for the same axis), `timeout`, `error`. It carries the position of each axis of that request |
| **event** | `event`, no `qid` | something the host did not ask for: where the axes are that move, 5 times a second (`position`), the emergency stop, a camera trigger of a scan (`cam`), a fault of an axis |

Rules that make it robust:

1. The reply comes before the end. Neither is ever dropped: if a queue is full, the sender waits.
   Events may be dropped, and the next one then says how many were lost.
2. Every accepted request that takes time ends, also a move of length 0, a move refused at an end
   switch (reply `ok: 0`, `limit`), and a move that a newer one replaces.
3. A Stop is a request like any other: its reply carries the positions of the stopped axes; the moves
   it ended get their `end` `stopped`.
4. The board sets no time limit of its own on a move. It ends a move with `error` when the motor
   board stops answering.
5. A position is always steps of one axis, with its `stepperid`.

In the firmware the reply is written in one place, the dispatcher in `SerialProcess.cpp`, from what
a handler returns. The end is written in one place too, called by the path of local motors
(`FocusMotor`) and by the CAN path (`CANopenModule.cpp:2854`).

### 6.3 Handshake

Request: `{"task": "/state_get", "qid": 1}`. Reply:

```json
{"qid": 1, "ok": 1, "uc2": 3, "firmware": "v2026.2.0-4-g1a2b3c4-t20270105101500",
 "image": "esp32_UC2_canopen_master_release.bin", "board": "UC2_canopen_master",
 "role": "master", "node": 1, "mac": "AA:BB:CC:DD:EE:FF"}
```

- `uc2` is the protocol number, an integer. It starts at 3 (the firmware calls today's generation
  "V2.0") and goes up with every change that an older host or board would get wrong. One constant in
  the firmware, one in UC2-REST (`uc2rest.PROTOCOL`). The package version cannot do this: a
  development install reports `0.0.0`.
- `firmware`, `image`, `board` are today's `identifier_version`, `identifier_image`, `pindef`.
  `identifier_name`, `identifier_id`, `identifier_author`, `IDENTIFIER_NAME` go.
- The scan of the bus (`/can_act` with `scan`) reports `uc2` per node as well.

What UC2-REST does at connect:

| It finds | It does |
|---|---|
| A named port that cannot be opened, or that does not answer within 3 s | raises. No scan of other ports, no mock. A mock only when asked for by name |
| No port named | tries the USB serial ports and takes the first that answers with `uc2` (and `role` master, if only a master is wanted) |
| An answer in the old form (a line with `++`, or `identifier_name`) | raises `FirmwareMismatch`: the board is UC2 but too old |
| `uc2` other than its own number | raises `FirmwareMismatch` with the board's image, its firmware version, both numbers and what to do: "flash the firmware that belongs to this UC2-REST: in ImSwitch, System Update, Firmware, over a USB cable; without ImSwitch, `tools/flash_frame.py` of uc2-esp32" |
| The master fits, a CAN node does not | connects, because the node can only be updated through the master, and lists the nodes in `client.outdated_nodes` |

Recognising the old answer is the one place that knows the old form, and only for that message.

ImSwitch: with a `FirmwareMismatch`, or with outdated nodes, `ESP32Manager` creates no stage, laser or
LED on that board, and the web app opens the firmware dialog with the message. Its USB flash needs no
connection to the board, and its update over CAN works as soon as the master fits.

### 6.4 Motion

`/motor_get`, reply:

```json
{"qid": 7, "ok": 1, "scan": 0, "steppers": [
  {"stepperid": 1, "position": 123456, "moving": 0, "homed": 1, "limit": 0, "fresh": 1}]}
```

`moving` is the motor board's own state for a CAN axis. `fresh: 0` marks a value the motor board did
not answer for just now. `limit` is -1, 0 or +1: the side an end switch locks.

UC2-REST, the whole motor interface that is left:

| Call | Returns |
|---|---|
| `motor.move(targets, absolute=True, speed, acceleration, wait=True, timeout)` | a `Move` with `end` and `positions`; without `wait`, one to `wait()` on |
| `motor.jog(speeds)`, `motor.stop(ids)` | after the board's reply |
| `motor.state(ids)` | per axis position, moving, homed, limit, fresh |
| `motor.position`, `motor.moving`, `motor.homed` | what the board reported last; not a number before the first report |
| `motor.home(id, …)`, `motor.scan(…)`, `motor.stop_scan()` | like `move` |

- A failure is an exception (`NoAnswer`, `Refused` with the error word), never a string.
- `position` holds only what the board reported. The target of the last command is kept apart, for
  the estimate of the travel time.
- One lock per board around writing a motor command; a Stop is written at once.
- The board gets absolute targets only. A relative move is added by UC2-REST to the last target while
  the axis moves, else to the reported position. `isabs` goes from the protocol.
- One fallback, in one place: when a move's `end` does not come within its time limit, `Move.wait`
  asks `motor.state()` once and decides from that.
- Units and direction are applied in one place for moves, jogs and scans. Today a scan ignores the
  direction of an axis (`motor.py:1704-1755`).

### 6.5 Scan

- A scan command while one runs is refused with `busy` **before** any setting is taken over. Today
  the settings of the running scan are overwritten first (`MotorJsonParser.cpp:152-249`).
- `/motor_get` says `"scan": 1` while one runs.
- Stopping a scan also stops its axes, and the scan ends with `end` `stopped`.
- A scan ends at its first move that does not arrive, and `end` says why. It carries the number of
  frames triggered.

### 6.6 What goes

Check each with a search over all three repositories and the firmware's own tools before deleting.

| Repository | Goes |
|---|---|
| Firmware | the `++`/`--` framing and its four copies; `serialize(int)` (`SerialProcess.cpp:571`); the unused copy `processJsonDocument` (`:302`); `SerialProtocol.cpp` (MessagePack, about 750 lines, not built); the `qid`/`state` messages and `/qid_state`; `isDone` messages; relative moves; the `softlimits` keys; hard limits parsed twice (`MotorJsonParser.cpp:545`, `DeviceRouter.cpp:231`); blocks for builds without CANopen that refer to deleted code |
| UC2-REST | `identity`, `host`, `port`, `logger` of `UC2Client`; the fallback to a mock; the second `MockSerial`; counting frames, `use_qid_done`, position polling, `_verify_reported_positions`, `resetLastCommand`, both `breakCurrentCommunication`; `startStageScanning` and `stopStageScanning` (the second raises on every call); `_probeDeviceIdentity`; `rotator.py`, a copy of an old `motor.py`, if nothing uses it; the `move_x`, `move_xy`, … wrappers if nothing calls them |
| ImSwitch | what `LIMITS_AND_OBJECTIVE_MODEL.md` section 2 lists; `identity`, `host`, `port`, `override_firmwarecheck` in `ESP32Manager.py`; the fallbacks for older UC2-REST in `UC2ConfigManager.py`; `nudgeOnStart`; `BoardLimits.py` |

Two bugs found on the way, to fix where they are:

- Firmware: the direction of motor A is stored under the key `motainv` and read from `motainvert`, so
  it is lost at a restart (`MotorJsonParser.cpp:393`, `FocusMotor.cpp:323`).
- Firmware: a `hardlimits` entry without `enabled` switches the end switches of that axis **off**,
  although the comment says the default is on (`MotorJsonParser.cpp:602`, `DeviceRouter.cpp:256`).

**Backlash: gone.** UC2-REST added steps when an axis reversed and never took them back, so the
position the board reports was off by the backlash after a reversal: a position had two meanings.
Every setup but one old example has it at 0. A move is now the way that was asked for and nothing else; the keys
`backlash<axis>` of a setup are ignored. The backlash can still be measured (pixel calibration, FRAME
calibration) and is shown.

### 6.7 A board for tests without hardware

UC2-REST's `MockSerial` sends no valid answers, so it cannot test the protocol. ImSwitch has a
simulated motor board of its own in `test_objective_guard_board.py`. Make one: a small class in
UC2-REST that speaks the protocol of this section over a pipe (moves take time, end messages, Stop,
an end switch, a wrong `uc2`), used by UC2-REST's tests and imported by ImSwitch's.

## 7. Work packages

In this order. Each ends with its checks of section 8 passing on the FRAME.

| # | Package | Done when |
|---|---|---|
| 0 | Section 4: the table and the baseline run | the table is filled in |
| 1 | Building and flashing (section 5): the build on the Pi or the CI route, pinned versions, `tools/build_frame_images.sh`, `tools/flash_frame.py`, rollback, the role check | every board is flashed from a build made on the Pi, twice, without a cable; one deliberately wrong image is refused |
| 2 | The protocol (section 6) in the firmware and in UC2-REST, with the test board of 6.7 | UC2-REST's tests pass against the test board; on the FRAME checks 3 to 8 pass; an old master and an old motor board each give the mismatch message |
| 3 | ImSwitch on the new protocol: `ESP32Manager`, `ESP32StageManager`, `GuardedStage.py` shrink as `LIMITS_AND_OBJECTIVE_MODEL.md` section 2 says, one row at a time | the unit tests pass; the rig tests pass as in the baseline or better |
| 4 | Limits and objective records (`LIMITS_AND_OBJECTIVE_MODEL.md` sections 4 to 6): `model/stage_limits.py` from the reference file, the records, one set of focus points, the SiLA property, `BoardLimits.py` out | old and new answer agree in a test over random moves before the old code goes; checks 9 to 11 pass |
| 5 | Performance mode (below) | check 12 passes, or the user decides to switch the mode off in the web app |
| 6 | The web app (below) | the user has seen it on the FRAME |

After each package: `AGENTS.md` section 4 and the documents it names say what is true now.

### State 2026-12-31

UC2-REST is merged and on PyPI (0.3.0, tag `v0.3.0.0`). The firmware is merged into `main` of uc2-esp32 (`c7733f3b`,
the same files as the firmware the FRAME was tested with), but there is no release tag with it yet. ImSwitch is on
`feat/protocol-3`, pushed. Everything that needs no hardware is done. All nine boards of the FRAME, the master and the nodes 10, 11, 12, 13, 30, 31, 32 and 60, run
`v2026.01.19-4-47-g7a2b3b7` from GitHub since 2026-12-30, 06:58 UTC; the master has 4-49 since 15:22 UTC, built on
the Pi. Between the two only the master's reports of the positions changed, so the nodes stay on 4-47.

What has moved so far: Z, X, Y and the turret homed, moves of X up to 15 mm with 200 Stops, X into its end
switch, small scans without light (checks 3 to 6 and 8), and the user worked with it for 20 minutes (below):
homing, long moves, lens changes, the LED. On 2026-12-31, with tissue slides in the holder: strobed prescans,
a focus map and a scan with light with both lenses, performance mode triggered by the computer, and the FRAME
calibration with both lenses.

- When ImSwitch starts after the motor boards restarted (power, reset, flash), it homes Z, then the turret,
  and turns the turret to the first lens. On the FRAME that is the 4x at A 29000, so that start is a lens
  change. On 2026-12-29 it ran with a copy of the setup that has the 20x in the first slot, and the turret
  stayed where it was.
- All four axes are homed. On 2026-12-30, 07:05 UTC, the stage stood at its transport position (X 62.2 mm,
  Y 36.8 mm as ImSwitch shows them), Z 0, with the turret at the 20x (A 0). A slide and a black card are in the holder.
- **Positions come by themselves** (2026-12-30): while an axis moves the master sends the event `position` 5 times a
  second, whoever moves it, and once when it stands. Before, the board said nothing during a move, ImSwitch asked
  every 100 ms, and a move of the gamepad was only seen at its end. ImSwitch no longer asks. Seen on the FRAME: 4 to 5 a second.
- **Stickers on the lenses** (2026-12-30): number 2 is the Soptop 4x, 7 the Nikon 20x/0.75; each has two, on the slope of the
  barrel. ImSwitch reads both lenses and their slots with either lens in the beam, without undistorting the picture.
- The container `imswitch-server-1` took the serial port after every boot. A systemd drop-in stops it now
  as soon as Forklift has started it: `/etc/systemd/system/forklift-apply.service.d/50-no-imswitch-container.conf`.

| # | Done | Open |
|---|---|---|
| 0 | the table of section 4; check 1 with the old firmware and the old code (below) | |
| 1 | build on the Pi, flash tool, way back to the old image, role check, `docs/FIRMWARE_VERSIONING.md`; check 2 (nodes 31 and 32 were flashed once, the others three times); a wrong image was refused | |
| 2 | firmware, UC2-REST and its simulated board, `DOCS/SERIAL_PROTOCOL.md` of uc2-esp32; checks 3 to 8 | |
| 3 | ImSwitch; its unit tests, and its rig tests against the simulated board and in the simulator; on the FRAME all without light: 24 passed in nine files with 4-47, 12 in five files with the master on 4-49, `z_limit` and `lens_change` among them; with light on 2026-12-31: `focus_map`, `performance_mode`, `frame_calibration`, `lightsource` (the LED only, no laser was switched on) | `ledmatrix`: the setup lists a 4 x 4 matrix at the master. The master accepts the command, but neither camera sees any light: the LED board mounted on 2026-12-30, the one with the strobe, has no LED rings. The strip at node 31 works |
| 4 | limits, lens records, focus points, SiLA; checks 9 and 10 with both lenses: Z is refused at 10,243 µm; check 11 (below) | |
| 5 | performance mode; check 12 with the trigger by the computer | check 12 with the trigger cable: no pulse reaches the camera |
| 6 | the pages, as drawn; `docs/OBJECTIVE_GUARD.md` says what is where; the user has worked with them on the FRAME, and what they missed is in | the user sees the newest pages: focus in steps of 10 and 100 µm, search for the port |

**Measured on the FRAME** (2026-12-29, with the newest firmware):

| What | Result |
|---|---|
| Flashing | master 15 s over USB, three times; a node 47 to 55 s over CAN, 20 times, always at the first attempt. With `tools/flash_frame.py`, once with ImSwitch's updater |
| An old node behind the new master | takes the new image |
| The GPIO image sent to node 30 | refused after the first 4 KB with `wrong_image`; the node stays as it is |
| Check 7 | old master: `FirmwareMismatch` 0.7 s after opening the port. Old nodes behind the new master: named in `outdated_nodes`, without a position. ImSwitch's dialog was only seen with simulated boards |
| Check 3 at rest, 500 × `motor.state()` | never moving, all four axes in every answer, always fresh; median 13 ms, longest 43 ms (before the fixes below 37 and 51 ms) |
| Connecting, with the bus scan | 1.2 s. Opening the port does not restart the master |
| Stop at rest | one axis 22 to 55 ms, four axes 76 to 106 ms; through ImSwitch over HTTP 33 and 84 ms (median) |
| Stop during a bus scan | 93 ms (median), longest 133 ms (before the fixes 1.0 s) |
| CAN bus errors | only while a board starts; none in 33 s of rest, queries, scans and Stops |
| A light whose node is absent | an error after 42 ms |
| Start of ImSwitch | answers after 17 s; Z homed from 9.8 mm in 5.1 s, the turret, which stood at its end, in 1.5 s |
| 10 µm and back, each axis | `reached`, and back at the old position |
| Both cameras | pictures with the full size of the sensor |

**The rig tests on the FRAME** (2026-12-30, with a slide and a card in the holder, no light). Twice: at 06:34 UTC
with ImSwitch from the checkout, the master on 4-47 and the nodes on 4-36; at 07:00 inside the container of
the trial pallet with every board on 4-47, 24 passed in 3 min 3 s:

| Test | Result |
|---|---|
| `stage_homing` | Z, then X and Y, then the transport position: 29 s |
| `motor_state` (checks 3 and 5) | 500 readings at rest, 31 ms each over HTTP; 492 readings while X went 15 mm: only X moves |
| `motor_stop` (check 6) | 200 moves with a Stop: 196 stopped, 4 had arrived, X stood after every one |
| `stage_scan` (check 8) | the second scan is refused with `busy`, the first ends as planned; a Stop ends a scan |
| `motor_ends` (check 4) | the end switch stops X 177 steps behind its home, and X comes back |
| `board_link`, `firmware_server`, `camera_capture`, `motor_axis_move` | passed; all boards have the server's version |

**With light on the FRAME** (2026-12-31, ImSwitch from the checkout, master 4-49, nodes 4-47; tissue in positions 2
and 3, pinhole slides in 1 and 4):

| Test | Result |
|---|---|
| strobed prescan | seams at 7.8 mm/s: median 14, largest 27 µm; at 25 mm/s: 16 and 42 µm (`STROBED_STAGEMAP_WORKPACKAGES.md`, WP9) |
| `performance_mode` (check 12) | passed with the trigger by the computer; with the trigger cable no pulse reaches the camera |
| `focus_map` (check 11) | passed with both lenses, 9 places each: 4x in focus at 7,307 to 7,328 µm, 20x at 10,078 to 10,115 µm; no move refused |
| `frame_calibration` | passed twice, 11 and 12 min: homing, 4x (0.594 to 0.595 x 0.597 to 0.598 µm/px), stage offset (875, 6,332) and (866, 6,327) µm, both slides, backlash (X 6.0 and 6.4, Y 3.3 and 2.9 µm), 20x (0.132 and 0.131 x 0.132 µm/px). After changing back to the 4x the hole was 4.1 and 10.7 µm off the centre; the second is a warning (more than 10). The tilt of the stage was not measured (`measureTilt` off). Highest Z of the 20x 9,942 µm, its limit 10,219 to 10,319 µm |

The calibration found that the stage offset of 2026-12-22 is off by 0.16 mm in X and 0.53 mm in Y, and that the
pixel size stored for the 20x is 9 % too small (0.120 instead of 0.132 µm/px), probably from the 20x that was
mounted before. The user's own setup still has both: run the calibration once in it. What was wrong in the calibration itself: `FRAME_AUTOCALIBRATION_PLAN.md`, 3b.

**The board test on the FRAME's HAT** (2026-12-29, 23:16 UTC, `python -m unittest uc2rest.boardtest`): 22 tests in
26 s, 14 passed, 8 skipped (two are for the v4 board, four for lasers of node 20, which is not there, one for
homing, which was not asked for, one for a missing axis). It moved every axis by 10 µm and back, scanned 2 × 2
fields with a pause, stopped a jog, locked the gamepad, switched the LEDs and restarted the master; all
positions were the same afterwards. With this image `motor.state()` takes 21 ms (median, 500 times) instead of
13 ms; why, nobody has looked into. It is far below the 100 ms at which ImSwitch asks.

**The pallet on the FRAME** (2026-12-29, 23:47 to 23:57 UTC, openUC2/os-rpi#382): see "A microscope can try the
whole way" below.

**The user's own work on the FRAME** (2026-12-29, from the log of their ImSwitch; the motions 13:28 to 13:42 UTC,
the program ran on):

| What | Result |
|---|---|
| 1,302 requests to the board in 3 h 50 min | each answered, none refused; the master did not restart |
| 189 motions and homings | each with exactly one end: 183 reached, 3 at an end switch, 3 replaced by the next move. What was reached stood exactly at its target |
| Check 3 | 431 positions read during motions and 2,895 at rest: `moving` always right, during a move always between start and target, never the position of another axis |
| Homing | Z 5 s, Y 5 s, X 18 s from 103 mm |
| Z into its end switch at 25 mm/s | stops 0.25 and 0.32 mm behind it, on the side away from the sample |
| Check 9, 20x | Z came up to 10242.8 µm, which is the limit, and no further: 16 moves refused, each naming the 20x |
| Check 10 | six lens changes. From the focus of the 20x Z went back to 8742.8 µm, then the turret turned, then Z came to the focus of the 4x. The other way Z was low enough, and came up after the turret |

**Tried in a simulator** (2026-12-29): the master and four motor boards with the firmware of this branch, in
Espressif's QEMU on a virtual CAN bus, with UC2-REST and ImSwitch on top. The motor boards make their steps in
software there and have an end switch at both ends of the travel. The LED boards do not run in it.

| What | Result |
|---|---|
| Checks 3 to 6 and 8 | pass |
| The rig tests `board_link`, `motor_axis_move`, `motor_state`, `motor_stop`, `stage_scan`, `motor_ends`, `stage_homing`, `z_limit`, `lens_change` | 19 pass |
| Performance mode, 3 × 3 fields, trigger by the computer, no light | three runs, each 9 fields triggered, received and saved in the right places |
| A motor board loses its power | a move of it ends with `error` after 2 to 4 s; back again it knows its position. Z counts as not homed, and ImSwitch refuses to bring the lens closer until it is homed |
| The master loses its power | ImSwitch refuses moves and says why; "Reconnect" under System Update brings the positions and the homed axes back |
| An update of a motor board over CAN | complete after 75 s; the board comes back with the new image and its position. The image of another role is refused after 1 s |
| An old motor board on the bus (v2026.0.0-beta.5 or v2026.1.0-beta.0) | alone on the bus it took the new image in 7 of 8 trials. ImSwitch's automatic update found it, began by itself 20 s after the start and said why it gave up; it did not get to its end, because the simulated boards lose many CAN frames when the Pi is busy with four of them. None was lost on the FRAME |

**Faults this showed**, all fixed; the fixes of the firmware are on the boards (uc2-esp32 `69c0197f` to
`8e4a5615`):

- One bus error, as every starting board causes, stopped all commands to the nodes for a second.
- A Stop waited until a bus scan was over, up to a second.
- The main loop paused once per module instead of once per pass: 31 ms until an answer.
- A motor board came back from every restart with position 0: the CAN bus asked for the position before
  the stored one was loaded. An old fault; found and checked in Espressif's simulator, not on a board.
- UC2-REST gave a restarted master 3.0 s to answer; it needs 3.1 s (now 5 s).
- `/motor_get` said `moving: 0` until the motor board had reported a new command. A host that asked in that
  moment took the move for over: an objective change never ended. Found in the simulator.
- One lost CAN frame made a whole update over CAN fail shortly before its end (`sdo_chunk_failed`); the board
  kept its old image. The CANopen library counted the bytes that it sent again twice. None was lost in the first
  12 updates over CAN on the FRAME. Found in the simulator, where every update broke off.
- Homing X from the far end of its travel ended with `timeout`: the way takes 20.2 s, and `homeTimeoutX` of the
  FRAME is 20 s. ImSwitch allows the time that the travel range needs now.

**Added in the afternoon of 2026-12-29** (uc2-esp32 `6208e8b9` to `29c30d99`). Of the FRAME's boards only the
master needs it, and it has it since that evening:

- The gamepad cannot take an axis that the host moves, and ImSwitch locks it completely while a run drives the
  stage (`/joystick_act {"joysticklock":1}`).
- A scan that the master runs can be paused between two fields (`/motor_act {"stagescan":{"paused":1}}`): the
  Pause button works in performance mode, too. A single move has no pause: Stop, then the same move again.
- `/tmc_get` restarted every board that has no motor driver of its own, the master of the FRAME among them.
- A fault that a motor board reported named axis 1, whichever axis it was. A strobe on a laser board that is not
  there was answered with `bad_request` instead of `unreachable`. `/route_get` had lost the names of its fields.
- `tools/flash_frame.py` takes the folders of GitHub's build, too (`gh run download RUN -p 'firmware-images-*'`,
  then the script with all of them). It found the image of every board of the FRAME in a trial without a board.
- The boards without a CAN bus did not compile any more. All 18 images build now. A UC2 v4 also moved each axis by
  two steps at every start, and as a hybrid it listed a laser 0 that it does not have.

**A test for any board that is plugged in**: `python -m unittest -v uc2rest.boardtest`, in UC2-REST. It finds the
board, sees by itself whether it is the HAT, a v4 or a v4 with the CAN bus, and compares every answer with the
expected one; `UC2_FLASH=image.bin` writes a firmware first. It moves each axis by 32 steps and back, switches the
LEDs, and restarts the board. In the simulator with the real firmware all of its 22 tests pass or are skipped for
want of the part: v4 in 29 s, v4 with CAN in 58 s, the HAT with two motor boards in 17 s. On the FRAME's HAT: below. Not yet on a v4.

**In ImSwitch since then**: "Stored focus" on the Objective page (the
focus, its stored value and the Z limit go along in steps of 10 or 100 µm); "Search all ports" when the board is
not found, and a port name that this computer does not have counts as "auto"; the light no longer stays off after
a lens change to a lens that was left in the dark. A turret that is homed or moved with the stage's own buttons
brings the right lens name and pixel size with it. The page "Board & firmware" begins with the version of every
board.

**The baseline** (check 1, 2026-12-28, master v2026.1.0-beta.0-17-g4809683-dirty, nodes v2026.0.0-beta.5): 12
passed, 2 skipped, 1 failed. X, Y, Z and the turret went 10 µm and came back; both cameras gave pictures.
The failure is `firmware_server`: the setup names `host.docker.internal`, which only a container knows.

**Boards that do not fit are flashed by ImSwitch** (added on the user's wish; since 2026-12-30 it asks first,
unless `uc2Config.autoUpdateFirmware` is `true`): the master first, then the nodes, then ImSwitch restarts. Every image carries its protocol number now and
is read before the first board is touched, so a firmware server with old images changes nothing on the
boards. Tried with simulated old boards and the real images: seven boards in order, restart, the page loads
itself again; with old images nothing is flashed and the page says why. `docs/FIRMWARE_VERSIONING.md`,
"A new protocol number".

The checks as rig tests (`imswitch/imcontrol/_test/hil/`): 3 and 5 `motor_state`, 4 `motor_ends`,
6 `motor_stop`, 8 `stage_scan`, 9 `z_limit` and 10 `lens_change` (both `--sample-out`), 11 `frame_calibration`
(with its target) and `focus_map` (`--sample-in`), 12 `performance_mode`. Against the simulated board all
but `frame_calibration` pass. 2 and 7 are done by hand.

**newswitch**: openUC2/newswitch#15, a draft with the table of what is still missing. It has a description of this
FRAME (`configs/frame-berry-muscle`) and ran on it on 2026-12-31: board, positions and camera. It has not moved
anything or switched a light on there yet. **The firmware's port to ESP-IDF 6.1** (branch `port/idf-c`)
builds for all 20 boards, has never run on one, and does not have protocol 3. Postponed (2026-12-30). When it goes on, two spare boards come first:
`DOCS/PORT_PLAN_STEPS/PROTOCOL_3.md` on the branch `test/port-idf-c` of uc2-esp32.

**On a Mac**: `HANDOVER_MAC_PROTOCOL_3.md` has the commands from the first `git fetch` to the last test, and the
way back. **What is different for people, setup files and scripts**: `PROTOCOL_3_CHANGES.md`.

To try it on the Pi, ImSwitch's environment needs the new UC2-REST: `uv sync --frozen` brings it from its branch,
`uv pip install --python .venv --no-deps -e /home/pi/UC2-REST` takes the folder on the Pi. With the old one ImSwitch does not start (an
`ImportError` from `uc2rest`); with the old firmware it starts without a stage and updates the boards.
Build the web app from this branch as well: `frontend/build` is not in git, and an older page asks for
endpoints that are gone.
The branch `feat/slide-scanner` is the state before, for old boards with the old UC2-REST.

**A microscope can try the whole way before anything is released.** GitHub builds both containers from the branches:
`ghcr.io/openuc2/imswitch:pr-350`, with UC2-REST 0.3.0, and `ghcr.io/youseetoo/firmware-image-server:pr-142`.
Write them into `deployments/imswitch.pkg/deployment.compose.yml` and `deployments/firmware.pkg/deployment.compose.yml`
on a branch of os-rpi, then on one FRAME `forklift plt switch github.com/openUC2/os-rpi@BRANCH`, `forklift plt stage`,
and reboot. The web app asks then, and "Update now" brings the boards up to date. On this Pi remove the drop-in that stops the ImSwitch
container first.

Tried on this Pi with openUC2/os-rpi#382, by `.github/hil/swap-in.sh` and without a reboot, with a copy of the
configuration folder:

| What | Result |
|---|---|
| Swapping the pallet in, with the images already downloaded | 93 s; back with `restore.sh` 29 s |
| Download of the ImSwitch image | 14 min (1.5 GB, 6.4 GB on the SD card) |
| Download of the next image of the same branch | 20 s (220 MB on the SD card) |
| ImSwitch in the container | finds the master by itself, reads the four homed axes, opens both cameras; nothing moved |
| Pages through the pallet's web server | web app with live data, firmware server, web flasher and documentation answer |
| Rig tests in the container `board_link`, `camera_capture`, `motor_axis_move` | 10 passed |
| Update of the master from the pallet's firmware server | 33 s, positions kept |
| Update of the 8 nodes from the web page | 7 min, each at the first attempt; positions kept, "homed" gone |
| The start after that | homes Z and the turret by itself; the turret stays at the 20x, X and Y do not move |
| Rig tests in the container | 24 of 24 in nine files, `firmware_server` among them |
| Swapping the pallet, second time | Forklift stopped once with `fatal error: concurrent map writes` and had changed nothing. It applies the Compose projects at the same time, and they share one map. With `FORKLIFT_PARALLEL=false` it took 49 s, back again 49 s |

Found and put right: the image had no pytest since the beginning of December, so the workflow `hardware-test` of
os-rpi could not start; and the web app asked for a homing although every axis was homed.
Not tried: "Update now" for boards with the old protocol on a microscope, a reboot, the button for a new pallet.

**Before a microscope that runs ImSwitch from a checkout changes to the container:** the container only knows
the setups in `~/ImSwitchConfig/imcontrol_setups`. On this Pi the file of the same name there is from
2026-11-30, with X and Y the other way round and no travel limits. Copy the current one over it first.

**Order of the release**, once the checks have passed:

1. Firmware: merge, and release the images of every board.
2. UC2-REST: **merged on 2026-12-30.** PyPI has 0.3.0 and, published by the merge itself before the tag was set,
   0.2.0.56 with the same content. Two things follow:
   - The workflow counts only tags with four parts. Push the tag `v0.3.0.0` on the merged commit, or the next merge
     becomes 0.2.0.57.
   - The `pyproject.toml` on `main` of ImSwitch says `uc2-rest>=0.2.0.48`. A fresh `pip install` of it takes 0.3.0 and
     cannot talk to boards with released firmware; `uv sync` and the containers use `uv.lock` and are safe. Until step 3
     it needs `uc2-rest>=0.2.0.48,<0.2.0.56`, and so does every older ImSwitch that stays in use.
3. ImSwitch: `pyproject.toml` and `uv.lock` have UC2-REST 0.3.0. Merge #350 when the firmware is released.
4. The web flasher: **youseetoo/uc2-flasher#1 is merged and online** since 2026-12-31. The new tabs refuse boards with
   older firmware and point to `/uc2-flasher/v2/`, the last page for those; flashing works with every firmware. Still to
   do: `uc2-rest>=0.3.0` in `server/requirements.txt`, `IMSWITCH_REF` in its Dockerfile to the merged commit of ImSwitch, and
   youseetoo/youseetoo.github.io#7 together with the firmware release.
5. os-rpi: raise the versions of the firmware, ImSwitch and uc2-flasher containers in **one** commit
   (`deployments/{firmware,imswitch,uc2-flasher}.pkg/deployment.compose.yml`), and try the pallet on one FRAME.
   On this one remove the drop-in that stops the ImSwitch container first. Then set its tags.
6. The documentation (`openUC2/docs`, `feat/protocol-3`): every push to its `master` is online at once, so it is
   merged when the pallet is out. Take the web flasher out of "What does not speak protocol 3 yet" in
   `move-to-protocol-3.md` then.

What a microscope does then: ImSwitch shows that a new pallet is there, and somebody presses the button; after
the restart ImSwitch finds the old firmware and asks; "Update now" flashes all boards from the firmware
container next to it. A
microscope that nobody upgrades keeps its ImSwitch and its firmware. From step 1 to step 5 the public web flasher
and "GitHub release: latest" of an older ImSwitch already offer firmware that an older ImSwitch cannot talk to.

### Package 5: is the performance mode working?

**State 2026-12-31, branch `feat/protocol-3`: rewritten; check 12 is left with the trigger cable.** How it works now and what
was measured is in `docs/SLIDE_SCANNER.md`, "Performance mode". With the FRAME's camera on a simulated
controller, trigger by the computer, no picture was lost in runs of 120 and 300 fields. On 2026-12-31 the rig
test `performance_mode` (check 12) passed with the FRAME's own controller, stage and light, triggered by the
computer. Not tried: a trigger cable, because no pulse reaches the camera.

Before that it was not known to work. What the repositories said:

- `docs/SLIDE_SCANNER.md` (2026-12-23): tested with a simulated camera and stage only. A run on the
  FRAME on 2026-12-22 had no trigger at the camera; it waited 300 s, reported success and saved live
  pictures as scan images. That reporting is fixed; whether a run works was not tried since.
- The firmware has the scan for a master with CAN axes (`STAGE_SCAN=1`, `StageScan.cpp:10-17`), but
  no record of a run on hardware.

It needs one of two things: the camera's trigger input wired to GPIO27 of the master ("hardware"),
or the trigger mode "software", in which the board reports each field and ImSwitch triggers.

Known from the code, all of it fixed on that branch (the places are of the old code):

| What | Where |
|---|---|
| A scan ignores the direction of an axis, so an inverted axis scans the wrong way | UC2-REST `motor.py:1704-1755` |
| The scan waits until an axis reports exactly the target; when that times out, the picture is still taken and only counted | firmware `StageScan.cpp:235-257`, `:317` |
| A start coordinate of 0 means "from where the stage is" | `StageScan.cpp:468-474` |
| A report per field and per picture can overflow the output queue of 10 | `SerialProcess.cpp:290` |
| The light is switched on a CAN node without a confirmation, and the exposure is not part of the timing (`tPost` is 50 ms whatever the exposure) | `StageScan.cpp:284-291`; `experiment_performance_mode.py` |
| The trigger callback is registered through `UC2ConfigManager.ESP32` and removed through `mStage._rs232manager._esp32`; check that both are the same client | `experiment_performance_mode.py:734`, `:755` |

### Package 6: the web app

**Built 2026-12-29 as proposed here**, with a "Home Z" button for the time after a power cycle. Before that
limits and lens values were spread over Motor Settings (travel, focus ceiling), the Objective
page (lens protection, holder), FRAME Settings (homing, pixel calibration), the SiLA settings (focus
ceiling) and notes in the live view. Proposed:

- **Objective page**, the one place for lenses and the Z limit: one card per lens with every value of
  its record (focus, working distance, pixel size and when it was calibrated, camera settings); the
  limit at the present place, which lens sets it and why; the sample (points, glass); the holder; the
  warning for a pair of lenses that cannot work together.
- **Motor Settings**: motors and travel ranges only. No focus ceiling.
- **SiLA settings**: the limit, read only.
- One message for a refused move everywhere, with a link to the Objective page (the `sigStageLimit`
  toast exists).
- Gone: "Half way to the glass / Own range / No limit", the switch for the lens beside the beam,
  "Limits on the motor board".

## 8. Checks on the FRAME

Checks 5 to 11 run with the sample taken out. New checks become tests in
`imswitch/imcontrol/_test/hil/` (one file each, as its README says), so that they run again later.

| # | After | Check | Moves? | Passes when |
|---|---|---|---|---|
| 1 | 0 | The baseline run of section 4 | 10 µm per axis | recorded |
| 2 | 1 | Flash all boards from a build on the Pi, then again | no | every node reports the build's version, both times; `firmware_server` passes |
| 3 | 2 | `motor.state()` 500 times at rest, then during one long X move | X, slowly | at rest never moving; during the move always moving; nothing missing; no axis carries another's position |
| 4 | 2 | A move of length 0; a Stop at rest; a move into a pressed end switch | X | each gives its one reply and, where accepted, its one end with the reason |
| 5 | 2 | Start a long X move without waiting and read `motor.position` at once | X | it shows the start, not the target |
| 6 | 2 | 200 times: Stop from a second thread 0 to 50 ms after a move command | X | the axis stands after every one, and every move has its end |
| 7 | 2 | A master with the old firmware, then one motor board with the old firmware | no | `FirmwareMismatch` with the reflash text; the node in `outdated_nodes`; ImSwitch shows the firmware dialog and creates no stage |
| 8 | 2 | A second scan while one runs | X, Y | refused with `busy`; the first ends where it was planned to |
| 9 | 4 | With both lenses: Z up in steps of 50 µm from 500 µm below the limit | Z | the last allowed step ends at or below `zLimit`; the next is refused and names the lens that sets the limit |
| 10 | 4 | Lens change with Z above the retract height | Z, turret | Z goes back first, the turret turns, Z comes up only as far as allowed |
| 11 | 4 | A full FRAME calibration, then a scan of one slide with each lens, with a focus map | all | the report's foci equal `slots[k].focusZ`; the limit follows the slide's tilt; no move refused that was allowed before |
| 12 | 5 | A 3 × 3 field scan in performance mode, trigger by software, then by cable if it is wired | X, Y, light | nine pictures each, at the planned places, and the board's count of triggers equals the pictures saved |
| 13 | all | `python -m imswitch.imcontrol._test.hil out` | all | as the baseline or better |

## 9. Later: limits on the motor boards, without locking an axis

For the gamepad work. The firmware has no travel limit today, and ImSwitch's `BoardLimits.py`, which
sent one, is removed in package 4. When limits come to the motor boards, they must never leave an
axis that cannot be moved because the board believes a wrong position or state:

1. A limit lives in RAM only. A restart of the board clears it; nothing of it is written to flash.
2. It acts only while the axis was homed since the board started. Without that its position means
   nothing, and the limit is off.
3. Moving away from a limit is always allowed.
4. Homing ignores it.
5. One command clears all limits of a board, and `/motor_get` shows them (minimum, maximum, on or
   off), so that the host can say why an axis does not move.
6. The host sets them after connecting and after every change; it does not assume they are still
   there.

The same care is due to what exists already: the end-switch lock of a direction is stored in flash
and survives a restart (`FocusMotor.cpp:553-567`). It lets the axis move away, and homing passes it.
Today a move it refuses is reported only on the motor board's own USB port, so from the host the
axis just does not move. With the protocol of section 6 that is a reply `ok: 0`, `limit`, and
`/motor_get` shows the locked side. The lock is released with
`{"task": "/motor_act", "hardlimits": {"steppers": [{"stepperid": 1, "clear": 1}]}}`.

## 10. Not verified

- On the FRAME with the new firmware: the gamepad's lock with a gamepad in the hand.
- Performance mode and the strobed prescan with the trigger cable: no pulse reaches the camera yet, also not with
  the new cable of 2026-12-31. What was measured: `STROBED_STAGEMAP_WORKPACKAGES.md`, WP9.
- The line numbers: they are of the commits in the table at the top. Read the code again before
  relying on one.
