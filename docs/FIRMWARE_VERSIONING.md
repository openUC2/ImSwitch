# Firmware versions and updates

Every uc2-esp32 image carries the release it was built from and the image name it is published as.
The firmware server publishes the same release in `version.json`. ImSwitch compares the two for each
connected board. On request it updates the outdated boards in one run and counts a board as done only
when it reports the new version afterwards. One update starts without a request: that of boards whose
[protocol number](#a-new-protocol-number) is older than ImSwitch's, because nothing works with them.

Besides the version there is the **protocol number** (`uc2` in `/state_get` and in the bus scan, now 3). It
changes when ImSwitch, UC2-REST and the firmware can only be changed together, see
[A new protocol number](#a-new-protocol-number).

## Identity baked into every build

| Macro | Example | Reported as |
|---|---|---|
| `UC2_FW_VERSION` | `v2026.0.0-beta.4-6-g2108590-t20260930092622` | `/state_get` `firmware`, OD `0x2500`, scan `fwVersion` |
| `UC2_FW_IMAGE` | `esp32_UC2_canopen_slave_motor_release_motY.bin` | `/state_get` `image`, OD `0x2501`, scan `fwImage`, and at `0x120` of the `.bin` file itself |
| `UC2_PROTOCOL` | `3` | `/state_get` `uc2`, OD `0x250B`, scan `uc2`, and in the file behind the name, at `0x15F` |

`UC2_FW_VERSION` forms:

| Build | Example |
|---|---|
| Tagged commit | `v2026.1.0` |
| Untagged commit | `v2026.0.0-beta.4-6-g2108590-t20260930092622` (`git describe` + author time, UTC) |
| Pull request | `…-t20260930092622-pr123` |
| Local build with uncommitted changes | `…-t20260930092622-dirty` |

Where the two macros come from:

- `tools/fw_version.py` of uc2-esp32 (a `pre:` extra script in every env) derives them from git, the env
  name and the axis of a motor image (`UC2_CAN_AXIS=A|X|Y|Z` in the environment, which also sets the
  node id a new board starts with). It writes the gitignored `main/uc2_fw_version.h` and rewrites it only
  when a string changes, so only the few files that include it recompile.
- **CI** (`.github/workflows/build-frame.yaml`) computes the version once for the whole run (`fw-version`
  job) and hands it to the same script.
- `tools/build_frame_images.sh` builds every image of a FRAME, in CI and on the Pi alike, and writes them
  with `version.json` to `build/fw-images/` under the names they are published with
  (`esp32_<env>[_mot<axis>].bin`).

Two boards with the same `UC2_FW_VERSION` run the same build. For untagged builds the `-t` part also
orders builds in time. OD `0x2508` is the compile timestamp.

A CAN node with firmware from before these strings reports `"UC2-ESP v2.0"` and no image name. That never
matches a server version, so it shows as *update available*, and its image is taken from its CAN id
(`images.CAN_NODES`).

## A new protocol number

ImSwitch (through UC2-REST) works only with a board of its own protocol number. There is no layer for
older ones.

| What does not fit | What happens | What to do |
|---|---|---|
| the board on USB | no stage, laser or LED | nothing, or *Over a USB cable*, which works in any state of the board |
| a CAN node behind a master that fits | the same, and the master does not move that node's motor | nothing, or *Over the CAN bus*; the update of a node does not depend on the number |

**ImSwitch updates them by itself**, 20 s after its start (`_update_misfits`,
`FirmwareUpdater.start(only_misfits=True)`), and the web app shows it:

1. It downloads the images it needs from the firmware source and reads the protocol in each. When one
   does not fit, or the source has none for a board, nothing is flashed and the web app says so:
   choose another source there. A board that runs a debug image gets the release image of its role: no
   source has the debug ones.
2. **The master first, then the nodes**, the reverse of a normal update: the nodes can only be asked
   through a master that fits. Lasers off, one board at a time, and the end at the first failure, as in
   every update.
3. ImSwitch restarts, to find the boards. This is a start like after switching the microscope on: it
   homes by itself what the setup says.

There is one try per start. A board that is **newer** than ImSwitch is never put back: update ImSwitch.
`uc2Config.autoUpdateFirmware: false` switches all this off; the web app then opens the update dialog.

Without ImSwitch, `tools/flash_frame.py` of uc2-esp32 does the same in one go: master over USB, each node
through it, then a bus scan that compares the versions. Stop ImSwitch before, the port has one owner:

```bash
tools/build_frame_images.sh
/home/pi/ImSwitch/.venv/bin/python tools/flash_frame.py build/fw-images --port /dev/ttyUSB0
```

## version.json on the firmware server

The `firmware-image-server` container (Caddy, `/srv` → `<host>/firmware/`) serves it next to the
images. It is written by `tools/write_fw_manifest.py` in the `build-server-ctr-image` job:

```json
{
  "version": "v2026.0.0-beta.4-6-g2108590-t20260930092622",
  "commit": "2108590…",
  "commit_time": "2026-09-30T09:26:22Z",
  "run_url": "https://github.com/youseetoo/uc2-esp32/actions/runs/…",
  "files": {
    "esp32_UC2_canopen_slave_motor_release_motX.bin": {"size": 879632, "sha256": "…"}
  }
}
```

Only images built by that run are listed. A `.bin` copied into the server by hand has no entry, so it
has no known version and its download is not verified.

## A GitHub release instead of the firmware server

ImSwitch can also take the images from a GitHub release of `youseetoo/uc2-esp32`. Use this when no
`firmware-image-server` container runs next to ImSwitch. The ImSwitch host then needs internet
access. `FirmwareServer` builds the same `version.json` from the GitHub API:

| `version.json` field | From the release |
|---|---|
| `version` | `tag_name`. A tagged build bakes the bare tag in as `UC2_FW_VERSION` (`fw-version` job in `build-frame.yaml`) |
| `files.<name>.size` / `.sha256` | the asset's `size` and `digest`. Assets uploaded before GitHub published digests have none, so only their size is checked |
| `commit_time` / `run_url` | `published_at` / `html_url` |

- **Which assets.** Only the `esp32_<env>[_mot<axis>][_merged].bin` images that `build-frame.yaml`
  uploads are used. The web-flasher images from `build-and-release.yaml` (`<id>.bin` next to
  `<id>-manifest.json`, such as `can-hat-master-v2.bin`) are left out. They are merged images without
  the `_merged` suffix, so ImSwitch would flash them at the app offset, and their names match no
  board.
  - A release whose firmware has another protocol number than this ImSwitch does not fit. The update
    reads the number in the images and refuses before the first board is touched.
  - Releases before `v2026.0.0-alpha.8` (including `v2026.01.19-3`) have only web-flasher images.
    They are listed with `image_count: 0` and refused.
- **`latest`.** The newest non-draft release that has images, pre-releases included. GitHub's own
  "latest" skips pre-releases, and so far every CANopen image is in a pre-release.
- **Rate limit.** The API allows 60 requests per hour per IP without a token, so answers are cached
  for 5 minutes. Set `GITHUB_TOKEN` in ImSwitch's environment for a higher limit. Downloads
  (`github.com/<repo>/releases/download/<tag>/<file>`) are not rate-limited.
- **Unchanged.** Download verification, the image choice and the update flow are the same for both
  sources.

| Endpoint | What it does |
|---|---|
| `getOTAFirmwareServer()` | `{source: "local"\|"github", firmware_server_url, github_repo, github_release}`; asks no server |
| `setOTAFirmwareServer(server_url)` | Use the local server (checked first) |
| `setOTAFirmwareRelease(release="latest", repo)` | Use a GitHub release (checked first); refused when the release is missing or has no `esp32_*.bin` |
| `listFirmwareReleases(repo, limit=20)` | `{releases: [{tag, name, prerelease, published_at, url, image_count}]}` |

None of these is persisted. For startup, use the setup JSON (see below).

## ImSwitch

The logic lives in **`imswitch/imcontrol/model/canbus`**, a package without ImSwitch imports. It needs
a uc2rest client and a few callbacks, so it can be split out as a package of its own:

| Module | Contents |
|---|---|
| `network.CanNetwork` | Builds all of the parts below from `client`, `firmware_url`, `cache_dir`, `link`, `UpdateHooks`, and two status callbacks |
| `firmware_server.FirmwareServer` | Listing, `version.json`, sha256-verified downloads (a cached copy whose sha256 matches is reused), which image a board gets |
| `bus.CanBus` | Scan, node-id reassignment, restarts, waiting for a node to report a version |
| `ota.CanOta` | CAN streaming OTA with retries and post-flash verification |
| `usb.UsbFlasher` | esptool flashing, serial bring-up of fresh boards (CAN address, state probe, test action) |
| `updater.FirmwareUpdater` | `check()` / `start()` / `cancel()` of the prompted update |
| `images` | The CAN-ID role table, `update_status()` |
| `guard.SerialPortGuard` | One writer on the master's serial port: a CAN stream or a USB flash |

`UC2ConfigController` exposes it through `controllers/uc2config/can_network_api.py`. Every route stays
`/UC2ConfigController/<name>`. That file adds what only ImSwitch knows: the serial link, busy checks,
lasers off, the homing prompt, and the setup-JSON options.

| Endpoint | What it does |
|---|---|
| `checkFirmwareUpdates(timeout=5, probe_range=False)` | Read-only. Returns `{server_version, updates_available, devices: [{canId, deviceTypeStr, connection, installed_version, filename, image_source, available_version, update_status}]}` |
| `startFirmwareUpdate(can_ids, include_master)` (POST, body = JSON array) | Returns `{"status": "started"}` and runs in the background, or `{"status": "refused", "reasons": [...]}` |
| `getFirmwareUpdateStatus()` | `{state, message, steps: [{canId, connection, from_version, to_version, status, message}], homing_required}` |
| `cancelFirmwareUpdate()` (POST) | Stops after the current board |
| `getFirmwareUpdatePrompt()` | Result of the check after connect, if it found updates. `problem`: why there is no stage, laser or LED, what helps (`update`, `restart`), and how far the update that ImSwitch started by itself is (`automatic`) |
| `getFirmwareCheckOnConnect()` / `setFirmwareCheckOnConnect(enabled)` | Opt-in for the check after connect; persisted in the setup JSON |
| `listAllFirmwareFiles()` / `listAvailableFirmware()` | Also return `server_version`, plus `version` and `sha256` per file |
| `getFirmwareInfo()` | `fwVersion`, `fwImage`, `pindef`, `mac`, `isMaster` and `canId` of the board on USB |

`update_status`:

| Value | Meaning |
|---|---|
| `up_to_date` | installed == server |
| `update_available` | differs (includes firmware too old to report a version) |
| `misfit` | the board has another protocol number than ImSwitch |
| `device_newer` | both carry `-t<timestamp>` and the board's is later, e.g. a developer build; not preselected |
| `unknown` | the image is on the server, but there is no `version.json` to compare with |
| `no_firmware` | no image for this board on the server |
| `unreachable` | the node did not answer the scan |

`image_source` is `reported` when the board named its own image, and `mapping` for older firmware.

### Which image for one board (`getRecommendedFirmware`)

`getRecommendedFirmware(port="")` asks a board which firmware it runs and names the server image that
fits it. It is read-only: nothing is flashed.

- `port` empty (or ImSwitch's own port): the board ImSwitch is connected to, read over the open link
  (`getFirmwareInfo`). A master without a reported CAN id counts as node 1.
- Any other port is opened and sent `/state_get` (`UsbFlasher.identify`). Opening a port can reset that
  board. It is refused while a USB flash or a CAN OTA owns a serial port.

`images.recommend_image` picks the first candidate that is on the server:

1. `reported`: the image the board says it runs (`UC2_FW_IMAGE`);
2. `can_id`: the fixed role of a slave's CAN id (`CAN_NODES`). Only this tells motor axes apart on
   old firmware, because they share one pindef;
3. `pindef`: `esp32_<env>_release.bin`, then `esp32_<env>.bin`, where env is the pindef, or
   `PINDEF_ENVS[pindef]` for the XIAO builds whose pindef differs from their env;
4. the master role last: several boards act as master (CAN HAT, UC2_4_CAN, standalone v4) and only
   the pindef tells them apart.

The update check (`choose_image`) uses the same candidate order. The result carries
`{filename, merged, source, reason, candidates, file}`; `filename` is `None` with a reason when no
candidate is on the server. The USB wizard's *Select Firmware* step runs this for ImSwitch's board
when the list loads, and for another port on *Detect firmware*. It lists the recommended file first
and selects it.

### What `startFirmwareUpdate` does

1. **Refuses** with the reasons, and nothing starts, when:
   - an experiment, recording, workflow or Aufgaben job runs;
   - a stage is moving or frame-homing, or the objective turret moves;
   - another CAN OTA or USB flash runs;
   - the firmware server is not reachable;
   - a requested node is off the bus or has no image.

   It updates what you pass: by default every node whose status is `update_available` or `misfit`. Explicitly
   listed nodes are updated even when `up_to_date` or `device_newer` (re-flash or downgrade).
2. **Downloads every image** and compares size and sha256 with `version.json` (a mismatch deletes the
   file). An image that is missing or has another protocol number than ImSwitch ends the update here.
   Then it **switches all lasers off** through LaserController, so the UI stays in sync.
3. **Updates each CAN node, one at a time:**
   - streams it over CAN (up to 3 attempts);
   - re-scans the bus until the rebooted node reports the new version (up to ~45 s).

   Only then is the step `done`.
4. **Flashes the USB master last** with esptool at 0x10000 (app image). ImSwitch reconnects and
   re-reads the master's version, which must match.
5. **Stops at the first failed step**; later steps become `skipped`.
6. **Motor nodes restart.** They keep their position (firmware before 2026-12-29 came back with 0), but no
   longer know that they were homed. After a motor update `homing_required` is set, and
   PositionerController's homing recommendation is re-armed.

Cancel stops between boards and aborts a CAN transfer in progress; the node then keeps its old
firmware. A USB flash of the master is never interrupted, because a half-written master needs a manual
reflash.

`startCANStreamingOTA` / `startMultipleCANStreamingOTA` use the same download check and post-flash
verification.

### What the boards check themselves

- **Role.** The master looks at the first block of an image before it sends anything: an image that was built
  for another board or another motor axis than the node reports is refused (`wrong_image`). An image from
  before that check carries no name and goes through.
- **Probation.** A node keeps a new image only when it has been on the CAN bus with it for 10 s. If it is not
  there 30 s after a start, or has started more than three times without it, it goes back to the image it had
  before. Only an image built with this check does that.
- The **master** has neither: one app and no second slot. Never interrupt its flash.

### Setup JSON options (`uc2Config`)

```json
"uc2Config": {"autoUpdateFirmware": true, "checkFirmwareOnConnect": true, "firmwareServerUrl": "http://host.docker.internal/firmware",
              "firmwareRelease": null, "firmwareGithubRepo": null}
```

- **`autoUpdateFirmware`** (default `true`): boards with an older protocol number are updated after
  startup, see [A new protocol number](#a-new-protocol-number).
- **`checkFirmwareOnConnect`** (default `false`): 20 s after startup, if the board is connected and
  nothing is busy, runs `checkFirmwareUpdates` once. If boards are outdated, it emits
  `sigFirmwareUpdatesAvailable` and keeps the result for `getFirmwareUpdatePrompt`. It is read-only.
- **`firmwareServerUrl`** (default: the Docker URL above): needed for the check after connect outside
  Docker. `setOTAFirmwareServer` still changes it at runtime, but does not persist it.
- **`firmwareRelease`** (default `null` = the firmware server): `"latest"` or a tag such as
  `"v2026.0.0-beta.4"` takes the images from that GitHub release of **`firmwareGithubRepo`**
  (default `youseetoo/uc2-esp32`).

## Frontend

One **Update firmware** dialog (`FirmwareUpdateDialog.jsx`) first asks for the method:

- **Over the CAN bus.** Every board on the bus is updated through the master ImSwitch is connected
  to, and the master itself last over its USB link. It needs a connected master.
  - It shows the version table and preselects outdated boards. It also offers the firmware source
    (*Local server* URL or *GitHub release*, `FirmwareSourcePicker.jsx`), *Change ID* per node (by
    MAC) and a deep scan for boards without a CAN route.
  - It drives `startFirmwareUpdate` and follows `getFirmwareUpdateStatus`, with the live transfer
    bar from `sigOTAStatusUpdate` / `sigUSBFlashStatusUpdate`.
  - The state lives in the backend, so reopening the dialog during an update shows it again.
- **Over a USB cable.** One board on its own port: flash any image, assign a CAN address, test it
  (`UsbFlashWizard.jsx`, rendered inside the dialog). Its first step is the same source picker. This works without a connected master, for
  recovery.

Entry points:
- **System Update → Firmware**: *Update firmware…*, which starts at the method choice.
- `FirmwareVersionsPanel.jsx`: *Update outdated boards…*, which opens the CAN path with its check.
  The panel also has the *check when ImSwitch starts* option.
- `FirmwareUpdatePrompt.jsx` (App level): *Review…*, which opens the CAN path. For boards that do not fit
  it follows the update that ImSwitch started, or opens the CAN path when that failed. Closed, it leaves a
  note until the boards fit; then it loads the page again.

A server without `version.json` (older firmware-image-server images) still works:
- Its file listing shows which images exist.
- Boards show as *Server has no version info*; nothing is preselected, so pick boards by hand.
- Results are reported as flashed but not verified.
- An unreachable server refuses the update.

## CAN OTA reliability (why an upload needed about 3 attempts)

**Cause:**
- The master wrote the image size to OD `0x2F01` with the default 250 ms SDO timeout.
- On the slave, that write runs `esp_ota_begin(part, size)`. That call erases the whole image range
  *before* the SDO reply goes out, so the first attempt failed with `size_write_failed`.
- The slave still finished the erase. A retry then erased already-blank flash, which often, but not
  always, fit into 250 ms.

**Fixes:**

| Where | Change |
|---|---|
| Slave, `CanOpenOTA.cpp` | `esp_ota_begin(part, OTA_WITH_SEQUENTIAL_WRITES, …)`: each 4 KB sector is erased in `esp_ota_write` just before it is written. The image size is now checked against the partition explicitly. |
| Master, `OtaBinaryReceive.cpp` | The size write waits up to 20 s (`SIZE_WRITE_TIMEOUT_MS`), so slaves with old firmware get through on the first attempt. The limit stays below uc2rest's 30 s per-chunk ACK wait. `size_write_failed` reports the elapsed `ms`. |
| Master, `CANopenModule.cpp` | The SDO and streaming wait loops feed the loop task's 10 s panicking watchdog. |
| ImSwitch | Intermediate failures are reported as `attempt_failed` / `retrying`, not the terminal `error`. One upload at a time (`busy`). The upload baud comes from the live link. |
| uc2rest | Restores the link at its own baud. Skips the DTR/RTS reset when the master ended the session itself. Ready timeout 15 s. |

**Bench results (2026-09-30; CAN HAT master `UC2_canopen_master` + XIAO motor node 12, 880 KB image):**

| Master / slave firmware | Result | Chunk #2 ACK* | Transfer |
|---|---|---|---|
| old / old (baseline) | `size_write_failed` on attempt 1 | — | — |
| new / old | success, 1st attempt | 1254 ms | 41 s, 20.9 KB/s |
| new / new | success, 1st attempt | 746 ms | 48 s, 17.7 KB/s |

\*The master ACKs chunk #1 before pushing it over CAN. The ACK of chunk #2 therefore includes the CRC
and size writes, a fixed 500 ms pause and one chunk over CAN (~200 ms). The size write thus took
~0.5 s against an old slave, even on mostly blank flash. Against a new slave it is ~0 ms. The erase
now happens during the transfer instead (~+35 ms per 4 KB chunk).

**Full `startFirmwareUpdate` runs through ImSwitch on the same bench:**
- Node 12 (CAN, verified by re-scan), then the master (esptool at 921600, reconnect, verified): ~80 s
  in total, twice, both on the first attempt.
- The check after connect reported both boards 20 s after startup.
- A served image corrupted by one byte was rejected by the sha256 check before anything was flashed.

## Still open

- The status lines of an update carry no session id, so a stale `rx_timeout` line could fail the next attempt.
- Check on hardware whether the bus-power FET (GPIO4) drops the slaves while the master is in reset.
- Only lasers are switched off before an update; LED matrices are not.
