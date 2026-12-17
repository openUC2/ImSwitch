# SMLM / STORM: recording every frame and localizing while recording

Blinking and fluctuation data (dSTORM, PALM, PAINT, SOFI, SRRF) need every frame the camera
delivers. This page says how ImSwitch records them, how the STORM app localizes on the fly, how
webSMLM checks the result, and what still has to be tried on hardware.

**State, 2026-12-17:** recording and live localization were tested with the virtual SMLM microscope, with
unit tests and in the dark with a Tucsen Libra 16 on a Raspberry Pi 5. Drift correction, focus keeping,
the test frames and the report have only seen simulated data so far; see
[Trying it on hardware](#trying-it-on-hardware).

## Recording every frame

`model/io/burst.py` (`BurstRecorder`) takes each frame in the camera SDK's own callback, queues it in
RAM and writes it on its own thread. The live view keeps running next to it. Three ways lead there:

| Where | How |
|---|---|
| Live View → Capture → Record | format "TIFF (every frame)" or "ZARR (every frame)"; ends with Stop or the auto-stop time |
| Multi-dimensional acquisition → Time | period "0 (max speed)", then **Frames**, **Time** or **Until stopped**; needs one position, one plane and one channel. The light stays on during the burst |
| STORM / SMLM app | the same recorder, with localization |

With several positions, planes or channels, period 0 and "Frames" work as before: one image after the
other, as fast as the stage and the light allow. "Time" and "Until stopped" are refused then.

All three show frames, frames per second and lost frames. Lost frames are counted in two places:

- **camera**: a gap in the camera's frame numbers; USB, the SDK's queue or the CPU was too slow;
- **disk**: the RAM queue (half of the free memory) was full; the disk was too slow for too long.

A burst stops by itself when less than 2 GB of disk space are left.

How to get more frames per second: shorter exposure, fewer rows (camera region in the STORM app;
`setDetectorROI`), OME-TIFF instead of OME-Zarr (which compresses), and an SSD instead of the SD card.
Data rate = width × height × 2 bytes × fps: 512² at 100 fps is 52 MB/s, 2048² at 40 fps 336 MB/s.

What the drivers do while a frame tap is set (`setFrameTap`; the stream restarts once at the start and
once at the end):

| Camera | Normal live view | Burst |
|---|---|---|
| HIK | newest image only, 2 SDK buffers | one by one, about 256 MB of SDK buffers (4–400) |
| Toupcam | SDK's default queues | both SDK frame queues about 256 MB (4–1024 frames); frames the SDK dropped are in the camera status |
| Tucsen | 10 buffers | about 256 MB (10–1000 buffers); the 8-bit frame index is unwrapped, so gaps show |
| others | | without a per-frame callback the camera is polled, which may miss frames |

## The STORM / SMLM app

`controllers/STORMReconController.py`, page `frontend/src/components/storm/`. Switch it on in the App
Manager. It records until stopped, for a number of frames or for a time, and localizes meanwhile
(`model/smlm.py`, numpy and OpenCV):

1. difference-of-Gaussians band-pass, local maxima above `threshold` × noise;
2. Gaussian maximum-likelihood fit with sCMOS read noise (Huang 2013) of all blinks of a block of
   frames at once, or the faster phasor fit (Martens 2018);
3. rendering on a fine pixel grid, plus localizations per frame, precision, photons and PSF width
   over time.

**Who localizes during the run** chooses who does it: nobody (only record, the least work for the
computer), ImSwitch (as above), webSMLM in the browser, or both. With "nobody" and with webSMLM alone
ImSwitch records the frames and saves no localizations (`process_locally: false`). Every recording can
be localized later, see [Afterwards](#afterwards).

The **camera region** (512², 256², … or drawn on a map of the sensor) belongs to this page: leaving it
gives the camera back its region from before, after the end of a run that is still going on
(`restoreSTORMRegion`). The live view with its levels and histogram is the same as everywhere
(`docs/LIVE_VIEW.md`).

The page also has the lights, the XYZ stage with a focus slider, and the load of the computer: CPU,
memory, and how long the disk lasts at this frame size and rate.

### Setting up with test frames

**Test frames** switches the ticked lights on for a few frames only, fits them and puts the lights back
as they were. The picture shows the spots found; below are photons, precision and width, and hints
in words (too dense, too dark, saturated, out of focus). Threshold and PSF width are suggested from the
frames. Changed settings are tried on the same frames, without more light. "Use these settings"
takes them over for the run. Nothing is saved.

### At the end of a run

**Lights off when done** (on by default, `lights_off_after`) switches all lights off when the run ends:
after its frames or time, by Stop, or by an error. If ImSwitch itself dies, they stay as they are.

### Drift and focus during a run

- **Drift** (`model/smlm_drift.py`, `DriftTracker`): every few hundred localizations are laid over a blurred
  picture of all earlier ones and shifted until they fit; a step takes some 10 ms. The live
  reconstruction is drawn with the drift taken out (`correct_drift`, on by default). `_locs.csv` keeps the
  measured positions, `_drift.csv` has what to subtract (nm over frames). An estimate counts only when
  two independent halves of the localizations agree; until then the last one holds.
- **Follow the focus** (off by default, `focus: {every_s, step_um, limit_um}`, `model/smlm_focus.py`): when the
  median width of the blinks has grown, Z goes one step below and above, and to the minimum of the
  parabola through the three widths. It needs no extra camera or laser, and **it moves Z by itself**:
  at most `limit_um` (3 µm) from the start, within the stage's limits. With too few molecules it
  goes back to where the check began. It needs Z steps well below the depth of focus
  (`getPositionerMotorSteps`).

Localizing runs on its own thread. When it is slower than the camera it leaves frames out and says
so; the recording never waits for it. A 256² frame with five blinks takes about 1.3 ms on a laptop;
a Raspberry Pi has not been measured.

What the numbers tell during a run:

- **Localizations per frame** falling: dyes bleach or stay dark; add activation light. Very many:
  blinks overlap, so use more excitation or less activation.
- **PSF width** growing: the focus drifts.
- **Precision / photons**: right only with the camera's real gain (electrons per ADU) and offset in
  the analysis settings. The offset is estimated from the first frame when left empty.

Not in it: 3D, multi-emitter fits, linking of blinks over frames. Do these afterwards with the CSV
(ThunderSTORM columns; Picasso and webSMLM read it too).

Files in `<data>/STORMController/<time>_<name>/`: raw frames (`.ome.tiff` or `.ome.zarr`),
`_frames.csv` (camera frame numbers and times), `_locs.csv`, `_drift.csv`, `_reconstruction.ome.tiff`,
`_storm.json` (settings and result).

Endpoints: AGENTS.md §4.12.

## Afterwards

The tab **Recordings** lists the runs on the disk.

- **Localize again** plays a recording to ImSwitch, to webSMLM or to both, with every frame, as fast as
  they can follow (`startSTORMReanalysis`). Light and camera stay off. New results go into
  `analysis_<date>/` next to the raw frames, which stay as they are.
- **Quality, drift** (`analyseSTORMRun`) measures a run in some seconds to a minute: localizations per frame
  and fading, photons, precision, width over time (focus), drift, resolution (FRC) before and after the
  correction, and in words what limits the run. It writes `_quality.png`, `_quality.json`, `_drift.csv`,
  `_corrected.csv` and `_corrected.ome.tiff` beside the table.

For many recordings at once, also from other software (any CSV with ThunderSTORM's column names, or raw
`.ome.tiff` stacks, which are localized first):

```bash
python -m imswitch.imcontrol.model.smlm_report /path/to/recordings --out report --corrected
```

`report/index.html` shows all runs in one file to pass on, `runs.csv` has the numbers. Nothing in the
recordings is changed. Raw stacks need the pixel size where the file does not say it (`--pixel-nm`).

The drift for this is measured by `overlap_drift`, which follows the idea of COMET (Reinkensmeier,
Aufmkolk, Farabella, Egner, Bates, bioRxiv 2026, doi 10.64898/2026.03.27.714864): the true drift is the one
that makes the localizations overlap best, over pairs of localizations, with a Gaussian that gets narrower
from round to round. It is written from the paper's description, not from its code, and runs on the
CPU; start value, thinning of the pairs and interpolation are ours. For the authors' own version take
`_locs.csv` to <https://smlm.tools>.

On simulated runs it found drifts of 340 and 450 nm to within a few nm and brought the FRC resolution
from about 160 to 20–26 nm. Real data has not been tried.

## Cross-check with webSMLM

[webSMLM](https://github.com/HohlbeinLab/webSMLM) (Johannes Hohlbein, MIT) analyses SMLM data in the
browser with its own detection and fits. A pinned, unmodified copy (v0.13.7) is in
`frontend/public/websmlm/`. "Localize with: webSMLM" or "Both" in the STORM app opens it in its own tab, sets pixel
size, gain, offset and PSF width, and connects it to `/imswitch/ws/websmlm`
(`model/websmlm.py`). It then gets the running acquisition as ImageJ-TIFF chunks of 32 frames. The
app shows its localizations per frame next to ImSwitch's own. Two independent analyses that agree
say more about the data than one.

- Frames for webSMLM that do not fit in 64 MB of waiting chunks are left out and counted. The
  recording does not notice. Localize the recording again to have webSMLM take every frame; that waits
  up to a minute for the page and ends with a message when none is open.
- The whole rate goes over the network: 256² at 100 fps is 13 MB/s, 512² at 100 fps 52 MB/s. Over
  Wi-Fi use a small region.
- One page at a time; the last one to connect gets the frames.
- webSMLM marks its live input as experimental, and its answers hold no localization counts. The
  panel therefore reads them from the page, which an update of webSMLM can break
  (`frontend/public/websmlm/README.md` lists what the panel relies on).

## The virtual SMLM microscope

```bash
python -m imswitch --no-ssl --http-port 8001 --config-file ~/ImSwitchConfig/imcontrol_setups/example_virtual_smlm.json
```

Blinking dyes on filaments (`model/managers/rs232/virtual_smlm.py`; 256², 100 nm pixels, up to
100 fps at 10 ms). It reacts like a sample: the 640 laser makes blinks brighter and shorter, the 405
laser brings dyes back, dyes bleach, Z defocuses, XY moves. The lasers are off at the start, so switch
the 640 laser on (1000) first. The virtual camera has 0.5 electrons per ADU. The setup's `smlm` block
takes the values listed in `DEFAULTS` of that file.

The normal live view is a subsampled 8-bit picture and shows dim blinks badly, as it does for a real
camera. Click "Auto" in the live view, open the detail window, or use "Latest frame".

## Trying it on hardware

Start with the light off, then with low power.

1. Live View → Record, 10 s at a short exposure. Compare fps with the camera's data sheet and look at
   "lost". If frames are lost at the camera, note resolution, exposure and the log lines about SDK
   buffers.
2. The same with a small region (STORM app → camera region). On the **Tucsen** the region
   has the right size and speed (Libra 16: 512² at 94 fps); check with a sample that the picture is the
   part you expect.
3. Open the file in Fiji; the number of images must match.
4. Multi-dimensional acquisition, one position, period 0, "Until stopped"; click Stop and check that
   the light goes off and the file opens.
5. STORM app with beads or dim blinking dyes; set gain and offset from the data sheet, then "Test frames".
6. Beads on the coverslip for 15 minutes with "Follow the focus" off, then with it on. "Quality, drift"
   shows the drift of the stand and whether the width stays. Watch the first checks: Z must move by
   no more than the step set.

Tucsen Libra 16, measured in the dark:

- 3000 × 3000 (3.76 µm pixels) without binning, 1500 × 1500 with 2 × 2.
- The gain is a mode, 0 to 3.
- One step of black level is about 50 counts. The setup's `blacklevel: 100` therefore puts the dark level
  at 5000; the camera's default is 8 (400 counts).
- The SDK keeps its settings in an XML file in the folder ImSwitch was started in, so a value that the
  setup does not set can differ between a checkout and the container.

Vendor specifics to watch: HIK (does the SDK accept the number of buffers and the "one by one"
strategy), Toupcam (queue options accepted), Tucsen (frame index counts by one per frame).

## Open

- Active correction of X and Y drift by the stage: not built. Correcting the positions afterwards is
  exact as long as the molecules stay in the region; a step of the XY motors is larger than the
  precision of a localization.
- Steering the 405 nm laser from the localization rate: not built. Raising laser power by software
  needs a decision on laser, maximum, ramp and who switches it on.
- webSMLM upstream: localization counts in the answers and connecting by URL parameter would replace
  the panel's reading of the page.
- The bundled `controllers/microEye/` is no longer used by anything in ImSwitch; drop it?
