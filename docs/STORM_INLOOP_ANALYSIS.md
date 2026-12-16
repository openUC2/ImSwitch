# SMLM / STORM: recording every frame and localizing while recording

Blinking and fluctuation data (dSTORM, PALM, PAINT, SOFI, SRRF) need every frame the camera
delivers. This page says how ImSwitch records them, how the STORM app localizes on the fly, how
webSMLM checks the result, and what still has to be tried on hardware.

**State, 2026-12-16:** tested with the virtual SMLM microscope, with unit tests and in the dark with a
Tucsen Libra 16 on a Raspberry Pi 5. Not yet tried with blinking dyes or with a HIK or Toupcam
camera; see [Trying it on hardware](#trying-it-on-hardware).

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

**Localize with** chooses who does it: ImSwitch (as above), webSMLM in the browser, or both. With webSMLM
alone ImSwitch records the frames and saves no localizations (`process_locally: false`).

The live view shows only the camera region that is read out; a small map in its corner shows where that
lies on the sensor. **Auto contrast** (JPEG stream) spreads the 16-bit values over the 8 bits of the
preview (`auto_contrast` in `setStreamParameters`); without it, values below some 100 counts look black.

Localizing runs on its own thread. When it is slower than the camera it leaves frames out and says
so; the recording never waits for it. A 256² frame with five blinks takes about 1.3 ms on a laptop;
a Raspberry Pi has not been measured.

What the numbers tell during a run:

- **Localizations per frame** falling: dyes bleach or stay dark; add activation light. Very many:
  blinks overlap, so use more excitation or less activation.
- **PSF width** growing: the focus drifts.
- **Precision / photons**: right only with the camera's real gain (electrons per ADU) and offset in
  the analysis settings. The offset is estimated from the first frame when left empty.

Not in it: drift correction, 3D, multi-emitter fits, linking of blinks over frames. Do these
afterwards with the CSV (ThunderSTORM columns; Picasso and webSMLM read it too).

Files in `<data>/STORMController/<time>_<name>/`: raw frames (`.ome.tiff` or `.ome.zarr`),
`_frames.csv` (camera frame numbers and times), `_locs.csv`, `_reconstruction.ome.tiff`,
`_storm.json` (settings and result).

Endpoints: AGENTS.md §4.12.

## Cross-check with webSMLM

[webSMLM](https://github.com/HohlbeinLab/webSMLM) (Johannes Hohlbein, MIT) analyses SMLM data in the
browser with its own detection and fits. A pinned, unmodified copy (v0.13.7) is in
`frontend/public/websmlm/`. "Localize with: webSMLM" or "Both" in the STORM app opens it in its own tab, sets pixel
size, gain, offset and PSF width, and connects it to `/imswitch/ws/websmlm`
(`model/websmlm.py`). It then gets the running acquisition as ImageJ-TIFF chunks of 32 frames. The
app shows its localizations per frame next to ImSwitch's own. Two independent analyses that agree
say more about the data than one.

- Frames for webSMLM that do not fit in 64 MB of waiting chunks are left out and counted. The
  recording does not notice.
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
camera. Switch on "Auto contrast" in the STORM app, or use "Latest frame".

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
5. STORM app with beads or dim blinking dyes; set gain and offset from the data sheet.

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

- Steering the 405 nm laser from the localization rate: not built. Raising laser power by software
  needs a decision on laser, maximum, ramp and who switches it on.
- webSMLM upstream: localization counts in the answers and connecting by URL parameter would replace
  the panel's reading of the page.
- The bundled `controllers/microEye/` is no longer used by anything in ImSwitch; drop it?
