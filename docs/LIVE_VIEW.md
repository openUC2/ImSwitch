# Live view: levels, detail window, stream settings

Page `frontend/src/axon/LiveViewControlWrapper.js` with its quick bar, server side
`controllers/LiveViewController.py` and `model/live_levels.py`. Everything here changes the picture on the
screen only: not the camera, not snaps and recordings.

## Quick bar

A row of buttons on the image (`components/LiveViewQuickBar.jsx`): Auto, Follow, histogram, raw or JPEG,
detail window, exposure and gain, light, focus slider, sharpness map, and a note with a reset when the
camera reads out only a part of its sensor. The last button (sliders) chooses which of them are shown; the
choice is kept in this browser.

## Levels and histogram

| Mode | What the browser gets | Levels are applied |
|---|---|---|
| JPEG (default) | 8 bits: the counts between low and high, plus a histogram in counts 2–3 times a second | by the server, before the 8 bits are made |
| Raw ("binary") | 16-bit counts, LZ4 or Zstd | in the browser (WebGL), so a change shows at once |

Because the levels come before the 8 bits, the camera's black level and a dim sample cost nothing in JPEG
either. Levels and histogram are always camera counts, so switching between the modes keeps the
picture. JPEG still removes fine noise; judge single molecules in raw mode or in the detail window.

- **Auto** sets black and white once from the image; **Follow** keeps them at the image's own range
  (0.5 to 99.95 %) while it changes.
- In the **histogram** the two levels are handles to drag, as in Micro-Manager; a double-click on them is Auto.

## Detail window (picture in picture)

A square of the camera image, 256, 512 or 1024 px, at full resolution, with a small picture of the whole field
beside it twice a second. Click or drag in the small picture to move the window. It saves bandwidth
where a 9 megapixel camera goes over Wi-Fi. Measured on a laptop (3000 × 3000, noise, the worst case for
JPEG, per frame):

| Stream | Server time | Size |
|---|---|---|
| whole field, every 4th pixel | 8 ms | 0.4 MB |
| whole field, every pixel | 104 ms | 5.8 MB |
| detail 512 + small picture | 5 ms | 0.2 MB |
| detail 1024 + small picture | 13 ms | 0.7 MB |

A Raspberry Pi has not been measured.

The window is part of the stream only. To make the camera faster, choose a smaller **camera region**
(camera settings, or the STORM page, which gives the region back when you leave it).

## Stream settings

- **Subsampling** is automatic unless set: about 800 streamed pixels along the longer side.
- Stream settings are kept per camera over a restart, in `liveview_streams.json` in the config folder
  (`LiveViewController.KEPT`). The detail window is not kept.

Over HTTP (`setDetectorStreamParameters(detectorName, params)`, POST):

```json
{"auto_contrast": true}
{"auto_contrast": false, "window_low": 100, "window_high": 400}
{"crop_size": 512, "crop_x": 0.5, "crop_y": 0.5}
{"subsampling_factor": 0}
```

`crop_x`/`crop_y` are the centre as a fraction of the frame; `crop_size` 0 is the whole field.

Frames carry in their metadata `view` (the part shown, in camera pixels, and the subsampling), and for the
8-bit streams `levels` and `histogram` (counts); with a detail window now and then `overview` (a small JPEG).

## Stage and focus

Step sizes go down to one motor step of the axis (`getPositionerMotorSteps`, µm). The focus slider on the
image shows the absolute Z in the user frame; its range is the travel of the axis or a window around
the current height, and the stage's limits hold as for every move.
