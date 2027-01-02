import {
  autoWindow,
  ByteCache,
  compositeRGBA,
  cropAt,
  dataUrl,
  describeImage,
  firstView,
  fitView,
  groupByFolder,
  placeOf,
  pickLevel,
  planView,
  readNgff,
  sampleBlock,
  tilesInView,
  viewBudget,
  zoomAt,
} from "./omeZarrModel";

// .zattrs as ImSwitch's storage.py writes it (NGFF 0.4, omero window = full uint16 range)
const attrs = {
  multiscales: [
    {
      axes: [
        { name: "t", type: "time" },
        { name: "c", type: "channel" },
        { name: "z", type: "space", unit: "micrometer" },
        { name: "y", type: "space", unit: "micrometer" },
        { name: "x", type: "space", unit: "micrometer" },
      ],
      datasets: [0, 1, 2].map((i) => ({
        path: String(i),
        coordinateTransformations: [{ type: "scale", scale: [1, 1, 2, 0.5 * 2 ** i, 0.5 * 2 ** i] }],
      })),
    },
  ],
  omero: {
    channels: [
      { label: "LED", color: "FFFFFF", window: { start: 0, end: 65535 } },
      { label: "LASER", color: "FFFFFF", window: { start: 0, end: 65535 } },
    ],
  },
};
const shapes = [
  [2, 2, 3, 900, 1200],
  [2, 2, 3, 450, 600],
  [2, 2, 3, 225, 300],
];

test("describes an ImSwitch image: sizes, pyramid factors, pixel size, channels", () => {
  const img = describeImage(readNgff(attrs), shapes, "uint16");
  expect(img.sizes).toEqual({ t: 2, c: 2, z: 3, y: 900, x: 1200 });
  expect(img.levels.map((l) => l.factor)).toEqual([1, 2, 4]);
  expect(img.pixelSize).toBe(0.5);
  expect(img.unit).toBe("micrometer");
  // all-white omero colours on two channels -> distinct colours; full-range window -> auto
  expect(img.channels[0].rgb).not.toEqual(img.channels[1].rgb);
  expect(img.channels.map((c) => [c.label, c.auto])).toEqual([["LED", true], ["LASER", true]]);
});

test("a stored contrast window that is not the full range is kept", () => {
  const ms = { ...attrs.multiscales[0], datasets: attrs.multiscales[0].datasets.slice(0, 1) };
  const a = { multiscales: [ms], omero: { channels: [{ label: "x", color: "00FF00", window: { start: 10, end: 300 } }] } };
  const img = describeImage(readNgff(a), [[1, 1, 1, 10, 10]], "uint16");
  expect(img.channels[0]).toMatchObject({ start: 10, end: 300, auto: false, rgb: [0, 255, 0] });
});

test("recognises plates, wells and NGFF 0.5 nesting", () => {
  expect(readNgff({ plate: { wells: [{ path: "A/1" }, { path: "B/2" }] } })).toEqual({
    kind: "plate",
    wells: ["A/1", "B/2"],
  });
  expect(readNgff({ well: { images: [{ path: "0" }] } })).toEqual({ kind: "well", images: ["0"] });
  expect(readNgff({ ome: attrs }).kind).toBe("image");
  expect(readNgff({}).kind).toBe("unknown");
});

test("picks the coarsest level that is not magnified on screen", () => {
  const levels = [{ factor: 1 }, { factor: 2 }, { factor: 4 }, { factor: 8 }];
  expect(pickLevel(levels, 2)).toBe(0);
  expect(pickLevel(levels, 1)).toBe(0);
  expect(pickLevel(levels, 0.5)).toBe(1);
  expect(pickLevel(levels, 0.3)).toBe(1);
  expect(pickLevel(levels, 0.01)).toBe(3);
});

test("only the chunks under the canvas are requested, edge chunks clipped", () => {
  const level = { shape: [1, 1, 1, 900, 1200], factor: 1 };
  // whole image visible
  expect(tilesInView(level, [300, 400], { x: 0, y: 0, zoom: 0.5 }, 600, 450)).toHaveLength(9);
  // top-left 300x400 window at zoom 1 touches exactly one chunk
  expect(tilesInView(level, [300, 400], { x: 0, y: 0, zoom: 1 }, 399, 299)).toEqual([
    { ty: 0, tx: 0, y0: 0, x0: 0, h: 300, w: 400 },
  ]);
  // level 1 of the same image, last chunk is narrower than the chunk size
  const l1 = { shape: [1, 1, 1, 450, 600], factor: 2 };
  const tiles = tilesInView(l1, [256, 256], { x: 0, y: 0, zoom: 0.5 }, 600, 450);
  expect(tiles.at(-1)).toEqual({ ty: 1, tx: 2, y0: 256, x0: 512, h: 194, w: 88 });
});

test("zooming keeps the point under the cursor fixed", () => {
  const v = zoomAt({ x: 100, y: 50, zoom: 1 }, 200, 100, 2);
  expect(v.zoom).toBe(2);
  expect(v.x + 200 / v.zoom).toBeCloseTo(300);
  expect(v.y + 100 / v.zoom).toBeCloseTo(150);
});

test("auto contrast ignores a few hot pixels", () => {
  const data = new Uint16Array(10000).map((_, i) => 10 + (i % 30));
  data[5] = 60000;
  const w = autoWindow(data);
  expect(w.start).toBe(10);
  expect(w.end).toBe(39);
  expect(w.max).toBe(60000);
});

test("channels are windowed and added in their colours", () => {
  const out = new Uint8ClampedArray(2 * 4);
  compositeRGBA(
    [new Uint16Array([10, 20]), new Uint16Array([0, 100])],
    [
      { visible: true, rgb: [0, 255, 0], start: 10, end: 20 },
      { visible: true, rgb: [255, 0, 255], start: 0, end: 100 },
    ],
    out,
  );
  expect([...out]).toEqual([0, 0, 0, 255, 255, 255, 255, 255]);
});

test("images are grouped per run, newest first, and named after what they show", () => {
  const scan = "/ExperimentController/20261222_095855";
  const area = `${scan}/20261222_095855_slidescan0_0_slidescan_0_Slide-2`;
  const groups = groupByFolder([
    { name: "b.ome.zarr", folder: "/recordings/old", path: "/recordings/old/b.ome.zarr", modifiedTime: 1 },
    { name: "stitched.ome.tif", folder: area, path: `${area}/stitched.ome.tif`, modifiedTime: 9 },
    { name: "flatfield.ome.tif", folder: `${scan}/flatfield_LED`, path: `${scan}/flatfield_LED/flatfield.ome.tif`, modifiedTime: 3 },
    { name: "20261222_095855_slidescan0_0_slidescan_0_Slide-10.ome.zarr", folder: scan, path: `${scan}/a.ome.zarr`, modifiedTime: 4 },
  ]);
  expect(groups.map((g) => g.folder)).toEqual([scan, "/recordings/old"]);
  expect(groups[0].items.map((d) => d.label)).toEqual(["Slide-2", "Slide-10", "flatfield_LED/flatfield"]);
  expect(groups[1].items.map((d) => d.label)).toEqual(["b"]);
});

test("an image is found under its run by its path alone", () => {
  const run = "/ExperimentController/20261222_095855";
  // a scan whose name ends in a digit, second time point
  expect(placeOf({ folder: run, name: "20261222_095855_day20_1_day2_0_Area_1.ome.zarr" })).toEqual({ folder: run, label: "Area_1 t1" });
  expect(placeOf({ folder: "/Aufgaben/20261118_214930_job", name: "ra_0000_img.ome.tif" })).toEqual({
    folder: "/Aufgaben/20261118_214930_job",
    label: "ra_0000_img",
  });
  expect(placeOf({ folder: "/ArkitektController", name: "20261115_151029_tile_scan.ome.zarr" })).toEqual({
    folder: "/ArkitektController",
    label: "20261115_151029_tile_scan",
  });
});

test("data URLs are built below /imswitch/data exactly once", () => {
  expect(dataUrl("http://pi", 80, "/Aufgaben/run/a.ome.zarr/")).toBe("http://pi:80/imswitch/data/Aufgaben/run/a.ome.zarr");
  expect(dataUrl("http://pi", 80, "/imswitch/data/x.zarr")).toBe("http://pi:80/imswitch/data/x.zarr");
  expect(dataUrl("http://pi", 80, "http://other/x.zarr")).toBe("http://other/x.zarr");
  // a TIFF is read through the server's zarr view of the file
  expect(dataUrl("http://pi", 80, "/run/a.ome.tif")).toBe("http://pi:80/imswitch/api/FileManager/tiffzarr/run/a.ome.tif");
});

test("the preview crop sits at the view centre and stays inside the image", () => {
  const view = { x: 100, y: 50, zoom: 2 }; // canvas 400 x 300 shows image x 100..300, y 50..200
  expect(cropAt(view, 400, 300, 64, 1000, 800)).toEqual({ x0: 168, y0: 93, w: 64, h: 64, cx: 200, cy: 125 });
  expect(cropAt({ x: -500, y: -500, zoom: 1 }, 400, 300, 256, 1000, 800)).toMatchObject({ x0: 0, y0: 0 });
  expect(cropAt(view, 400, 300, 512, 300, 200)).toMatchObject({ x0: 0, y0: 0, w: 300, h: 200 }); // image smaller
});

describe("a whole slide (46080 x 43008 px, 6 GB)", () => {
  const slide = (...factors) =>
    factors.map((factor) => ({ factor, shape: [3, Math.ceil(43008 / factor), Math.ceil(46080 / factor)] }));
  const chunks = () => [512, 512];
  const pixels = (layer) => layer.tiles.reduce((n, tile) => n + tile.w * tile.h, 0);
  const budget = viewBudget(3, "uint8");
  const [W, H] = [3000, 1600]; // a large screen
  const at = (levels, zoom) => {
    const view = { zoom, x: 23040 - W / zoom / 2, y: 21504 - H / zoom / 2 };
    return planView(levels, chunks, view, W, H, budget);
  };

  test("opens from its small overview, never from the full resolution", () => {
    const plan = planView(slide(1, 16), chunks, fitView(46080, 43008, W, H), W, H, budget);
    expect(plan.partial).toBe(false);
    expect(plan.layers.map((l) => l.level)).toEqual([1]);
    expect(firstView({ x: 46080, y: 43008 }, slide(1, 16), W, H, budget)).toEqual(fitView(46080, 43008, W, H));
  });

  test("a level that is too much to load gives way to the next coarser one", () => {
    // at 1:8 the full resolution would be 300 megapixels
    expect(at(slide(1, 16), 1 / 8).layers.map((l) => l.level)).toEqual([1]);
    expect(at(slide(1, 2, 4, 16), 1 / 3.9).layers.map((l) => l.level)).toEqual([3, 1]);
    // zoomed in, the full resolution is drawn over the overview
    expect(at(slide(1, 16), 1 / 2).layers.map((l) => l.level)).toEqual([1, 0]);
    [1 / 30, 1 / 8, 1 / 3, 1 / 2, 1, 4].forEach((zoom) =>
      at(slide(1, 2, 4, 8), zoom).layers.forEach((layer) => expect(pixels(layer)).toBeLessThanOrEqual(budget)),
    );
  });

  test("a file without small levels shows its middle, and opens zoomed in", () => {
    const plan = at(slide(1), 1 / 28);
    expect(plan.partial).toBe(true);
    expect(pixels(plan.layers[0])).toBeLessThanOrEqual(budget);
    expect(pixels(plan.layers[0])).toBeGreaterThan(0.8 * budget);
    const { tx, ty } = plan.layers[0].tiles[0];
    expect(Math.abs(tx - 45) + Math.abs(ty - 42)).toBeLessThanOrEqual(2);

    const view = firstView({ x: 46080, y: 43008 }, slide(1), W, H, budget);
    expect(planView(slide(1), chunks, view, W, H, budget).partial).toBe(false);
    expect(view.x + W / view.zoom / 2).toBeCloseTo(23040);
  });

  test("the contrast is chosen from the middle, not from all of it", () => {
    expect(sampleBlock([43008, 46080])).toEqual({ y0: 20480, y1: 22528, x0: 22016, x1: 24064 });
    expect(sampleBlock([100, 3000])).toEqual({ y0: 0, y1: 100, x0: 476, x1: 2524 });
  });
});

test("fewer pixels at once when each takes more memory", () => {
  expect(viewBudget(3, "uint8")).toBe(48e6);
  expect(viewBudget(4, "uint16")).toBe(25e6);
  expect(viewBudget(1, "float32")).toBe(48e6);
  expect(viewBudget(3, "|u1")).toBeLessThanOrEqual(48e6);
});

test("the cache forgets what was not asked for longest, and never what just came", () => {
  const cache = new ByteCache(100);
  cache.set("a", 1, 40);
  cache.set("b", 2, 40);
  expect(cache.get("a")).toBe(1); // now b is the oldest
  cache.set("c", 3, 40);
  expect(["a", "b", "c"].map((k) => cache.get(k))).toEqual([1, undefined, 3]);
  cache.set("a", 9, 10); // replaced: counted once
  expect(cache.bytes).toBe(50);
  cache.set("huge", 4, 500);
  expect(cache.get("huge")).toBe(4);
  cache.clear();
  expect(cache.get("huge")).toBeUndefined();
});

test("a colour slide keeps its colours: r, g and b are not stretched one by one", () => {
  const ms = { ...attrs.multiscales[0], datasets: attrs.multiscales[0].datasets.slice(0, 1) };
  const rgb = ["FF0000", "00FF00", "0000FF"].map((color, i) => ({
    label: `LED_rgb_${"rgb"[i]}`, color, window: { start: 0, end: 255 },
  }));
  const img = describeImage(readNgff({ multiscales: [ms], omero: { channels: rgb } }), [[1, 3, 1, 10, 10]], "uint8");
  expect(img.colour).toBe(true);
  expect(img.channels.map((c) => [c.start, c.end, c.auto])).toEqual([[0, 255, false], [0, 255, false], [0, 255, false]]);
  // three fluorescence channels in the same colours, 16 bit: each gets its own contrast
  const fluor = describeImage(readNgff({ multiscales: [ms], omero: { channels: rgb } }), [[1, 3, 1, 10, 10]], "uint16");
  expect(fluor.colour).toBe(false);
});
