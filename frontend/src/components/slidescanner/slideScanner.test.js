import { tissueAreaPoints } from "../../axon/tissueAreas";
import {
  asDetection,
  calibrationTargets,
  detectRequest,
  formatBytes,
  formatSeconds,
  formatUm,
  foundFromDetection,
  freeAfter,
  manualSection,
  panBox,
  placeOn,
  planRequest,
  prescanObjective,
  prescanRequest,
  scanObjective,
  labelAt,
  slideView,
  slotAt,
  slotRect,
  turnPoint,
  turnRect,
  unionRect,
  zoomBox,
} from "./slideScanner";

const SLOTS = [1, 2, 3, 4].map((k) => ({
  slot: k,
  x: 18400 + 30000 * (k - 1),
  y: 40600,
  width: 27000,
  height: 74000,
}));
const OBJECTIVES = {
  current: 1,
  slots: [
    { slot: 0, name: "4x", magnification: 4, fov: { x: 3000, y: 2200 } },
    { slot: 1, name: "20x", magnification: 20, fov: { x: 600, y: 450 } },
  ],
};
const SLIDES = [
  { slot: 3, name: "K-0413", scan: true },
  { slot: 1, name: "K-0412", scan: true },
  { slot: 2, name: "", scan: false },
];

test("tray geometry: the slots' rectangle and the slot under a point", () => {
  expect(unionRect(SLOTS.slice(0, 2), 2000)).toEqual({
    minX: 2900,
    maxX: 63900,
    minY: 1600,
    maxY: 79600,
  });
  expect(slotAt(SLOTS, 50000, 10000).slot).toBe(2);
  expect(slotAt(SLOTS, 33000, 40000)).toBeNull(); // between slots 1 and 2
});

test("the tray map turned round: points about the tray centre, labels upright", () => {
  const box = unionRect(SLOTS, 2000);
  const p = { x: 10000, y: 5000 };
  expect(turnPoint(p, box, 0)).toBe(p);
  expect(turnPoint({ x: box.minX, y: box.minY }, box, 180)).toEqual({ x: box.maxX, y: box.maxY });
  expect(turnPoint(turnPoint(p, box, 180), box, 180)).toEqual(p); // a click comes back
  const r = slotRect(SLOTS[0]);
  expect(labelAt(r, 1000, 0)).toEqual({ x: r.minX, y: r.minY - 1000 });
  const label = labelAt(r, 1000, 180);
  expect(label.transform).toBe(`rotate(180 ${label.x} ${label.y})`);
  // on the turned map the label still sits 1000 µm above the slot's top left corner as seen
  const seenLabel = turnPoint(label, box, 180);
  const seenSlot = turnPoint({ x: r.maxX, y: r.maxY }, box, 180);
  expect(seenLabel).toEqual({ x: seenSlot.x, y: seenSlot.y - 1000 });
});

test("prescan with the widest objective over the slides to scan, lit as chosen", () => {
  const lens = prescanObjective(OBJECTIVES);
  expect(lens.name).toBe("4x");
  const req = prescanRequest(SLOTS, SLIDES, lens, OBJECTIVES.current, {
    name: "LED",
    intensity: 300,
  });
  expect(req).toMatchObject({ minX: 4900, maxX: 91900, dx: 2700, dy: 1980, objectiveSlot: 0 });
  expect(req).toMatchObject({ illumination: "LED", intensity: 300 });
  expect(prescanRequest(SLOTS, SLIDES, lens, 0, { name: "LED", intensity: 0 })).not.toHaveProperty(
    "illumination",
  );
});

test("tissue is searched on the slides to scan, tiled for the scanning objective", () => {
  const lens = scanObjective(OBJECTIVES, 1);
  const req = detectRequest(SLOTS, SLIDES, lens.fov, 0.1);
  expect(req.slides.map((s) => s.id)).toEqual(["slot1", "slot3"]);
  expect(req).toMatchObject({ fovX: 600, fovY: 450, overlap: 0.1, includeOverview: true });
  expect(scanObjective(OBJECTIVES, 7).name).toBe("20x"); // unknown slot: highest magnification
});

test("a new detection keeps switched-off sections off and hand-drawn areas", () => {
  const first = foundFromDetection({
    slides: [{ id: "slot1", regions: [{ id: "tissue1" }, { id: "tissue2" }], blank: { x: 1, y: 2 } }],
  });
  first[1].sections[1].enabled = false;
  first[1].sections.push(manualSection(first, SLOTS[0], { x: 9000, y: 50000 }, { x: 6000, y: 20000 }));
  first[4] = { sections: [manualSection({}, SLOTS[3], { x: 100000, y: 5000 }, { x: 101000, y: 6000 })] };
  const again = foundFromDetection(
    { slides: [{ id: "slot1", regions: [{ id: "tissue1" }, { id: "tissue2" }] }] },
    first,
  );
  expect(again[1].sections.map((s) => [s.id, s.enabled])).toEqual([
    ["tissue1", true],
    ["tissue2", false],
    ["area1", true],
  ]);
  expect(again[1].sections[2].bounds).toEqual({ minX: 6000, maxX: 9000, minY: 20000, maxY: 50000 });
  expect(again[4].sections).toHaveLength(1); // slot not searched again: its area stays
});

test("the plan sends switched-on sections of ticked slides only", () => {
  const found = {
    1: {
      blank: { x: 5, y: 6, clearanceUm: 900 },
      sections: [
        { id: "tissue1", enabled: true, tiles: [{ x: 1, y: 2 }], focusPoints: [{ x: 1, y: 2 }] },
        { id: "tissue2", enabled: false, tiles: [] },
        { id: "area1", manual: true, enabled: true, bounds: { minX: 0, maxX: 1, minY: 0, maxY: 1 } },
      ],
    },
    2: { sections: [{ id: "tissue1", enabled: true, tiles: [] }] }, // slot 2 not ticked
    3: { sections: [{ id: "tissue1", enabled: false }] }, // nothing on: slide left out
  };
  const req = planRequest(SLIDES, found, { objectiveSlot: 1 });
  expect(req.slides).toHaveLength(1);
  const [slide] = req.slides;
  expect(slide).toMatchObject({ slot: 1, name: "K-0412", blank: { x: 5, y: 6 } });
  expect(slide.sections.map((s) => s.id)).toEqual(["tissue1", "area1"]);
  expect(slide.sections[1].tiles).toEqual([]); // a drawn area is tiled by the backend
  expect(req.profile).toEqual({ objectiveSlot: 1 });
});

test("a drawn area ends at the edge of its slide and gets a name of its own", () => {
  const area = manualSection({}, SLOTS[0], { x: 30000, y: 1000 }, { x: 40000, y: 5600 });
  expect(area).toMatchObject({
    id: "area1",
    bounds: { minX: 30000, maxX: 31900, minY: 3600, maxY: 5600 },
    areaMm2: 3.8,
  });
  // area1 was deleted: the next one is not taken for the last
  const found = { 1: { sections: [{ id: "area2", manual: true }] } };
  expect(manualSection(found, SLOTS[0], { x: 6000, y: 6000 }, { x: 7000, y: 7000 }).id).toBe("area3");
});

const FOUND = {
  1: {
    blank: { x: 20000, y: 70000 },
    sections: [
      {
        id: "tissue1", enabled: true, tiles: [{ x: 12000, y: 23000 }], areaMm2: 24,
        bounds: { minX: 10000, maxX: 14000, minY: 20000, maxY: 26000 },
        outlines: [[[10000, 20000], [14000, 20000], [14000, 26000], [10000, 26000]]],
        focusPoints: [{ x: 10500, y: 21000 }, { x: 12500, y: 23500 }],
      },
      {
        id: "area1", manual: true, enabled: true, areaMm2: 9,
        bounds: { minX: 12000, maxX: 15000, minY: 22000, maxY: 25000 },
      },
    ],
  },
};
const slide = (patch) => ({ slot: 1, name: "K-0412", scan: true, ...patch });
const planned = (patch, focus) =>
  planRequest([slide(patch)], FOUND, {}, SLOTS, focus).slides[0].sections;

test("the ROI of a slide: tissue and drawn areas, drawn areas only, the whole slide", () => {
  expect(planned({}).map((s) => s.id)).toEqual(["tissue1", "area1"]);
  expect(planned({ roi: "own" }).map((s) => s.id)).toEqual(["area1"]);
  const [whole] = planned({ roi: "whole" });
  expect(whole).toMatchObject({
    id: "whole", tiles: [], bounds: { minX: 5900, maxX: 30900, minY: 4600, maxY: 76600 },
  });
  // both are focused where there is tissue, not on bare glass
  expect(whole.focusPoints).toHaveLength(2);
  expect(planned({ roi: "own" })[0].focusPoints).toEqual([{ x: 12500, y: 23500 }]);
});

test("a slide focused on its own sends its Z with the plan", () => {
  const focus = { 1: { z: 5512.4, objectiveSlot: 0, at: 1 }, 2: { z: 1, objectiveSlot: 0 } };
  const [first] = planRequest([slide()], FOUND, {}, SLOTS, focus).slides;
  expect(first.focus).toEqual({ z: 5512.4, objectiveSlot: 0 });
  expect(planRequest([slide()], FOUND, {}, SLOTS).slides[0].focus).toBeNull();
});

test("one looks at a slide on its tissue, or at its middle", () => {
  expect(placeOn(slide(), FOUND[1], SLOTS[0])).toEqual({ x: 12500, y: 23500 });
  expect(placeOn(slide(), undefined, SLOTS[0])).toEqual({ x: 18400, y: 40600 });
  const drawn = { sections: [FOUND[1].sections[1]] };
  expect(placeOn(slide(), drawn, SLOTS[0])).toEqual({ x: 13500, y: 23500 });
  expect(placeOn(slide({ roi: "whole" }), drawn, SLOTS[0])).toEqual({ x: 18400, y: 40600 });
});

test("the map of one slide: its sections with a margin, else all of it", () => {
  expect(slideView(slide(), FOUND[1], SLOTS[0])).toEqual({
    minX: 8400, maxX: 16600, minY: 18400, maxY: 27600,
  });
  expect(slideView(slide(), undefined, SLOTS[0])).toEqual(slotRect(SLOTS[0]));
  expect(slideView(slide({ roi: "whole" }), FOUND[1], SLOTS[0])).toEqual(slotRect(SLOTS[0]));
});

test("the map zooms about the pointer, never beyond the whole", () => {
  const fit = { x: 0, y: 0, w: 1000, h: 500 };
  const near = zoomBox(fit, fit, 2, { x: 200, y: 100 }, 1);
  expect(near).toEqual({ x: 100, y: 50, w: 500, h: 250 }); // the point stays where it is
  expect(zoomBox(near, fit, 0.4, { x: 200, y: 100 }, 1)).toBeNull();
  expect(panBox(near, fit, 5000, 0).x).toBe(750); // its middle stays on the drawing
  const box = { minX: 0, maxX: 100, minY: 0, maxY: 50 };
  expect(turnRect({ minX: 10, maxX: 30, minY: 5, maxY: 15 }, box, 180)).toEqual({
    minX: 70, maxX: 90, minY: 35, maxY: 45,
  });
});

test("the areas open in the multi-dimensional acquisition as they are scanned here", () => {
  const areas = (roi) =>
    tissueAreaPoints(asDetection([slide({ roi }), { slot: 2, scan: false }], FOUND, SLOTS), {
      fovX: 600, fovY: 450, overlap: 0.1, z: 5500,
    }).points;
  const [tissue, own] = areas();
  expect(tissue).toMatchObject({ name: "K-0412_tissue1", areaType: "free_scan", z: 5500 });
  expect(tissue.neighborPointList.length).toBeGreaterThan(50);
  expect(own).toMatchObject({ x: 13500, y: 23500, focusPoints: [{ x: 12500, y: 23500 }] });
  expect(own.neighborPointList.length).toBeGreaterThan(20);
  expect(areas("whole")).toHaveLength(1);
});

test("calibration asks for the four corners of the outer slots", () => {
  const targets = calibrationTargets(SLOTS);
  expect(targets).toHaveLength(8);
  expect(targets[0]).toEqual({ label: "Slot {n}, top left corner", slot: 1, x: 4900, y: 3600 });
  expect(targets[6]).toMatchObject({ slot: 4, x: 121900, y: 77600 });
});

test("numbers read like an instrument's", () => {
  expect(formatBytes(2.14e9)).toBe("2.1 GB");
  expect(formatBytes(19272000)).toBe("19 MB");
  expect(formatSeconds(51.8)).toBe("52 s");
  expect(formatSeconds(540)).toBe("9 min");
  expect(formatSeconds(7500)).toBe("2 h 05 min");
  expect([5512.4, -1234567, 999, undefined].map(formatUm)).toEqual(["5\u202f512", "-1\u202f234\u202f567", "999", "–"]);
  expect(freeAfter({ usage: { free: 5e9 } }, 6e9)).toBe(-1e9);
  expect(freeAfter({ usage: null }, 6e9)).toBeNull();
});
