import {
  calibrationTargets,
  detectRequest,
  formatBytes,
  formatSeconds,
  foundFromDetection,
  manualSection,
  planRequest,
  prescanObjective,
  prescanRequest,
  scanObjective,
  labelAt,
  slotAt,
  slotRect,
  turnPoint,
  unionRect,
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
  first[1].sections.push(manualSection(first, 1, { x: 10, y: 50 }, { x: 0, y: 20 }));
  first[4] = { sections: [manualSection({}, 4, { x: 0, y: 0 }, { x: 1000, y: 1000 })] };
  const again = foundFromDetection(
    { slides: [{ id: "slot1", regions: [{ id: "tissue1" }, { id: "tissue2" }] }] },
    first,
  );
  expect(again[1].sections.map((s) => [s.id, s.enabled])).toEqual([
    ["tissue1", true],
    ["tissue2", false],
    ["area1", true],
  ]);
  expect(again[1].sections[2].bounds).toEqual({ minX: 0, maxX: 10, minY: 20, maxY: 50 });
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

test("calibration asks for the four corners of the outer slots", () => {
  const targets = calibrationTargets(SLOTS);
  expect(targets).toHaveLength(8);
  expect(targets[0]).toEqual({ label: "Slot 1, top left corner", slot: 1, x: 4900, y: 3600 });
  expect(targets[6]).toMatchObject({ slot: 4, x: 121900, y: 77600 });
});

test("numbers read like an instrument's", () => {
  expect(formatBytes(2.14e9)).toBe("2.1 GB");
  expect(formatBytes(19272000)).toBe("19 MB");
  expect(formatSeconds(51.8)).toBe("52 s");
  expect(formatSeconds(540)).toBe("9 min");
  expect(formatSeconds(7500)).toBe("2 h 05 min");
});
