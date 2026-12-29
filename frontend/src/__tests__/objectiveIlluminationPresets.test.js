import { rememberObjectiveIllumination, restoreObjectiveIllumination } from "../middleware/objectiveIlluminationPresets";

const host = { hostIP: "http://h", hostPort: 1 };
const leave = (objectiveSlot, LED) =>
  rememberObjectiveIllumination({ objectiveSlot, laserState: { lasers: { LED } }, ...host });

/** The powers that are set when the lens comes back. */
const comeBack = async (objectiveSlot) => {
  global.fetch.mockClear();
  await restoreObjectiveIllumination({
    objectiveSlot, ...host, dispatch: () => {}, laserSlice: { setLaserPower: () => ({}) }, detectorParametersSlice: {},
  });
  return global.fetch.mock.calls.map(([url]) => url).filter((url) => url.includes("setLaserValue"))
    .map((url) => new URL(url).searchParams.get("value"));
};

beforeEach(() => {
  localStorage.clear();
  global.fetch = jest.fn(async (url) => ({ ok: true, json: async () => (url.includes("getLaserNames") ? ["LED"] : {}) }));
});

test("a lens gets back the light it was used with", async () => {
  await leave(0, { power: 389, enabled: true });
  expect(await comeBack(0)).toEqual(["389"]);
});

test("a lens that was left in the dark leaves the light as it is", async () => {
  await leave(0, { power: 0, enabled: false });
  await leave(1, { power: 0, enabled: true });
  expect(await comeBack(0)).toEqual([]);
  expect(await comeBack(1)).toEqual([]);

  await leave(0, { power: 389, enabled: true });
  await leave(0, { power: 389, enabled: false }); // what it had the last time stays
  expect(await comeBack(0)).toEqual(["389"]);
});

test("a 0 that an older version stored does not switch the light off", async () => {
  localStorage.setItem("imswitch.objectiveIlluminationPresets.v1", JSON.stringify({ 0: { lasers: { LED: { power: 0, enabled: false } } } }));
  expect(await comeBack(0)).toEqual([]);
});
