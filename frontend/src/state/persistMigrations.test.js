import { migrations, PERSIST_VERSION } from "./persistMigrations";

describe("persisted state migration 1 (FRAME defaults)", () => {
  const stored = {
    experimentState: {
      wellLayout: { name: "Blank", wells: [] },
      parameterValue: { is_snakescan: false, exposureTimes: [100, 35], gains: [0, 12] },
    },
    wellSelectorState: { areaSelectSnakescan: false, mode: "area" },
    themeState: { mode: "dark" },
  };

  it("turns the snake pattern on in both slices", () => {
    const out = migrations[1](stored);
    expect(out.experimentState.parameterValue.is_snakescan).toBe(true);
    expect(out.wellSelectorState.areaSelectSnakescan).toBe(true);
    expect(out.wellSelectorState.mode).toBe("area");
    expect(out.themeState).toBe(stored.themeState);
  });

  it("replaces the empty plate by the 4-slide Heidstar holder only", () => {
    expect(migrations[1](stored).experimentState.wellLayout.name).toBe(
      "Heidstar 4x Histosample",
    );
    const plate = { ...stored, experimentState: { ...stored.experimentState, wellLayout: { name: "Wellplate 384", wells: [] } } };
    expect(migrations[1](plate).experimentState.wellLayout.name).toBe("Wellplate 384");
  });

  it("lets channels that kept the old automatic values use the camera's", () => {
    const pv = migrations[1](stored).experimentState.parameterValue;
    expect(pv.exposureTimes).toEqual([null, 35]);
    expect(pv.gains).toEqual([null, 12]);
  });

  it("copes with a state that has none of these slices", () => {
    expect(migrations[1]({ themeState: {} })).toEqual({ themeState: {} });
    expect(migrations[1](undefined)).toBeUndefined();
    expect(PERSIST_VERSION).toBe(5);
  });
});

describe("persisted state migration 2 (scan speed)", () => {
  it("turns a stored 'instrument speed' 0 into 80000 and keeps a chosen speed", () => {
    const zero = { experimentState: { parameterValue: { speed: 0, is_snakescan: true } } };
    expect(migrations[2](zero).experimentState.parameterValue).toEqual({ speed: 80000, is_snakescan: true });
    const chosen = { experimentState: { parameterValue: { speed: 40000 } } };
    expect(migrations[2](chosen)).toBe(chosen);
    expect(migrations[2]({})).toEqual({});
  });
});

describe("persisted state migration 3 (no pyramid)", () => {
  it("switches the stored pyramid option off", () => {
    const on = { experimentState: { parameterValue: { ome_pyramid: true, speed: 80000 } } };
    expect(migrations[3](on).experimentState.parameterValue).toEqual({ ome_pyramid: false, speed: 80000 });
    expect(migrations[3]({ themeState: {} })).toEqual({ themeState: {} });
  });
});

describe("persisted state migration 4 (glass reference opt-in)", () => {
  it("switches a stored shading reference off and keeps the spot", () => {
    const on = { experimentState: { parameterValue: { flatField: true, flatFieldX: 5, flatFieldY: 6 } } };
    expect(migrations[4](on).experimentState.parameterValue).toEqual({ flatField: false, flatFieldX: 5, flatFieldY: 6 });
    const off = { experimentState: { parameterValue: { flatField: false } } };
    expect(migrations[4](off)).toBe(off);
  });
});

describe("persisted state migration 5 (stream settings at the live image)", () => {
  it("adds the button to a stored quick bar once", () => {
    const stored = { uiPreferencesState: { uiScale: 1.1, liveQuickItems: ["auto", "detail"] } };
    const next = migrations[5](stored);
    expect(next.uiPreferencesState).toEqual({ uiScale: 1.1, liveQuickItems: ["auto", "detail", "stream"] });
    expect(migrations[5](next)).toBe(next);
    expect(migrations[5]({ uiPreferencesState: { uiScale: 1 } })).toEqual({ uiPreferencesState: { uiScale: 1 } });
  });
});
