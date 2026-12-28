import measureFocusAt, { autofocusProblem, reasonOf } from "./measureFocusAt";
import moveXYZ from "../../backendapi/apiPositionerControllerMovePositionerXYZ";
import startAutofocus, {
  waitForAutofocusComplete,
} from "../../backendapi/apiAutofocusControllerDoAutofocusBackground";

jest.mock("../../backendapi/apiPositionerControllerMovePositionerXYZ", () => ({
  __esModule: true,
  default: jest.fn(),
}));
jest.mock("../../backendapi/apiPositionerControllerGetPositions", () => ({
  __esModule: true,
  default: jest.fn(),
}));
jest.mock("../../backendapi/apiAutofocusControllerDoAutofocusBackground", () => ({
  __esModule: true,
  default: jest.fn(),
  waitForAutofocusComplete: jest.fn(),
}));

const good = { state: "finished", currentZ: 8123.4, lastQuality: { is_valid: true } };

beforeEach(() => {
  moveXYZ.mockResolvedValue({});
  startAutofocus.mockResolvedValue({ status: "started" });
  waitForAutofocusComplete.mockResolvedValue(good);
});

describe("autofocus at a point of the focus map", () => {
  test("waits for the stage, then searches with the run's own (fractional) steps", async () => {
    const order = [];
    moveXYZ.mockImplementation(async () => order.push("moved"));
    startAutofocus.mockImplementation(async () => {
      order.push("searching");
      return { status: "started" };
    });
    const z = await measureFocusAt(
      { x: 100, y: 200 },
      { autoFocusRange: 10, autoFocusResolution: 0.5 },
    );
    expect(z).toBe(8123.4);
    expect(order).toEqual(["moved", "searching"]);
    expect(moveXYZ.mock.calls[0][0]).toMatchObject({ x: 100, y: 200, isBlocking: true });
    expect(startAutofocus.mock.calls[0][0]).toMatchObject({ rangez: 20, resolutionz: 0.5 }); // ±10
  });

  test("a rejected focus curve is an error, not a Z", async () => {
    waitForAutofocusComplete.mockResolvedValue({
      state: "finished", currentZ: 8000, lastQuality: { is_valid: false, peak_at_edge: true },
    });
    await expect(measureFocusAt({ x: 0, y: 0 })).rejects.toThrow(/above or below/);
  });

  test("an autofocus that is already running says so", async () => {
    startAutofocus.mockResolvedValue({ status: "error", message: "Autofocus already running" });
    await expect(measureFocusAt({ x: 0, y: 0 })).rejects.toThrow("already running");
  });
});

test("the reason of a failure is readable", () => {
  expect(autofocusProblem(good)).toBeNull();
  expect(autofocusProblem({ state: "aborted" })).toMatch(/stopped/);
  expect(autofocusProblem({ state: "finished", lastQuality: { is_valid: false } })).toMatch(/bare glass/);
  // the peak of a flat curve may well lie at the edge: it is noise, not a focus further on
  const flat = { is_valid: false, flat: true, peak_at_edge: true };
  expect(autofocusProblem({ state: "finished", lastQuality: flat })).toMatch(/bare glass/);
  expect(
    reasonOf({ response: { data: { detail: [{ loc: ["query", "resolutionz"], msg: "not an integer" }] } } }),
  ).toBe("resolutionz: not an integer");
  expect(reasonOf({ response: { data: { detail: "busy" } } })).toBe("busy");
});
