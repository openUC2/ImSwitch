// The lens protection panel against states the backend really sends (the fixture comes from
// imswitch/imcontrol/_test/unit/test_objective_guard_api.py, which also checks it).
import React from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import LensProtectionPanel from "./LensProtectionPanel.jsx";
import LensClearance from "./LensClearance.jsx";
import { spread } from "./ZScale.jsx";
import { getSlots } from "./objectiveSlots";
import { closeness, distanceLeft, length, problemText, ringColor } from "./lensProtection";
import objectiveReducer from "../../state/slices/ObjectiveSlice";
import positionReducer, { setPosition } from "../../state/slices/PositionSlice";
import notificationReducer from "../../state/slices/NotificationSlice";
import * as api from "../../backendapi/apiObjectiveGuard.js";
import homeAxis from "../../backendapi/apiPositionerControllerHomeAxis.js";
import setParameters from "../../backendapi/apiObjectiveControllerSetObjectiveParameters.js";
import STATES from "../../__tests__/fixtures/objectiveGuard.json";

jest.mock("../../backendapi/apiObjectiveControllerSetObjectiveParameters.js", () => ({ __esModule: true, default: jest.fn() }));
jest.mock("../../backendapi/apiPositionerControllerHomeAxis.js", () => ({ __esModule: true, default: jest.fn() }));
jest.mock("../../backendapi/apiObjectiveGuard.js", () => ({
  __esModule: true,
  ...jest.requireActual("../../backendapi/apiObjectiveGuard.js"),
  apiGetObjectiveGuard: jest.fn(),
  apiGetObjectiveLibrary: jest.fn(),
  apiReadLensTags: jest.fn(),
  apiGetObjectiveGuardMap: jest.fn(),
  apiSetObjectiveGuardEnabled: jest.fn(),
  apiSetObjectiveGuardSettings: jest.fn(),
  apiAddObjectiveGuardPoint: jest.fn(),
  apiClearObjectiveGuardSurface: jest.fn(),
  apiTeachHolderEdge: jest.fn(),
  apiRetractObjective: jest.fn(),
}));

const LIBRARY = [
  { id: "a", name: "Plan 4x/0.10", magnification: 4, NA: 0.1, workingDistanceMm: 17.3, noseDiameterMm: 16 },
  { id: "b", name: "Nikon 20x/0.75", magnification: 20, NA: 0.75, workingDistanceMm: 1.0, noseDiameterMm: 22 },
  { id: "c", name: "Long 20x/0.45", magnification: 20, NA: 0.45, workingDistanceMm: 6.6, noseDiameterMm: 22 },
];

const SLOTS = getSlots({
  availableObjectivesNames: ["4x", "20x"], availableObjectiveMagnifications: [4, 20], availableObjectiveNAs: [0.1, 0.75],
  availableObjectivePixelSizes: [0.596, 0.121], slotConfigured: [true, true], posX0: 29000, posX1: 0, posZ0: 4156, posZ1: 7166,
  slotRecords: { exposures: [3, null], gains: [0, null], calibrated: ["2026-12-22T09:26:41", null], xyOffsets: [[0, 0], [715, 6866]] },
});

const newStore = () =>
  configureStore({ reducer: { objectiveState: objectiveReducer, position: positionReducer, notification: notificationReducer } });

/** The panel as after loading the page: no position message has come yet, the stage is at `z`. */
const show = async (state, { z, props } = {}) => {
  api.apiGetObjectiveGuard.mockResolvedValue({ ...state, position: { ...state.position, z: z ?? state.position.z } });
  const store = newStore();
  const view = render(
    <Provider store={store}>
      <LensProtectionPanel slots={SLOTS} hasMotor {...props} />
    </Provider>,
  );
  await screen.findByRole("region", { name: "Z limit" });
  return { store, ...view };
};
const mainSwitch = () => screen.getByRole("checkbox", { name: "Protect the lenses" });
const card = (name) => screen.getByRole("region", { name });

beforeEach(() => {
  jest.clearAllMocks();
  api.apiGetObjectiveLibrary.mockResolvedValue(LIBRARY);
  api.apiGetObjectiveGuardMap.mockResolvedValue(STATES.map);
  [api.apiSetObjectiveGuardEnabled, api.apiSetObjectiveGuardSettings, api.apiAddObjectiveGuardPoint,
    api.apiClearObjectiveGuardSurface, api.apiTeachHolderEdge]
    .forEach((f) => f.mockResolvedValue(STATES.on));
  setParameters.mockResolvedValue({});
  homeAxis.mockResolvedValue({});
});

test("nothing is shown for a backend without the protection", async () => {
  api.apiGetObjectiveGuard.mockRejectedValue({ response: { status: 404 } });
  const store = newStore();
  const { container } = render(<Provider store={store}><LensProtectionPanel slots={SLOTS} /></Provider>);
  await waitFor(() => expect(api.apiGetObjectiveGuard).toHaveBeenCalled());
  expect(container).toBeEmptyDOMElement();
});

test("after loading the page it counts from where the stage is, not from Z 0", async () => {
  const { store } = await show(STATES.on, { z: 7600 }); // the limit is at 7666
  expect(screen.getByText("66 µm left towards the sample")).toBeInTheDocument();
  expect(store.getState().position.z).toBe(7600);
});

test("a move seen meanwhile counts more than the state that was on its way", async () => {
  let answer;
  api.apiGetObjectiveGuard.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
  const store = newStore();
  render(<Provider store={store}><LensProtectionPanel slots={SLOTS} /></Provider>);
  act(() => { store.dispatch(setPosition({ z: 7650 })); });
  await act(async () => answer({ ...STATES.on, position: { x: 0, y: 0, z: 5000 } }));
  expect(await screen.findByText("16 µm left towards the sample")).toBeInTheDocument();
  expect(store.getState().position.z).toBe(7650);
});

test("it names a lens that nothing keeps away, and what a lens may do before its working distance is set", async () => {
  await show(STATES.fresh);
  expect(mainSwitch()).toBeChecked();
  expect(within(card("20x")).getByText("not set")).toBeInTheDocument(); // the status says 0 for a focus nobody stored
  expect(screen.getByRole("alert")).toHaveTextContent(/^Nothing keeps 20x away from the sample while no focus is stored/);
  expect(within(card("4x")).getByText(/^May go 300 µm past its focus, half the working distance once that is set/)).toBeInTheDocument();
  expect(within(card("20x")).queryByText(/^May go/)).toBeNull();
  // the drawn lens has no working distance either, and a lens that fits is suggested
  expect(within(card("20x")).getByText("WD ?")).toBeInTheDocument();
  expect(within(card("20x")).getByText(/Nikon Plan Apo λ 20x\/0.75 has 1/)).toBeInTheDocument();
});

test("it does not work before the direction of Z is known, and asks for it", async () => {
  await show({ ...STATES.on, active: false, zTowardSample: null, problem: { code: "direction", message: "" } });
  const alert = screen.getByRole("alert");
  expect(alert).toHaveTextContent(/^The protection is switched on but cannot work: Set which way Z moves/);
  fireEvent.click(within(alert).getByRole("button", { name: "Larger Z is closer" }));
  await waitFor(() => expect(api.apiSetObjectiveGuardSettings).toHaveBeenCalledWith({ zTowardSample: "positive" }));
});

test("a working distance is stored when the field is left, a wrong one is not", async () => {
  await show(STATES.fresh);
  const field = within(card("20x")).getByLabelText("Working distance");
  fireEvent.change(field, { target: { value: "0" } });
  fireEvent.blur(field);
  expect(setParameters).not.toHaveBeenCalled();
  fireEvent.change(field, { target: { value: "0,35" } });
  fireEvent.blur(field);
  await waitFor(() => expect(setParameters).toHaveBeenCalledWith({ objectiveSlot: 1, workingDistance: 0.35 }));
});

test("a lens picked from the drawings brings its values; the mounted magnification comes first", async () => {
  const notify = jest.fn();
  await show(STATES.fresh, { props: { notify } });
  fireEvent.click(within(card("20x")).getByRole("button", { name: "Choose from the lens list…" }));
  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText("Nikon 20x/0.75");
  expect(within(dialog).queryByText("Plan 4x/0.10")).toBeNull();
  fireEvent.click(within(dialog).getByText("Nikon 20x/0.75"));
  await waitFor(() => expect(setParameters).toHaveBeenCalledWith({ objectiveSlot: 1, workingDistance: 1.0, noseDiameter: 22 }));
  expect(notify).not.toHaveBeenCalled();
});

test("the list marks the lens that is set", async () => {
  await show(STATES.on);
  fireEvent.click(within(card("20x")).getByRole("button", { name: "Choose from the lens list…" }));
  const marked = await screen.findByRole("button", { current: true }); // throws if there are two
  expect(marked).toHaveTextContent(/Nikon 20x\/0\.75.*Set now/);
});

test("another lens than the one stored also changes the optics, and says what is left to do", async () => {
  const notify = jest.fn();
  await show(STATES.fresh, { props: { notify } });
  fireEvent.click(within(card("20x")).getByRole("button", { name: "Choose from the lens list…" }));
  fireEvent.click(await screen.findByText("Long 20x/0.45"));
  await waitFor(() => expect(notify).toHaveBeenCalled());
  expect(setParameters).toHaveBeenCalledWith({
    objectiveSlot: 1, workingDistance: 6.6, noseDiameter: 22, objectiveName: "Long 20x/0.45", magnification: 20, NA: 0.45,
  });
  expect(notify.mock.calls[0][0]).toMatch(/pixel size and focus still belong to the lens before/);
});

test("the stickers on the lenses offer the lens that the camera sees in this slot", async () => {
  await show(STATES.fresh);
  fireEvent.click(within(card("20x")).getByRole("button", { name: "Choose from the lens list…" }));
  const dialog = await screen.findByRole("dialog");
  await within(dialog).findByText("Nikon 20x/0.75");
  const read = within(dialog).getByRole("button", { name: "Read the stickers" });

  api.apiReadLensTags.mockRejectedValueOnce({ response: { data: { detail: "No overview camera in this setup." } } });
  fireEvent.click(read);
  expect(await within(dialog).findByText("No overview camera in this setup.")).toBeInTheDocument();

  api.apiReadLensTags.mockResolvedValueOnce([{ tag: 1, slot: 0, lens: LIBRARY[0] }]); // of the other slot
  fireEvent.click(read);
  expect(await within(dialog).findByText(/The camera reads no sticker of this lens/)).toBeInTheDocument();

  api.apiReadLensTags.mockResolvedValueOnce([{ tag: 49, slot: 1, lens: null }]);
  fireEvent.click(read);
  expect(await within(dialog).findByText("Sticker 49 is not in the lens list.")).toBeInTheDocument();

  api.apiReadLensTags.mockResolvedValueOnce([{ tag: 9, slot: 1, lens: LIBRARY[1] }]);
  fireEvent.click(read);
  await within(dialog).findByText("The camera sees this lens. Click it to take its values.");

  // another lens than the slot is set up for: a wrong sticker, or the lens was really changed
  api.apiReadLensTags.mockResolvedValueOnce([{ tag: 1, slot: 0, lens: LIBRARY[0] }, { tag: 13, slot: 1, lens: LIBRARY[2] }]);
  fireEvent.click(read);
  await within(dialog).findByText(/^The sticker stands for Long 20x\/0\.45, but slot 2 is set up for a 20×\/0\.75\. Read what is engraved/);
  expect(within(dialog).queryByText(/The camera sees this lens/)).toBeNull();
  expect(within(dialog).queryByText("Nikon 20x/0.75")).toBeNull();
  expect(within(dialog).queryByText("Plan 4x/0.10")).toBeNull();
  fireEvent.click(within(dialog).getByText("Long 20x/0.45"));
  await waitFor(() => expect(setParameters).toHaveBeenCalledWith(expect.objectContaining({ objectiveSlot: 1, objectiveName: "Long 20x/0.45" })));
});

test("on: the room left follows the stage; off needs a confirmation", async () => {
  await show(STATES.on);
  expect(mainSwitch()).toBeChecked();
  expect(screen.getByText(/^2 mm left towards the sample$/)).toBeInTheDocument();
  expect(screen.getByText("Z stops at 7,666 µm. There the 20x is 500 µm past its focus, half its working distance. "
    + "It would touch the sample first, so it sets the limit for both lenses.")).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "Z is at 5,666 µm and stops at 7,666 µm" })).toBeInTheDocument();
  expect(within(card("20x")).getByText("Sets the Z limit")).toBeInTheDocument();
  expect(within(card("4x")).queryByText("Sets the Z limit")).toBeNull();
  fireEvent.click(mainSwitch());
  expect(api.apiSetObjectiveGuardEnabled).not.toHaveBeenCalled();
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Switch off" }));
  await waitFor(() => expect(api.apiSetObjectiveGuardEnabled).toHaveBeenCalledWith(false));
});

test("switching it on needs no second question", async () => {
  await show(STATES.off);
  fireEvent.click(mainSwitch());
  await waitFor(() => expect(api.apiSetObjectiveGuardEnabled).toHaveBeenCalledWith(true));
  await waitFor(() => expect(mainSwitch()).toBeChecked());
});

test("each lens says how far it may go past its focus", async () => {
  await show(STATES.on);
  expect(within(card("20x")).getByText(/^May go 500 µm past its focus. 500 µm stay free to the glass/)).toBeInTheDocument();
});

test("a card has everything stored about its lens, and stores what is typed in", async () => {
  const onStorePosition = jest.fn();
  await show(STATES.on, { props: { onStorePosition } });
  const four = within(card("4x"));
  expect(four.getByText("0.596 µm")).toHaveTextContent(/measured on .*2026/);
  expect(four.getByText("3 ms, gain 0")).toHaveTextContent("as last used with this lens");
  expect(four.queryByText("Picture shifted against slot 1")).toBeNull();
  const twenty = within(card("20x"));
  expect(twenty.getByText("X 715, Y 6,866 µm")).toBeInTheDocument();
  expect(twenty.getByText("not used yet")).toBeInTheDocument();
  expect(twenty.getByRole("button", { name: "Measure" })).toBeInTheDocument(); // nobody knows since when

  fireEvent.change(four.getByLabelText("Name"), { target: { value: " Plan 4x " } });
  fireEvent.blur(four.getByLabelText("Name"));
  await waitFor(() => expect(setParameters).toHaveBeenCalledWith({ objectiveSlot: 0, objectiveName: "Plan 4x" }));
  fireEvent.click(four.getByRole("button", { name: "Edit In the beam at A" }));
  fireEvent.change(four.getByLabelText("In the beam at A"), { target: { value: "29010" } });
  fireEvent.click(four.getByRole("button", { name: "Save In the beam at A" }));
  expect(onStorePosition).toHaveBeenCalledWith(0, "a", 29010);
});

test("after a power cycle it offers to home Z, after a question", async () => {
  await show({ ...STATES.on, zHomed: false });
  fireEvent.click(within(screen.getByRole("alert")).getByRole("button", { name: "Home Z" }));
  expect(homeAxis).not.toHaveBeenCalled();
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Home Z" }));
  await waitFor(() => expect(homeAxis).toHaveBeenCalledWith("Z"));
});

test("the limit says why it is lower here", async () => {
  await show({ ...STATES.holder, limit: { ...STATES.holder.limit, z: 4366, why: "holder" } });
  expect(screen.getByText(/^Z stops at [\d,]+ µm here: the sample holder hangs 2.8 mm below the sample/)).toBeInTheDocument();
});

test("labels of foci that lie close together do not cover each other", () => {
  const places = spread([50, 51, 94]);
  expect(places[1] - places[0]).toBeGreaterThanOrEqual(15);
  expect(places[2] - places[1]).toBeGreaterThanOrEqual(15);
  expect(places[2]).toBeLessThanOrEqual(92.5);
});

test("the sample: which side it is on goes along with the place", async () => {
  await show(STATES.on);
  fireEvent.click(screen.getByText("The sample"));
  fireEvent.click(await screen.findByRole("radio", { name: /Seen through a slide/ }));
  fireEvent.click(screen.getByRole("button", { name: "The sample is in focus here" }));
  await waitFor(() => expect(api.apiAddObjectiveGuardPoint).toHaveBeenCalledWith(1000));
});

test("the sample: what autofocus found counts too, and can be forgotten", async () => {
  await show({ ...STATES.on, surface: { ...STATES.on.surface, found: 3 } });
  fireEvent.click(screen.getByText("The sample"));
  expect(await screen.findByText("Places found by autofocus, which count too: 3")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Another sample is in" }));
  await waitFor(() => expect(api.apiClearObjectiveGuardSurface).toHaveBeenCalled());
});

test("the holder: a map from above and its edges", async () => {
  await show(STATES.holder);
  fireEvent.click(screen.getByText("The sample holder"));
  const map = await screen.findByRole("img", { name: "Sample holder from above" });
  // eslint-disable-next-line testing-library/no-node-access
  await waitFor(() => expect(map.querySelectorAll("rect").length).toBeGreaterThan(24)); // 6 × 4 cells and the window
  fireEvent.click(screen.getByRole("button", { name: /X end/ }));
  await waitFor(() => expect(api.apiTeachHolderEdge).toHaveBeenCalledWith("xMax"));
});

test("the clearance: near, past and through the lens beside the beam", () => {
  const guard = STATES.on; // limit Z 7666 for the 20x, 500 µm past its focus
  expect(distanceLeft(guard, 7000)).toBe(666);
  expect(closeness(guard, 7000)).toBe("ok");
  expect(closeness(guard, 7600)).toBe("near");
  expect(closeness(guard, 7700)).toBe("past");
  expect(distanceLeft({ ...guard, active: false }, 7000)).toBeNull();
  const mirrored = { ...guard, zTowardSample: "negative", limit: { ...guard.limit, z: -7666 } };
  expect(distanceLeft(mirrored, -7000)).toBe(666);
  render(
    <Provider store={configureStore({ reducer: { objectiveState: objectiveReducer } })}>
      <LensClearance guard={{ ...guard, slot: 0 }} z={7600} compact />
    </Provider>,
  );
  expect(screen.getByText(/66 µm left towards the sample \(because of 20x beside the beam\)/)).toBeInTheDocument();
});

test("small helpers", () => {
  expect(length(412.4)).toBe("412 µm");
  expect(length(4120)).toBe("4.12 mm");
  expect(length(null)).toBe("—");
  expect(ringColor(4)).toBe("#d32f2f");
  expect(ringColor(20)).toBe("#388e3c");
  expect(ringColor(100)).toBe("#f5f5f5");
  expect(problemText(STATES.on, (s) => s)).toBe("");
});
