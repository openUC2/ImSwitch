import reducer, { setLaserPower, setLasersState } from "./LaserSlice";

test("the server's lights are shown, but never over a power that is being typed", () => {
  jest.spyOn(Date, "now").mockReturnValue(10000);
  let state = reducer(undefined, setLasersState({ 640: { power: 300, enabled: true } }));
  expect(state.lasers[640]).toEqual({ power: 300, enabled: true });
  state = reducer(state, setLaserPower({ laserName: "640", power: 45 }));
  Date.now.mockReturnValue(10400); // an answer to the "4" typed before
  state = reducer(state, setLasersState({ 640: { power: 4, enabled: false } }));
  expect(state.lasers[640]).toMatchObject({ power: 45, enabled: false });
  Date.now.mockReturnValue(13000);
  state = reducer(state, setLasersState({ 640: { power: 0, enabled: false } }));
  expect(state.lasers[640].power).toBe(0);
});
