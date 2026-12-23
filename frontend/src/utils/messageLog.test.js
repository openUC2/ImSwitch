import { createMessageLog, withoutPictures } from "./messageLog";

beforeEach(() => jest.useFakeTimers());
afterEach(() => jest.useRealTimers());

test("keeps the newest messages and counts all of them", () => {
  const log = createMessageLog(3, 200);
  for (let i = 1; i <= 10; i++) log.add(`m${i}`);
  log.subscribe(() => {}); // a view opens: it gets what arrived before
  expect(log.get().map((e) => e.message)).toEqual(["m8", "m9", "m10"]);
  expect(log.total()).toBe(10);
});

test("tells its viewers at most once per interval, and only while they look", () => {
  const log = createMessageLog(100, 200);
  const viewer = jest.fn();
  const leave = log.subscribe(viewer);
  for (let i = 0; i < 50; i++) log.add(i);
  jest.advanceTimersByTime(200);
  expect(viewer.mock.calls.length).toBeLessThanOrEqual(2);
  const shown = viewer.mock.calls.length;
  leave();
  log.add("later");
  jest.advanceTimersByTime(1000);
  expect(viewer).toHaveBeenCalledTimes(shown);
  log.subscribe(() => {});
  expect(log.get()).toHaveLength(51);
});

test("clear empties the list", () => {
  const log = createMessageLog(5, 200);
  log.subscribe(() => {});
  log.add("a");
  log.clear();
  jest.advanceTimersByTime(1000);
  expect(log.get()).toEqual([]);
});

test("pictures are left out of the log", () => {
  const signal = { name: "sigUpdateImage", args: { detectorname: "cam", image: "x".repeat(50000), format: "jpeg" } };
  const short = withoutPictures(signal);
  expect(JSON.stringify(short).length).toBeLessThan(500);
  expect(short.name).toBe("sigUpdateImage");
  expect(signal.args.image).toHaveLength(50000); // the signal itself is untouched
});
