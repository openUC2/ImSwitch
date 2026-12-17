import { scaleBar } from "./ScaleBar";

test("a round length of at most 100 px, right for the image it lies on", () => {
  // 1024 camera pixels of 0.1 µm shown 600 px wide: 1 px is 0.17 µm
  expect(scaleBar(102.4, 600)).toEqual({ label: "10 µm", px: (10 / 102.4) * 600 });
  expect(scaleBar(25.6, 600)).toMatchObject({ label: "2 µm" }); // a detail window
  expect(scaleBar(3, 600)).toMatchObject({ label: "500 nm", px: 100 });
  expect(scaleBar(12000, 600)).toMatchObject({ label: "2 mm", px: 100 });
  expect(scaleBar(null, 600)).toBeNull();
});
