// Parts that the DMD 3D Print app draws itself, as STL files (in mm, a base64 data URL) for
// the model store: a text, test squares that show how much light the resin needs, and posts to
// measure the size of a print with.
import * as THREE from "three";
import { FontLoader } from "three/examples/jsm/loaders/FontLoader";
import { STLExporter } from "three/examples/jsm/exporters/STLExporter";
import fontData from "three/examples/fonts/droid/droid_sans_bold.typeface.json";

const font = new FontLoader().parse(fontData);

/** The letters of ``text``, capitals ``height`` µm high, ``thick`` µm thick. */
const letters = (text, height, thick) => new THREE.ExtrudeGeometry(
  font.generateShapes(text, height), { depth: thick, bevelEnabled: false, curveSegments: 8 });

/** Geometries in µm as one STL. */
const toStl = (geometries) => new Promise((resolve, reject) => {
  const part = new THREE.Group();
  part.add(...geometries.map((g) => new THREE.Mesh(g)));
  part.scale.setScalar(0.001);
  part.updateMatrixWorld(true);
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result);
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(new Blob([new STLExporter().parse(part, { binary: true })]));
});

/** ``text`` (several lines: \n) with capitals ``y`` µm high, ``z`` µm thick and ``x`` µm wide
 * in all; without x as wide as the font makes it. */
export const textStl = (text, x, y, z) => {
  const geometry = letters(text, y, z);
  if (x) {
    geometry.computeBoundingBox();
    geometry.scale(x / (geometry.boundingBox.max.x - geometry.boundingBox.min.x), 1, 1);
  }
  return toStl([geometry]);
};

/** How many layers (of 1 µm) each test square is lit for. */
export const TEST_LAYERS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

/** The test squares, each with its number below it, on a field of ``w`` x ``h`` µm: five in
 * a row, the least light top left. The numbers get all the light. */
export const testStl = (w, h) => {
  const pitch = 0.9 * Math.min(w / 5, h / 2);
  const all = Math.max(...TEST_LAYERS);
  return toStl(TEST_LAYERS.flatMap((n, i) => {
    const x = ((i % 5) - 2) * pitch;
    const y = (0.5 - Math.floor(i / 5)) * pitch;
    return [
      new THREE.BoxGeometry(pitch / 2, pitch / 2, n).translate(x, y + pitch * 0.1, n / 2),
      letters(String(n), pitch * 0.15, all).center().translate(x, y - pitch * 0.28, all / 2),
    ];
  }));
};

/** From one post to the next in x and y, and how high they are (µm), on a field of w x h µm. */
export const postsSize = (w, h) => ({ x: Math.round(0.07 * w) * 10, y: Math.round(0.06 * h) * 10, z: 200 });

/** Four posts at the corners, "x" and "y" on their sides, and four steps of 50 µm between them. */
export const postsStl = (w, h) => {
  const { x, y, z } = postsSize(w, h);
  const post = 0.14 * Math.min(w, h);
  const box = (cx, cy, wide, deep, high) => new THREE.BoxGeometry(wide, deep, high).translate(cx, cy, high / 2);
  const letter = (name, cx, cy) => letters(name, post, z / 2).center().translate(cx, cy, z / 4);
  return toStl([
    ...[[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => box((i * x) / 2, (j * y) / 2, post, post, z)),
    ...[1, 2, 3, 4].map((n) => box((n - 2.5) * post, 0, post, post, (n * z) / 4)),
    letter("x", x / 2, 0), letter("y", 0, y / 2),
  ]);
};
