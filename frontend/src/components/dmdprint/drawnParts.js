// Parts that the DMD 3D Print app draws itself, as STL files (in mm, a base64 data URL) for
// the model store: a text, and test squares that show how much light the resin needs.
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
export const TEST_LAYERS = [1, 2, 4, 8, 16, 32];

/** The test squares, each with its number below it, on a field of ``w`` x ``h`` µm: three in
 * a row, the least light top left. The numbers get all the light. */
export const testStl = (w, h) => {
  const pitch = 0.8 * Math.min(w / 3, h / 2);
  const all = Math.max(...TEST_LAYERS);
  return toStl(TEST_LAYERS.flatMap((n, i) => {
    const x = ((i % 3) - 1) * pitch;
    const y = (0.5 - Math.floor(i / 3)) * pitch;
    return [
      new THREE.BoxGeometry(pitch / 2, pitch / 2, n).translate(x, y + pitch * 0.1, n / 2),
      letters(String(n), pitch * 0.15, all).center().translate(x, y - pitch * 0.28, all / 2),
    ];
  }));
};
