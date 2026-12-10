// How the DMD print turns a part: about x, then y, then z (degrees, axes fixed), as
// orient_model in the backend (model/dmd_print.py): R = Rz Ry Rx, three's Euler order "ZYX".
import * as THREE from "three";

const RAD = Math.PI / 180;

export const toQuaternion = ({ tiltXDeg, tiltYDeg, rotationDeg }) => new THREE.Quaternion().setFromEuler(
  new THREE.Euler(tiltXDeg * RAD, tiltYDeg * RAD, rotationDeg * RAD, "ZYX"));

export const toAngles = (q) => {
  const e = new THREE.Euler().setFromQuaternion(q, "ZYX");
  const deg = (v) => Math.round((v / RAD) * 100) / 100 + 0;  // + 0: no -0
  return { tiltXDeg: deg(e.x), tiltYDeg: deg(e.y), rotationDeg: deg(e.z) };
};

/** The angles after one more turn by ``deg`` about the x, y or z axis. */
export const turn = (angles, axis, deg) => toAngles(new THREE.Quaternion().setFromAxisAngle(
  new THREE.Vector3(+(axis === "x"), +(axis === "y"), +(axis === "z")), deg * RAD).multiply(toQuaternion(angles)));

/** The angles that put a face with the normal ``n`` (unit vector, as the part lies now) on the floor. */
export const layFlat = (angles, n) => toAngles(new THREE.Quaternion().setFromUnitVectors(
  n, new THREE.Vector3(0, 0, -1)).multiply(toQuaternion(angles)));
