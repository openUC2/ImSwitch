// 3D view of the DMD 3D Print app, in sample µm around the DMD's centre: x right and y up as
// the camera shows it, z = build height (the first layer at z = 0). The DMD field (orange
// floor and build volume), the tiles a part is printed in (orange outlines), the camera
// image (dashed cyan) and a µm grid lie in z = 0. Views:
// 3D (orbit) and the orthographic projections Top (XY), Front (XZ) and Side (YZ).
import React, { useEffect, useRef } from "react";
import { Box, Typography } from "@mui/material";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";
import { TransformControls } from "three/examples/jsm/controls/TransformControls";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer";
import { layFlat, toAngles, toQuaternion } from "./orientation";

// direction from the target to the camera, the screen's up, and the axis looked along (its
// numbers would all land on one spot, so they are hidden)
const VIEWS = {
  "3d": { dir: [0.9, -1.3, 1.0], up: [0, 0, 1] },
  top: { dir: [0, 0, 1], up: [0, 1, 0], along: "z" },
  front: { dir: [0, -1, 0], up: [0, 0, 1], along: "y" },
  side: { dir: [1, 0, 0], up: [0, 0, 1], along: "x" },
};

/** 1, 2 or 5 x 10^n giving about 8 steps over ``span``. */
const niceStep = (span) => {
  const raw = Math.max(span, 1e-9) / 8;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw * 0.999);
};
const fmt = (v) => String(+v.toPrecision(4));
const side = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/** A text label at ``pos``; ``anchor`` = the point of the text there, [0, 1] = its bottom left. */
const label = (text, color, pos, anchor = [0.5, 0.5], axis = "") => {
  const el = document.createElement("div");
  el.textContent = text;
  el.style.cssText = `color:${color};font:11px sans-serif;white-space:nowrap;pointer-events:none`;
  const obj = new CSS2DObject(el);
  obj.position.set(...pos);
  obj.center.set(...anchor);
  obj.userData.axis = axis;
  return obj;
};

const lines = (points, color, { loop, segments, opacity = 1, dash } = {}) => {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p)));
  const material = dash
    ? new THREE.LineDashedMaterial({ color, dashSize: dash, gapSize: dash, transparent: true, opacity })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  const Kind = loop ? THREE.LineLoop : segments ? THREE.LineSegments : THREE.Line;
  const obj = new Kind(geometry, material);
  if (dash) obj.computeLineDistances();
  return obj;
};

/** A flat shape with the corners ``pts`` (x, y). */
const flat = (pts) => new THREE.ShapeGeometry(new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y))));

const clear = (group) => {
  group.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  group.clear();
};

/** Grid, axes, rulers, DMD field, tiles and camera image; returns the box the view frames (the
 * grid with its numbers). */
const buildField = (group, field, part, tiles) => {
  clear(group);
  const dmd = field?.dmd_um;
  const cam = field?.camera_um;
  const pts = [...(dmd || []), ...(cam || []), ...tiles.flat()];
  if (part) pts.push([part.min.x, part.min.y], [part.max.x, part.max.y]);
  if (!pts.length) pts.push([-50, -50], [50, 50]);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const step = niceStep(Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)));
  const x0 = Math.floor(Math.min(...xs) / step) * step;
  const x1 = Math.ceil(Math.max(...xs) / step) * step;
  const y0 = Math.floor(Math.min(...ys) / step) * step;
  const y1 = Math.ceil(Math.max(...ys) / step) * step;
  const top = Math.max(part ? part.max.z : 0, step);

  const grid = [];
  const every = Math.max(1, Math.ceil((Math.max(x1 - x0, y1 - y0) / step) / 6));  // ≤ 6 numbers per axis
  for (let i = 0, x = x0; x <= x1 + step / 2; i += 1, x = x0 + i * step) {
    grid.push([x, y0, 0], [x, y1, 0]);
    if (Math.round(x / step) % every === 0) group.add(label(fmt(x), "#aaa", [x, y0 - step * 0.3, 0], [0.5, 0], "x"));
  }
  for (let i = 0, y = y0; y <= y1 + step / 2; i += 1, y = y0 + i * step) {
    grid.push([x0, y, 0], [x1, y, 0]);
    if (Math.round(y / step) % every === 0) group.add(label(fmt(y), "#aaa", [x0 - step * 0.5, y, 0], [0.5, 0], "y"));
  }
  group.add(lines(grid, 0x444444, { segments: true }));

  const len = step * 2;  // axes from the origin = the DMD's centre
  group.add(lines([[0, 0, 0], [len, 0, 0]], 0xef5350), lines([[0, 0, 0], [0, len, 0]], 0x66bb6a),
    lines([[0, 0, 0], [0, 0, len]], 0x42a5f5));
  group.add(label("x µm", "#ef5350", [len * 1.2, 0, 0], undefined, "x"),
    label("y µm", "#66bb6a", [0, len * 1.2, 0], undefined, "y"), label("z µm", "#42a5f5", [0, 0, len * 1.2], undefined, "z"));

  const zStep = niceStep(top * 2);  // z ruler (about 4 ticks) at the back right, clear of the grid numbers
  const ruler = [[x1, y1, 0], [x1, y1, top]];
  for (let z = 0; z <= top + zStep / 4; z += zStep) {
    ruler.push([x1, y1, z], [x1 + step * 0.15, y1 + step * 0.15, z]);
    const number = label(fmt(z), "#42a5f5", [x1 + step * 0.25, y1 + step * 0.25, z], [0, 0.5], "z");
    number.userData.between = z + zStep <= top + zStep / 4;
    group.add(number);
  }
  group.add(lines(ruler, 0x42a5f5, { segments: true, opacity: 0.7 }));

  if (dmd) {  // the build volume up to the part's height
    group.add(lines(dmd.map(([x, y]) => [x, y, 0]), 0xff9800, { loop: true }));
    group.add(lines(dmd.map(([x, y]) => [x, y, top]), 0xff9800, { loop: true, opacity: 0.3 }));
    group.add(lines(dmd.flatMap(([x, y]) => [[x, y, 0], [x, y, top]]), 0xff9800, { segments: true, opacity: 0.3 }));
    group.add(new THREE.Mesh(flat(dmd),
      new THREE.MeshBasicMaterial({ color: 0xff9800, transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false })));
    group.add(label(`DMD ${fmt(side(dmd[0], dmd[1]))} × ${fmt(side(dmd[1], dmd[2]))} µm`, "#ff9800",
      [...dmd.reduce((a, b) => (b[0] + b[1] > a[0] + a[1] ? b : a)), top], [1, 1]));  // top right, however the DMD is turned
  }
  tiles.forEach((tile) => group.add(lines(tile.map(([x, y]) => [x, y, 0]), 0xff9800, { loop: true })));
  if (cam) {
    group.add(lines(cam.map(([x, y]) => [x, y, 0]), 0x4dd0e1, { loop: true, dash: step / 4 }));
    group.add(label(`camera ${fmt(side(cam[0], cam[1]))} × ${fmt(side(cam[1], cam[2]))} µm`, "#4dd0e1",
      [cam[0][0], cam[0][1], 0], [0, 1]));
  }
  return new THREE.Box3(new THREE.Vector3(x0 - step * 0.7, y0 - step * 0.5, 0),
    new THREE.Vector3(x1 + step * 0.6, y1 + step * 0.4, top));
};

/**
 * place: the print request; the part lies as its unitUm, scale, stretch, mirror, tiltXDeg,
 * tiltYDeg, rotationDeg, offsetXUm and offsetYUm say. field: getPrintField. tiles: the corners
 * (µm) of each tile it is printed in. raftUm: how high the raft is on which it stands, 0 = none.
 * layerZ: height of the previewed layer (µm) or null. fits: false paints the part red. frame: a new {part: bool}
 * frames the part or the whole field again. tool: "move" and "rotate" put handles on the
 * part, "flat" lays the face that is clicked on the floor; onPlace gets the fields changed.
 */
const PrintScene = ({ modelUrl, place, field, tiles, raftUm = 0, raftMarginUm = 0, layerZ, view, fits, frame, tool, onPlace, height = 480 }) => {
  const boxRef = useRef(null);
  const s = useRef(null);

  useEffect(() => {  // renderer, scene and cameras once
    const el = boxRef.current;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (e) {
      el.textContent = `No WebGL in this browser: ${e.message}`;
      return undefined;
    }
    Object.assign(renderer.domElement.style, { width: "100%", height: "100%", display: "block" });
    el.appendChild(renderer.domElement);
    const labels = new CSS2DRenderer();
    Object.assign(labels.domElement.style, { position: "absolute", top: "0", left: "0", pointerEvents: "none" });
    el.appendChild(labels.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1b1b1b);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(0.6, -1, 1.5);
    scene.add(sun);
    const fieldGroup = new THREE.Group();
    const stretch = new THREE.Group();  // the turned part, longer along x, y or z of the print
    const part = new THREE.Group();
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(),
      new THREE.MeshStandardMaterial({ color: 0x8ab4f8, roughness: 0.55, side: THREE.DoubleSide }));
    part.add(mesh);
    stretch.add(part);
    const raft = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({
      color: 0x8ab4f8, roughness: 0.55, transparent: true, opacity: 0.4 }));  // about: its real outline is in the layer's picture
    const plane = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
      color: 0xffb74d, transparent: true, opacity: 0.25, side: THREE.DoubleSide, depthWrite: false }));
    const persp = new THREE.PerspectiveCamera(35, 1, 0.1, 1e6);
    const gizmo = new TransformControls(persp, renderer.domElement);
    gizmo.setRotationSnap(Math.PI / 36);
    scene.add(fieldGroup, stretch, raft, plane, gizmo);
    const st = {
      renderer, labels, scene, fieldGroup, stretch, part, mesh, raft, plane, gizmo, persp, hasPart: false,
      ortho: new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1e6),
      aspect: 1, halfH: 100, view: "3d", bounds: new THREE.Box3(),
    };
    st.camera = st.persp;
    st.partBox = () => new THREE.Box3().setFromObject(part, true);
    st.setDown = () => {  // the turned part: its lowest point on the floor or raft, its middle at its place
      stretch.updateMatrixWorld(true);
      const box = st.partBox();
      raft.visible = !box.isEmpty() && st.place.raftUm > 0;
      if (box.isEmpty()) return;
      const c = box.getCenter(new THREE.Vector3());
      const high = st.place.raftUm || 0;
      part.position.add(new THREE.Vector3(st.place.offsetXUm - c.x, st.place.offsetYUm - c.y, high - box.min.z).divide(stretch.scale));
      stretch.updateMatrixWorld(true);
      if (!raft.visible) return;
      raft.scale.set(box.max.x - box.min.x + 2 * st.place.raftMarginUm, box.max.y - box.min.y + 2 * st.place.raftMarginUm, high);
      raft.position.set(st.place.offsetXUm, st.place.offsetYUm, high / 2);
    };
    gizmo.addEventListener("change", () => st.render());
    gizmo.addEventListener("dragging-changed", (e) => { st.controls.enabled = !e.value; });
    gizmo.addEventListener("objectChange", () => {
      if (gizmo.mode === "rotate") st.setDown();
      else if (raft.visible) st.partBox().getCenter(raft.position).setZ(raft.scale.z / 2);
    });
    gizmo.addEventListener("mouseUp", () => {
      const c = st.partBox().getCenter(new THREE.Vector3());
      st.onPlace(gizmo.mode === "rotate" ? toAngles(part.quaternion)
        : { offsetXUm: +c.x.toFixed(1), offsetYUm: +c.y.toFixed(1) });
    });
    let down = [0, 0];
    renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
    renderer.domElement.addEventListener("click", (e) => {
      if (st.tool !== "flat" || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;  // orbited
      const r = renderer.domElement.getBoundingClientRect();
      const caster = new THREE.Raycaster();
      caster.setFromCamera(new THREE.Vector2((2 * (e.clientX - r.left)) / r.width - 1, 1 - (2 * (e.clientY - r.top)) / r.height), st.camera);
      const hit = caster.intersectObject(mesh)[0];
      if (!hit) return;
      const n = hit.face.normal.clone().transformDirection(mesh.matrix).applyQuaternion(part.quaternion);  // before the stretch
      if (n.clone().divide(stretch.scale).dot(caster.ray.direction) > 0) n.negate();  // an STL that is inside out
      st.onPlace(layFlat(st.place, n));
    });
    st.render = () => { renderer.render(scene, st.camera); labels.render(scene, st.camera); };
    st.orthoFrustum = () => {
      Object.assign(st.ortho, { top: st.halfH, bottom: -st.halfH, left: -st.halfH * st.aspect, right: st.halfH * st.aspect });
      st.ortho.updateProjectionMatrix();
    };
    st.numbers = () => {  // hide the numbers of the axis the view looks along, and of a short z ruler
      const along = (VIEWS[st.view] || VIEWS["3d"]).along;
      fieldGroup.children.forEach(({ userData }, i) => {
        if (userData.axis) fieldGroup.children[i].visible = userData.axis !== along && !(userData.between && st.view === "3d");
      });
    };
    st.rebuild = () => {
      st.bounds = buildField(fieldGroup, st.field, st.hasPart ? st.partBox() : null, st.tiles || []);
      st.numbers();
      plane.geometry.dispose();
      plane.geometry = st.field?.dmd_um ? flat(st.field.dmd_um) : new THREE.BufferGeometry();
    };
    st.frame = (onPart) => {
      const v = VIEWS[st.view] || VIEWS["3d"];
      st.numbers();
      const bounds = onPart && st.hasPart ? st.partBox() : st.bounds;
      const centre = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const dir = new THREE.Vector3(...v.dir).normalize();
      const up = new THREE.Vector3(...v.up);
      const reach = size.length() || 1;
      const cam = st.view === "3d" ? st.persp : st.ortho;
      if (cam === st.persp) {
        const half = Math.atan(Math.tan((cam.fov * Math.PI) / 360) * Math.min(1, st.aspect));  // narrower half-FOV
        const dist = (reach / 2 / Math.sin(half)) * 1.05;
        cam.position.copy(centre).addScaledVector(dir, dist);
        Object.assign(cam, { near: dist / 100, far: dist * 100 });
      } else {
        const right = new THREE.Vector3().crossVectors(dir.clone().negate(), up);
        const extent = (axis) => Math.abs(size.x * axis.x) + Math.abs(size.y * axis.y) + Math.abs(size.z * axis.z);
        st.halfH = Math.max(extent(up) / 2, extent(right) / 2 / st.aspect) * 1.15 || 1;
        cam.position.copy(centre).addScaledVector(dir, reach * 2);
        Object.assign(cam, { near: reach * 0.01, far: reach * 4, zoom: 1 });
        st.orthoFrustum();
      }
      cam.up.copy(up);
      cam.lookAt(centre);
      cam.updateProjectionMatrix();
      st.controls?.dispose();
      st.controls = new OrbitControls(cam, renderer.domElement);
      st.controls.target.copy(centre);
      st.controls.enableRotate = st.view === "3d";
      st.controls.screenSpacePanning = true;
      st.controls.zoomToCursor = true;
      st.controls.addEventListener("change", st.render);
      st.controls.update();
      st.camera = cam;
      gizmo.camera = cam;
      st.render();
    };
    const resize = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      renderer.setSize(w, h, false);
      labels.setSize(w, h);
      st.aspect = w / Math.max(1, h);
      st.persp.aspect = st.aspect;
      st.persp.updateProjectionMatrix();
      st.orthoFrustum();
      st.render();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    s.current = st;
    st.rebuild();
    resize();
    st.frame();
    return () => {
      observer.disconnect();
      gizmo.detach();
      gizmo.dispose();
      st.controls?.dispose();
      clear(scene);
      renderer.dispose();
      el.replaceChildren();
      s.current = null;
    };
  }, []);

  useEffect(() => {  // the model
    const st = s.current;
    if (!st) return undefined;
    let alive = true;
    const done = (geometry) => {
      if (!alive) return;
      st.mesh.geometry.dispose();
      st.mesh.geometry = geometry;
      st.hasPart = Boolean(geometry.attributes.position);
      st.setDown();
      st.rebuild();
      st.frame();
    };
    if (!modelUrl) {
      done(new THREE.BufferGeometry());
      return undefined;
    }
    new STLLoader().load(modelUrl, (geometry) => {
      geometry.center().computeVertexNormals();  // those in the file may be missing
      done(geometry);
    }, undefined, () => done(new THREE.BufferGeometry()));
    return () => { alive = false; };
  }, [modelUrl]);

  useEffect(() => {  // placement
    const st = s.current;
    if (!st) return;
    const k = (place.unitUm || 1) * (place.scale || 1);
    st.place = { ...place, raftUm, raftMarginUm };
    st.stretch.scale.set(...(place.stretch || [1, 1, 1]));
    st.mesh.scale.set(k * (place.mirror ? -1 : 1), k, k);
    st.part.quaternion.copy(toQuaternion(place));
    st.setDown();
    st.rebuild();
    st.render();
  }, [place, raftUm, raftMarginUm]);

  useEffect(() => {
    const st = s.current;
    if (!st) return;
    st.field = field;
    st.rebuild();
    st.frame();
  }, [field]);

  const tileKey = JSON.stringify(tiles || []);  // a running print's status brings the same ones again and again
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    st.tiles = JSON.parse(tileKey);
    st.rebuild();
    st.render();
  }, [tileKey]);

  useEffect(() => {
    const st = s.current;
    if (!st) return;
    st.view = view;
    st.frame(frame?.part);
  }, [view, frame]);

  useEffect(() => {
    const st = s.current;
    if (!st) return;
    st.tool = tool;
    if (tool === "move" || tool === "rotate") {
      st.gizmo.setMode(tool === "move" ? "translate" : "rotate");
      st.gizmo.showZ = tool === "rotate";  // the part always stands on the floor
      st.gizmo.attach(st.part);
    } else {
      st.gizmo.detach();
    }
    st.render();
  }, [tool]);

  useEffect(() => { if (s.current) s.current.onPlace = onPlace; });

  useEffect(() => {
    const st = s.current;
    if (!st) return;
    st.plane.visible = layerZ != null;
    st.plane.position.z = layerZ || 0;
    st.mesh.material.color.set(fits === false ? 0xef5350 : 0x8ab4f8);
    st.render();
  }, [layerZ, fits]);

  return (
    <Box sx={{ position: "relative", isolation: "isolate", width: "100%", height, borderRadius: 1, overflow: "hidden", bgcolor: "#1b1b1b" }}>
      <Box ref={boxRef} sx={{ position: "absolute", inset: 0 }} />
      {!modelUrl && (
        <Typography variant="caption" sx={{ position: "absolute", left: 8, bottom: 6, color: "#aaa" }}>
          No model: upload an STL.
        </Typography>
      )}
    </Box>
  );
};

export default PrintScene;
