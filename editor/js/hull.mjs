import { add, centroid, cross, dist, dot, norm, scale, sub, unit } from "./math.mjs";

function faceNormal(vertices, face) {
  return cross(sub(vertices[face[1]], vertices[face[0]]), sub(vertices[face[2]], vertices[face[0]]));
}

function orientOutward(vertices, faces, center = null) {
  const origin = center || centroid(vertices);
  return faces.map((face) => {
    const n = faceNormal(vertices, face);
    const mid = scale(add(add(vertices[face[0]], vertices[face[1]]), vertices[face[2]]), 1 / 3);
    if (dot(n, sub(mid, origin)) < 0) return [face[0], face[2], face[1]];
    return face.slice();
  });
}

function hullCenter(vertices, faces) {
  const ids = new Set();
  for (const face of faces) {
    ids.add(face[0]);
    ids.add(face[1]);
    ids.add(face[2]);
  }
  return centroid([...ids].map((i) => vertices[i]));
}

function tetraVolume(vertices, a, b, c, d) {
  return Math.abs(dot(sub(vertices[b], vertices[a]), cross(sub(vertices[c], vertices[a]), sub(vertices[d], vertices[a]))));
}

function initialSimplex(vertices) {
  const n = vertices.length;
  if (n < 4) throw new Error("convex hull needs at least 4 points");
  let i0 = 0;
  let i1 = 1;
  let best = -1;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = dist(vertices[i], vertices[j]);
      if (d > best) {
        best = d;
        i0 = i;
        i1 = j;
      }
    }
  }
  let i2 = -1;
  best = -1;
  const axis = sub(vertices[i1], vertices[i0]);
  for (let i = 0; i < n; i++) {
    if (i === i0 || i === i1) continue;
    const area = norm(cross(axis, sub(vertices[i], vertices[i0])));
    if (area > best) {
      best = area;
      i2 = i;
    }
  }
  if (i2 < 0 || best <= 1e-18) throw new Error("points are colinear");
  let i3 = -1;
  best = -1;
  const nrm = faceNormal(vertices, [i0, i1, i2]);
  for (let i = 0; i < n; i++) {
    if (i === i0 || i === i1 || i === i2) continue;
    const vol = Math.abs(dot(nrm, sub(vertices[i], vertices[i0])));
    if (vol > best) {
      best = vol;
      i3 = i;
    }
  }
  if (i3 < 0 || best <= 1e-18) throw new Error("points are coplanar");
  return [i0, i1, i2, i3];
}

function edgeKey(a, b) {
  return a < b ? `${a},${b}` : `${b},${a}`;
}

export function convexHullMesh(points) {
  const vertices = points.map((p) => p.slice());
  const [i0, i1, i2, i3] = initialSimplex(vertices);
  let faces = orientOutward(
    vertices,
    [
      [i0, i1, i2],
      [i0, i3, i1],
      [i1, i3, i2],
      [i2, i3, i0],
    ],
    centroid([vertices[i0], vertices[i1], vertices[i2], vertices[i3]]),
  );
  const used = new Set([i0, i1, i2, i3]);
  const eps = 1e-12 * Math.max(1, ...vertices.map((v) => dist(v, [0, 0, 0])));

  const visible = (face, point) => {
    const n = faceNormal(vertices, face);
    return dot(n, sub(point, vertices[face[0]])) > eps * (norm(n) || 1);
  };

  for (let pi = 0; pi < vertices.length; pi++) {
    if (used.has(pi)) continue;
    const point = vertices[pi];
    const vis = [];
    for (let fi = 0; fi < faces.length; fi++) {
      if (visible(faces[fi], point)) vis.push(fi);
    }
    if (!vis.length) continue;
    used.add(pi);
    const visSet = new Set(vis);
    const edgeCount = new Map();
    const directed = new Map();
    for (const fi of vis) {
      const face = faces[fi];
      for (const [a, b] of [
        [face[0], face[1]],
        [face[1], face[2]],
        [face[2], face[0]],
      ]) {
        const key = edgeKey(a, b);
        edgeCount.set(key, (edgeCount.get(key) || 0) + 1);
        directed.set(key, [a, b]);
      }
    }
    const kept = [];
    for (let fi = 0; fi < faces.length; fi++) {
      if (!visSet.has(fi)) kept.push(faces[fi]);
    }
    for (const [key, count] of edgeCount) {
      if (count !== 1) continue;
      const [a, b] = directed.get(key);
      kept.push([b, a, pi]);
    }
    const nextFaces = kept.filter((face) => norm(faceNormal(vertices, face)) > 1e-18);
    faces = orientOutward(vertices, nextFaces, hullCenter(vertices, nextFaces));
  }

  const onHull = [...new Set(faces.flat())].sort((a, b) => a - b);
  const remap = new Map(onHull.map((old, i) => [old, i]));
  const hullVerts = onHull.map((i) => vertices[i]);
  const hullFaces = faces.map((face) => face.map((i) => remap.get(i)));
  return { vertices: hullVerts, faces: orientOutward(hullVerts, hullFaces, centroid(hullVerts)) };
}

export function hullOfVertices(vertices) {
  return convexHullMesh(vertices);
}
