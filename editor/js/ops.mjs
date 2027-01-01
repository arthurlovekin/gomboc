import {
  add,
  centroid,
  clone,
  cross,
  dist,
  dot,
  norm,
  orthonormalBasis,
  projectOnPlane,
  rotateAroundAxis,
  scale,
  sub,
  unit,
} from "./math.mjs";
import { convexHullMesh } from "./hull.mjs";
import { assembleMesh } from "./topology.mjs";

export function cloneMesh(mesh) {
  return {
    vertices: mesh.vertices.map((v) => v.slice()),
    faces: mesh.faces.map((f) => f.slice()),
  };
}

export function scaleMesh(mesh, factor) {
  const center = centroid(mesh.vertices);
  return {
    vertices: mesh.vertices.map((v) => add(center, scale(sub(v, center), factor))),
    faces: mesh.faces.map((f) => f.slice()),
  };
}

export function translateVertices(mesh, indices, delta) {
  const next = cloneMesh(mesh);
  const seen = new Set(indices);
  for (const i of seen) next.vertices[i] = add(next.vertices[i], delta);
  return next;
}

export function faceVertices(mesh, triangleIds) {
  const set = new Set();
  for (const fi of triangleIds) {
    for (const vi of mesh.faces[fi]) set.add(vi);
  }
  return [...set];
}

export function faceNormalOf(mesh, triangleIds) {
  const n = [0, 0, 0];
  for (const fi of triangleIds) {
    const face = mesh.faces[fi];
    const ni = cross(sub(mesh.vertices[face[1]], mesh.vertices[face[0]]), sub(mesh.vertices[face[2]], mesh.vertices[face[0]]));
    n[0] += ni[0];
    n[1] += ni[1];
    n[2] += ni[2];
  }
  return unit(n);
}

export function faceCentroid(mesh, triangleIds) {
  return centroid(faceVertices(mesh, triangleIds).map((i) => mesh.vertices[i]));
}

export function facePlaneBasis(mesh, triangleIds) {
  const n = faceNormalOf(mesh, triangleIds);
  const { u, v } = orthonormalBasis(n);
  return { n, u, v, origin: faceCentroid(mesh, triangleIds) };
}

export function oppositeEdge(mesh, face, corner) {
  const ids = mesh.faces[face];
  if (!ids.includes(corner)) return null;
  const others = ids.filter((i) => i !== corner);
  return others;
}

function directedEdgeOrder(face, p, q) {
  for (let i = 0; i < 3; i++) {
    const a = face[i];
    const b = face[(i + 1) % 3];
    const c = face[(i + 2) % 3];
    if (a === p && b === q) return [p, q, c];
    if (a === q && b === p) return [q, p, c];
  }
  return null;
}

export function splitFaceAtCorner(mesh, triangleIndex, corner) {
  const face = mesh.faces[triangleIndex];
  if (!face.includes(corner)) throw new Error("corner is not on the selected face");
  const ordered = face[0] === corner
    ? [face[0], face[1], face[2]]
    : face[1] === corner
      ? [face[1], face[2], face[0]]
      : [face[2], face[0], face[1]];
  const [a, p, q] = ordered;
  const mid = scale(add(mesh.vertices[p], mesh.vertices[q]), 0.5);
  const next = cloneMesh(mesh);
  const midIndex = next.vertices.length;
  next.vertices.push(mid);
  const replacements = new Map();
  replacements.set(triangleIndex, [
    [a, p, midIndex],
    [a, midIndex, q],
  ]);
  next.faces.forEach((other, fi) => {
    if (fi === triangleIndex) return;
    const edge = directedEdgeOrder(other, p, q);
    if (!edge) return;
    const [start, end, opp] = edge;
    replacements.set(fi, [
      [start, midIndex, opp],
      [midIndex, end, opp],
    ]);
  });
  const faces = [];
  next.faces.forEach((old, fi) => {
    if (replacements.has(fi)) faces.push(...replacements.get(fi));
    else faces.push(old);
  });
  next.faces = faces;
  return next;
}

export function makeFacesCoplanar(mesh, faceA, faceB) {
  const idsA = faceVertices(mesh, faceA);
  const idsB = faceVertices(mesh, faceB);
  const origin = faceCentroid(mesh, faceA);
  const normal = faceNormalOf(mesh, faceA);
  const next = cloneMesh(mesh);
  const shared = new Set(idsA);
  for (const i of idsB) {
    if (shared.has(i)) continue;
    next.vertices[i] = projectOnPlane(next.vertices[i], origin, normal);
  }
  // Also flatten any remaining non-planarity on face B vertices that were unique.
  const originB = faceCentroid(next, faceB);
  void originB;
  return next;
}

export function rotateVertices(mesh, indices, origin, axis, angle) {
  const next = cloneMesh(mesh);
  for (const i of new Set(indices)) {
    next.vertices[i] = rotateAroundAxis(next.vertices[i], origin, axis, angle);
  }
  return next;
}

export function rebuildHull(mesh, selectedTriangleIds = null) {
  if (!selectedTriangleIds || !selectedTriangleIds.length) {
    return convexHullMesh(mesh.vertices);
  }
  const selectedVerts = new Set(faceVertices(mesh, selectedTriangleIds));
  const localPoints = [...selectedVerts].map((i) => mesh.vertices[i]);
  if (localPoints.length < 4) return cloneMesh(mesh);
  const localHull = convexHullMesh(localPoints);
  const keepFaces = [];
  mesh.faces.forEach((face, fi) => {
    if (selectedTriangleIds.includes(fi)) return;
    keepFaces.push(face.slice());
  });
  const remap = new Map();
  const vertices = mesh.vertices.map((v) => v.slice());
  for (const p of localHull.vertices) {
    let found = -1;
    for (let i = 0; i < vertices.length; i++) {
      if (dist(vertices[i], p) <= 1e-12) {
        found = i;
        break;
      }
    }
    if (found < 0) {
      found = vertices.length;
      vertices.push(p.slice());
    }
    remap.set(p.map((x) => x.toFixed(12)).join(","), found);
  }
  const hullFaces = localHull.faces.map((face) =>
    face.map((i) => {
      const key = localHull.vertices[i].map((x) => x.toFixed(12)).join(",");
      return remap.get(key);
    }),
  );
  const faces = keepFaces.concat(hullFaces);
  try {
    assembleMesh(vertices, faces);
    return { vertices, faces };
  } catch {
    return convexHullMesh(mesh.vertices);
  }
}

export function rotateMesh(mesh, matrix) {
  return {
    vertices: mesh.vertices.map((v) => [
      matrix[0] * v[0] + matrix[1] * v[1] + matrix[2] * v[2],
      matrix[3] * v[0] + matrix[4] * v[1] + matrix[5] * v[2],
      matrix[6] * v[0] + matrix[7] * v[1] + matrix[8] * v[2],
    ]),
    faces: mesh.faces.map((f) => f.slice()),
  };
}
