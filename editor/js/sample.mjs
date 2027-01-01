import { add, cross, dist, norm, scale, unit } from "./math.mjs";
import { convexHullMesh } from "./hull.mjs";

const PHASE = [2.48362049, -0.64244872, 0.35893107, 0.25649812, 0.01688372, -0.01932349];
const BETA = 0.071882;
const DELTA = 0.01118;
const CORRECTION_POWER = 3.9;
const DELTA3 = 0.00172;
const THIRD_POWER = 5.0;
const P4 = -0.0079;
const SCALE = 0.99625;
const THETA_U = 3.90126;
const POLAR_U = 1.5708;
const RIDGES = [
  [0.0027, 1.15, 1, 4],
  [0.0027, -1.15, 1, 4],
  [0.0005, 0.0, 1, 5],
];

export const START_BODY_NAME = "cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079";
export const START_SUBDIVISIONS = 2;

function harmonicPhase(polar) {
  let phase = PHASE[0] * polar;
  for (let i = 1; i < PHASE.length; i++) {
    phase += PHASE[i] * Math.sin(2 * i * polar);
  }
  return phase;
}

function legendreP4(polar) {
  const x = Math.cos(polar);
  return (35 * x ** 4 - 30 * x ** 2 + 3) / 8;
}

export function verifiedSmoothRadius(theta, polar) {
  const psi = theta - harmonicPhase(polar);
  const sine = Math.sin(polar);
  const helical =
    BETA * sine * Math.cos(psi) +
    DELTA * sine ** CORRECTION_POWER * Math.cos(2 * psi) +
    DELTA3 * sine ** THIRD_POWER * Math.cos(3 * psi);
  let radius = 1 + SCALE * helical + P4 * legendreP4(polar);
  for (const [amp, slope, harmonic, power] of RIDGES) {
    const ridge = THETA_U + slope * (polar - POLAR_U);
    radius += amp * sine ** power * Math.cos(harmonic * (theta - ridge));
  }
  return radius;
}

export function icosahedron() {
  const t = (1 + Math.sqrt(5)) / 2;
  const verts = [
    [-1, t, 0],
    [1, t, 0],
    [-1, -t, 0],
    [1, -t, 0],
    [0, -1, t],
    [0, 1, t],
    [0, -1, -t],
    [0, 1, -t],
    [t, 0, -1],
    [t, 0, 1],
    [-t, 0, -1],
    [-t, 0, 1],
  ].map((v) => unit(v));
  const faces = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
  ];
  return { vertices: verts, faces };
}

function subdivideOnce(vertices, faces) {
  const verts = vertices.map((v) => v.slice());
  const midpoint = new Map();
  const mid = (i, j) => {
    const key = i < j ? `${i},${j}` : `${j},${i}`;
    if (midpoint.has(key)) return midpoint.get(key);
    const point = unit(add(vertices[i], vertices[j]));
    const index = verts.length;
    verts.push(point);
    midpoint.set(key, index);
    return index;
  };
  const next = [];
  for (const [a, b, c] of faces) {
    const ab = mid(a, b);
    const bc = mid(b, c);
    const ca = mid(c, a);
    next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
  }
  return { vertices: verts, faces: next };
}

export function subdivideIcosahedron(subdivisions) {
  let mesh = icosahedron();
  for (let i = 0; i < subdivisions; i++) mesh = subdivideOnce(mesh.vertices, mesh.faces);
  return mesh;
}

export function directionsToAngles(direction) {
  const u = unit(direction);
  const polar = Math.acos(Math.min(1, Math.max(-1, u[2])));
  const theta = Math.atan2(u[1], u[0]);
  return { theta, polar };
}

export function samplePointsOnBody(directions, radiusFn = verifiedSmoothRadius) {
  return directions.map((direction) => {
    const { theta, polar } = directionsToAngles(direction);
    const radius = radiusFn(theta, polar);
    return scale(unit(direction), radius);
  });
}

export function evenSampleVerifiedBody(subdivisions = START_SUBDIVISIONS) {
  const { vertices } = subdivideIcosahedron(subdivisions);
  const points = samplePointsOnBody(vertices);
  return convexHullMesh(points);
}

export function analyticalOverlayMesh(subdivisions = 3) {
  return evenSampleVerifiedBody(subdivisions);
}

export function meshExtent(vertices) {
  let maxR = 0;
  for (const v of vertices) maxR = Math.max(maxR, norm(v));
  return maxR;
}

export function trianglesFromMesh(mesh) {
  return mesh.faces.map((face) => face.map((i) => mesh.vertices[i].slice()));
}

export function uniqueVertexCount(mesh) {
  const seen = new Set();
  for (const v of mesh.vertices) seen.add(v.map((x) => x.toFixed(12)).join(","));
  return seen.size;
}

export function edgeLengthCv(mesh) {
  const edges = new Set();
  for (const [a, b, c] of mesh.faces) {
    for (const [i, j] of [
      [a, b],
      [b, c],
      [c, a],
    ]) {
      edges.add(i < j ? `${i},${j}` : `${j},${i}`);
    }
  }
  const lengths = [...edges].map((key) => {
    const [i, j] = key.split(",").map(Number);
    return dist(mesh.vertices[i], mesh.vertices[j]);
  });
  const mean = lengths.reduce((s, x) => s + x, 0) / lengths.length;
  const variance = lengths.reduce((s, x) => s + (x - mean) ** 2, 0) / lengths.length;
  return Math.sqrt(variance) / mean;
}

export function faceNormal(vertices, face) {
  return cross(
    [
      vertices[face[1]][0] - vertices[face[0]][0],
      vertices[face[1]][1] - vertices[face[0]][1],
      vertices[face[1]][2] - vertices[face[0]][2],
    ],
    [
      vertices[face[2]][0] - vertices[face[0]][0],
      vertices[face[2]][1] - vertices[face[0]][1],
      vertices[face[2]][2] - vertices[face[0]][2],
    ],
  );
}
