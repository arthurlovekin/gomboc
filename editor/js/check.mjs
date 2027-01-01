import {
  add,
  boundingBoxDiagonal,
  cross,
  dist,
  dot,
  norm,
  pointSegmentDistance,
  scale,
  sub,
  unit,
} from "./math.mjs";
import {
  isWatertightManifold,
  meshFromIndexed,
  prepareFromTriangles,
  scaledTolerances,
} from "./topology.mjs";

function massProperties(mesh) {
  let volume = 0;
  const com = [0, 0, 0];
  for (const face of mesh.faces) {
    const a = mesh.vertices[face[0]];
    const b = mesh.vertices[face[1]];
    const c = mesh.vertices[face[2]];
    const signed = dot(a, cross(b, c)) / 6;
    volume += signed;
    const tetra = scale(add(add(a, b), c), 0.25);
    com[0] += signed * tetra[0];
    com[1] += signed * tetra[1];
    com[2] += signed * tetra[2];
  }
  if (!Number.isFinite(volume) || volume === 0) throw new Error("could not compute volume or COM");
  return {
    volume: Math.abs(volume),
    com: [com[0] / volume, com[1] / volume, com[2] / volume],
  };
}

export function faceNormals(mesh, com) {
  const normals = mesh.faces.map((face) => {
    const n = unit(cross(sub(mesh.vertices[face[1]], mesh.vertices[face[0]]), sub(mesh.vertices[face[2]], mesh.vertices[face[0]])));
    if (dot(n, sub(com, mesh.vertices[face[0]])) > 0) return scale(n, -1);
    return n;
  });
  return normals;
}

function allPairsConvex(mesh, normals, contactTol) {
  for (let i = 0; i < mesh.faces.length; i++) {
    const origin = mesh.vertices[mesh.faces[i][0]];
    for (const v of mesh.vertices) {
      if (dot(sub(v, origin), normals[i]) > contactTol) return false;
    }
  }
  return true;
}

export function isConvex(mesh, normals, contactTol) {
  if (!mesh.faces.length) return true;
  if (!mesh.edgeFaces.length || mesh.edgeFaces.some((ef) => ef[1] < 0)) {
    return allPairsConvex(mesh, normals, contactTol);
  }
  for (let ei = 0; ei < mesh.edges.length; ei++) {
    const [ia, ib] = mesh.edges[ei];
    const [f0, f1] = mesh.edgeFaces[ei];
    const opp0 = mesh.faces[f0][0] + mesh.faces[f0][1] + mesh.faces[f0][2] - ia - ib;
    const opp1 = mesh.faces[f1][0] + mesh.faces[f1][1] + mesh.faces[f1][2] - ia - ib;
    const signed1 = dot(sub(mesh.vertices[opp1], mesh.vertices[mesh.faces[f0][0]]), normals[f0]);
    const signed0 = dot(sub(mesh.vertices[opp0], mesh.vertices[mesh.faces[f1][0]]), normals[f1]);
    if (signed1 > contactTol || signed0 > contactTol) return false;
  }
  return true;
}

function inwardEdgeDistance(p, a, b, normal) {
  const edge = sub(b, a);
  const length = norm(edge);
  if (length === 0) return -Infinity;
  return dot(cross(edge, sub(p, a)), normal) / length;
}

function pointInTriangle(p, a, b, c, tol) {
  const normal = cross(sub(b, a), sub(c, a));
  const area2 = norm(normal);
  if (area2 < 1e-18) return false;
  const n = scale(normal, 1 / area2);
  const onInward =
    inwardEdgeDistance(p, a, b, n) >= 0 &&
    inwardEdgeDistance(p, b, c, n) >= 0 &&
    inwardEdgeDistance(p, c, a, n) >= 0;
  const distToEdge = Math.min(
    pointSegmentDistance(p, a, b),
    pointSegmentDistance(p, b, c),
    pointSegmentDistance(p, c, a),
  );
  return onInward || distToEdge <= tol;
}

function find(parent, i) {
  while (parent[i] !== i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

function union(parent, i, j) {
  const ri = find(parent, i);
  const rj = find(parent, j);
  if (ri !== rj) parent[rj] = ri;
}

export function coplanarFaceGroups(mesh, normals, contactTol) {
  const parent = mesh.faces.map((_, i) => i);
  for (const [f0, f1] of mesh.edgeFaces) {
    if (f0 < 0 || f1 < 0) continue;
    const n0 = normals[f0];
    const n1 = normals[f1];
    if (dot(n0, n1) <= 0) continue;
    if (norm(cross(n0, n1)) > contactTol) continue;
    const p0 = mesh.vertices[mesh.faces[f0][0]];
    const p1 = mesh.vertices[mesh.faces[f1][0]];
    if (Math.abs(dot(sub(p1, p0), n0)) <= contactTol) union(parent, f0, f1);
  }
  const groups = new Map();
  for (let i = 0; i < mesh.faces.length; i++) {
    const root = find(parent, i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(i);
  }
  return groups;
}

function pointOnMergedFace(proj, mesh, members, contactTol) {
  for (const fi of members) {
    const face = mesh.faces[fi];
    if (
      pointInTriangle(
        proj,
        mesh.vertices[face[0]],
        mesh.vertices[face[1]],
        mesh.vertices[face[2]],
        contactTol,
      )
    ) {
      return true;
    }
  }
  return false;
}

function outerBoundaryDistance(proj, mesh, members) {
  const memberSet = new Set(members);
  let best = Infinity;
  for (let ei = 0; ei < mesh.edges.length; ei++) {
    const [f0, f1] = mesh.edgeFaces[ei];
    const in0 = memberSet.has(f0);
    const in1 = memberSet.has(f1);
    if (in0 === in1) continue;
    const [ia, ib] = mesh.edges[ei];
    best = Math.min(best, pointSegmentDistance(proj, mesh.vertices[ia], mesh.vertices[ib]));
  }
  return best;
}

function stableFaces(mesh, com, normals, contactTol, boundaryTol) {
  const out = [];
  const groups = coplanarFaceGroups(mesh, normals, contactTol);
  for (const [root, members] of groups) {
    const i = Math.min(...members);
    const n = normals[i];
    const anchor = mesh.vertices[mesh.faces[i][0]];
    const signed = dot(sub(com, anchor), n);
    if (signed > contactTol) continue;
    const proj = sub(com, scale(n, signed));
    if (!pointOnMergedFace(proj, mesh, members, contactTol)) continue;
    if (outerBoundaryDistance(proj, mesh, members) <= boundaryTol) continue;
    out.push({
      kind: "stable",
      feature: "face",
      index: root,
      point: proj,
      mergedFaceIds: members.slice().sort((a, b) => a - b),
    });
  }
  return out;
}

function edgeWedgeOk(com, point, a, b, n0, n1, contactTol) {
  const edge = sub(b, a);
  const length = norm(edge);
  if (length <= contactTol) return false;
  const u = scale(edge, 1 / length);
  let n0p = unit(sub(n0, scale(u, dot(n0, u))));
  let n1p = unit(sub(n1, scale(u, dot(n1, u))));
  let direction = sub(point, com);
  direction = sub(direction, scale(u, dot(direction, u)));
  if (norm(direction) <= contactTol) return false;
  const d = unit(direction);
  if (dot(cross(n0p, n1p), u) < 0) {
    const tmp = n0p;
    n0p = n1p;
    n1p = tmp;
  }
  return dot(cross(n0p, d), u) >= -contactTol && dot(cross(d, n1p), u) >= -contactTol;
}

function saddleEdges(mesh, com, normals, contactTol, boundaryTol) {
  const out = [];
  for (let ei = 0; ei < mesh.edges.length; ei++) {
    const [ia, ib] = mesh.edges[ei];
    const [f0, f1] = mesh.edgeFaces[ei];
    if (f0 < 0 || f1 < 0) continue;
    const a = mesh.vertices[ia];
    const b = mesh.vertices[ib];
    const edge = sub(b, a);
    const length = norm(edge);
    if (length <= contactTol) continue;
    const u = scale(edge, 1 / length);
    const t = dot(sub(com, a), u);
    if (t <= boundaryTol || t >= length - boundaryTol) continue;
    const point = add(a, scale(u, t));
    const n0 = normals[f0];
    const n1 = normals[f1];
    if (norm(cross(n0, n1)) <= contactTol) continue;
    if (!edgeWedgeOk(com, point, a, b, n0, n1, contactTol)) continue;
    out.push({ kind: "saddle", feature: "edge", index: ei, point });
  }
  return out;
}

function unstableVertices(mesh, com, contactTol) {
  const out = [];
  mesh.vertices.forEach((point, vi) => {
    const toV = sub(point, com);
    const distCom = norm(toV);
    if (distCom <= contactTol) return;
    const normal = scale(toV, 1 / distCom);
    for (let i = 0; i < mesh.vertices.length; i++) {
      if (i === vi) continue;
      if (dot(sub(mesh.vertices[i], point), normal) > contactTol) return;
    }
    out.push({ kind: "unstable", feature: "vertex", index: vi, point: point.slice() });
  });
  return out;
}

export function supportEquilibria(mesh, com, contactTol) {
  const boundaryTol = Math.max(contactTol, 1e-12);
  const normals = faceNormals(mesh, com);
  return [
    ...stableFaces(mesh, com, normals, contactTol, boundaryTol),
    ...saddleEdges(mesh, com, normals, contactTol, boundaryTol),
    ...unstableVertices(mesh, com, contactTol),
  ];
}

export function radiusStats(vertices, com) {
  let minR = Infinity;
  let maxR = 0;
  const radii = vertices.map((v) => {
    const r = dist(v, com);
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    return r;
  });
  return {
    minRadius: minR,
    maxRadius: maxR,
    range: maxR > 0 ? (maxR - minR) / maxR : 0,
    radii,
  };
}

export function massOnly(vertices, faces) {
  const prepared = meshFromIndexed(vertices, faces);
  const mass = massProperties(prepared.mesh);
  return { mesh: prepared.mesh, tolerances: prepared.tolerances, ...mass };
}

export function inspectConvexity(vertices, faces) {
  try {
    const prepared = meshFromIndexed(vertices, faces);
    const mass = massProperties(prepared.mesh);
    const normals = faceNormals(prepared.mesh, mass.com);
    const watertight = isWatertightManifold(prepared.mesh);
    const convex = watertight && isConvex(prepared.mesh, normals, prepared.tolerances.contact);
    return { ok: true, convex, watertight, mesh: prepared.mesh, com: mass.com, volume: mass.volume };
  } catch (err) {
    return { ok: false, convex: false, watertight: false, error: String(err.message || err) };
  }
}

export function runPolyhedralCheck(vertices, faces) {
  const reasons = [];
  let prepared;
  try {
    prepared = meshFromIndexed(vertices, faces);
  } catch (err) {
    try {
      const triangles = faces.map((face) => face.map((i) => vertices[i].slice()));
      prepared = prepareFromTriangles(triangles);
    } catch (err2) {
      return {
        ok: false,
        convex: false,
        watertight: false,
        mergedFaces: null,
        counts: { S: 0, U: 0, saddle: 0 },
        equilibria: [],
        com: null,
        volume: null,
        radius: null,
        reasons: [String(err2.message || err.message || err2)],
      };
    }
  }
  const mesh = prepared.mesh;
  const mass = massProperties(mesh);
  const normals = faceNormals(mesh, mass.com);
  const watertight = isWatertightManifold(mesh);
  const convex = watertight && isConvex(mesh, normals, prepared.tolerances.contact);
  if (!watertight) reasons.push("mesh is not watertight or not 2-manifold");
  if (!convex) reasons.push("mesh is not convex");
  const groups = coplanarFaceGroups(mesh, normals, prepared.tolerances.contact);
  let equilibria = [];
  let counts = { S: 0, U: 0, saddle: 0 };
  if (watertight && convex) {
    equilibria = supportEquilibria(mesh, mass.com, prepared.tolerances.contact);
    counts = {
      S: equilibria.filter((e) => e.kind === "stable").length,
      U: equilibria.filter((e) => e.kind === "unstable").length,
      saddle: equilibria.filter((e) => e.kind === "saddle").length,
    };
    if (!(counts.S === 1 && counts.U === 1 && counts.saddle === 0)) {
      reasons.push(`support counts are S=${counts.S} U=${counts.U} saddle=${counts.saddle}, need S=1 U=1 saddle=0`);
    }
  }
  const radius = radiusStats(mesh.vertices, mass.com);
  return {
    ok: reasons.length === 0,
    convex,
    watertight,
    mergedFaces: groups.size,
    counts,
    equilibria,
    com: mass.com,
    volume: mass.volume,
    radius,
    mesh,
    normals,
    groups,
    reasons,
    tolerances: prepared.tolerances,
  };
}

export function mergedFaceOfTriangle(groups, triangleIndex) {
  for (const [root, members] of groups) {
    if (members.includes(triangleIndex)) return { root, members };
  }
  return { root: triangleIndex, members: [triangleIndex] };
}

export function groupFacesForDisplay(vertices, faces) {
  try {
    const prepared = meshFromIndexed(vertices, faces);
    const mass = massProperties(prepared.mesh);
    const normals = faceNormals(prepared.mesh, mass.com);
    return {
      mesh: prepared.mesh,
      groups: coplanarFaceGroups(prepared.mesh, normals, prepared.tolerances.contact),
      normals,
      com: mass.com,
    };
  } catch {
    return null;
  }
}

export function bboxDiag(vertices) {
  return boundingBoxDiagonal(vertices);
}

export { scaledTolerances };
