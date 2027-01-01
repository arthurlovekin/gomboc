import { boundingBoxDiagonal, cross, dist, dot, norm, sub } from "./math.mjs";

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

function clusterVertices(raw, weldTol) {
  const n = raw.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  if (weldTol > 0) {
    const cell = weldTol;
    const buckets = new Map();
    const keys = raw.map((p) => [Math.floor(p[0] / cell), Math.floor(p[1] / cell), Math.floor(p[2] / cell)]);
    keys.forEach((key, i) => {
      const id = key.join(",");
      if (!buckets.has(id)) buckets.set(id, []);
      buckets.get(id).push(i);
    });
    const tol2 = weldTol * weldTol;
    for (let i = 0; i < n; i++) {
      const [kx, ky, kz] = keys[i];
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            const bucket = buckets.get(`${kx + dx},${ky + dy},${kz + dz}`);
            if (!bucket) continue;
            for (const j of bucket) {
              if (j <= i) continue;
              const d = sub(raw[i], raw[j]);
              if (dot(d, d) <= tol2) union(parent, i, j);
            }
          }
        }
      }
    }
  } else {
    const exact = new Map();
    raw.forEach((point, i) => {
      const key = `${point[0]},${point[1]},${point[2]}`;
      if (exact.has(key)) union(parent, exact.get(key), i);
      else exact.set(key, i);
    });
  }
  const rootToIndex = new Map();
  const clusters = [];
  const inverse = new Array(n);
  for (let i = 0; i < n; i++) {
    const root = find(parent, i);
    let index = rootToIndex.get(root);
    if (index === undefined) {
      index = clusters.length;
      rootToIndex.set(root, index);
      clusters.push([]);
    }
    inverse[i] = index;
    clusters[index].push(i);
  }
  const vertices = clusters.map((members) => {
    const c = [0, 0, 0];
    for (const i of members) {
      c[0] += raw[i][0];
      c[1] += raw[i][1];
      c[2] += raw[i][2];
    }
    const inv = 1 / members.length;
    return [c[0] * inv, c[1] * inv, c[2] * inv];
  });
  return { vertices, inverse };
}

function canonicalOriented(face) {
  const [a, b, c] = face;
  if (a <= b && a <= c) return [a, b, c];
  if (b <= a && b <= c) return [b, c, a];
  return [c, a, b];
}

function directedEdges(face) {
  return [
    [face[0], face[1]],
    [face[1], face[2]],
    [face[2], face[0]],
  ];
}

function uniqueFaces(faces) {
  const groups = new Map();
  const order = [];
  for (const face of faces) {
    const oriented = canonicalOriented(face);
    const key = [...oriented].sort((a, b) => a - b).join(",");
    if (!groups.has(key)) {
      groups.set(key, new Map());
      order.push(key);
    }
    const bucket = groups.get(key);
    const ok = oriented.join(",");
    if (!bucket.has(ok)) bucket.set(ok, []);
    bucket.get(ok).push(oriented);
  }
  const decided = [];
  const pending = [];
  for (const key of order) {
    const orientations = groups.get(key);
    if (orientations.size === 1) decided.push([...orientations.keys()][0].split(",").map(Number));
    else if (orientations.size === 2) pending.push(key);
    else throw new Error("ambiguous face orientation");
  }
  const directed = new Set();
  for (const face of decided) {
    for (const [a, b] of directedEdges(face)) directed.add(`${a}>${b}`);
  }
  let unresolved = pending;
  while (unresolved.length) {
    const next = [];
    let progressed = false;
    for (const key of unresolved) {
      const candidates = [...groups.get(key).keys()].map((s) => s.split(",").map(Number));
      const compatible = candidates.filter((face) =>
        directedEdges(face).every(([a, b]) => !directed.has(`${a}>${b}`)),
      );
      if (compatible.length === 1) {
        decided.push(compatible[0]);
        for (const [a, b] of directedEdges(compatible[0])) directed.add(`${a}>${b}`);
        progressed = true;
      } else if (compatible.length === 0) {
        throw new Error("ambiguous face orientation");
      } else {
        next.push(key);
      }
    }
    if (!progressed) throw new Error("ambiguous face orientation");
    unresolved = next;
  }
  return decided;
}

export function assembleMesh(vertices, faces) {
  const edgeMap = new Map();
  faces.forEach((face, fi) => {
    for (const [a, b] of [
      [face[0], face[1]],
      [face[1], face[2]],
      [face[2], face[0]],
    ]) {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (!edgeMap.has(key)) edgeMap.set(key, []);
      edgeMap.get(key).push(fi);
    }
  });
  const edges = [];
  const edgeFaces = [];
  for (const [key, adj] of edgeMap) {
    if (adj.length > 2) throw new Error("non-manifold edge");
    const [a, b] = key.split(",").map(Number);
    edges.push([a, b]);
    edgeFaces.push(adj.length === 1 ? [adj[0], -1] : [adj[0], adj[1]]);
  }
  const vertexFaces = Array.from({ length: vertices.length }, () => []);
  faces.forEach((face, fi) => {
    for (const vi of face) vertexFaces[vi].push(fi);
  });
  const faceNeighbors = Array.from({ length: faces.length }, () => []);
  for (const adj of edgeMap.values()) {
    if (adj.length === 2) {
      faceNeighbors[adj[0]].push(adj[1]);
      faceNeighbors[adj[1]].push(adj[0]);
    }
  }
  return { vertices, faces, edges, edgeFaces, vertexFaces, faceNeighbors };
}

export function weldTriangles(triangles, weldTol) {
  const raw = triangles.flatMap((tri) => tri.map((p) => p.slice()));
  const { vertices, inverse } = clusterVertices(raw, weldTol);
  let faces = [];
  for (let i = 0; i < inverse.length; i += 3) {
    faces.push([inverse[i], inverse[i + 1], inverse[i + 2]]);
  }
  faces = uniqueFaces(faces.filter((f) => f[0] !== f[1] && f[1] !== f[2] && f[2] !== f[0]));
  for (const face of faces) {
    const area = norm(cross(sub(vertices[face[1]], vertices[face[0]]), sub(vertices[face[2]], vertices[face[0]])));
    if (area <= weldTol * weldTol) throw new Error("degenerate faces after welding");
  }
  return assembleMesh(vertices, faces);
}

function directedEdgeMap(faces) {
  const directed = new Map();
  faces.forEach((face, fi) => {
    const [a, b, c] = face;
    for (const [start, end] of [
      [a, b],
      [b, c],
      [c, a],
    ]) {
      const key = start < end ? `${start},${end}` : `${end},${start}`;
      if (!directed.has(key)) directed.set(key, []);
      directed.get(key).push([fi, start, end]);
    }
  });
  return directed;
}

function signedVolume(vertices, faces) {
  let volume = 0;
  for (const face of faces) {
    const a = vertices[face[0]];
    const b = vertices[face[1]];
    const c = vertices[face[2]];
    volume += dot(a, cross(b, c));
  }
  return volume / 6;
}

export function orientMesh(welded) {
  const faces = welded.faces.map((f) => f.slice());
  if (!faces.length) throw new Error("mesh has no faces");
  if (!welded.edgeFaces.length || welded.edgeFaces.some((ef) => ef[0] < 0 || ef[1] < 0)) {
    throw new Error("mesh is not a closed manifold");
  }
  const directed = directedEdgeMap(faces);
  const flip = Array(faces.length).fill(false);
  const seen = Array(faces.length).fill(false);
  for (let start = 0; start < faces.length; start++) {
    if (seen[start]) continue;
    seen[start] = true;
    const stack = [start];
    while (stack.length) {
      const fi = stack.pop();
      let face = faces[fi].slice();
      if (flip[fi]) face = [face[0], face[2], face[1]];
      const [a, b, c] = face;
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ]) {
        const key = u < v ? `${u},${v}` : `${v},${u}`;
        const partners = directed.get(key) || [];
        if (partners.length !== 2) throw new Error("mesh is not a closed manifold");
        for (const [other, ou, ov] of partners) {
          if (other === fi) continue;
          const requiredFlip = ou === u && ov === v;
          if (seen[other]) {
            if (flip[other] !== requiredFlip) throw new Error("mesh orientation is inconsistent");
          } else {
            flip[other] = requiredFlip;
            seen[other] = true;
            stack.push(other);
          }
        }
      }
    }
  }
  for (let i = 0; i < faces.length; i++) {
    if (flip[i]) faces[i] = [faces[i][0], faces[i][2], faces[i][1]];
  }
  let signed = signedVolume(welded.vertices, faces);
  if (signed < 0) {
    for (let i = 0; i < faces.length; i++) faces[i] = [faces[i][0], faces[i][2], faces[i][1]];
    signed = -signed;
  }
  if (!Number.isFinite(signed) || signed === 0) throw new Error("could not orient mesh");
  return assembleMesh(welded.vertices.map((v) => v.slice()), faces);
}

export function isWatertightManifold(welded) {
  if (!welded.edgeFaces.length) return false;
  if (welded.edgeFaces.some((ef) => ef[0] < 0 || ef[1] < 0)) return false;
  const counts = new Map();
  for (const face of welded.faces) {
    for (const [a, b] of [
      [face[0], face[1]],
      [face[1], face[2]],
      [face[2], face[0]],
    ]) {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
  }
  return [...counts.values()].every((c) => c === 2);
}

export function scaledTolerances(vertices) {
  const diag = boundingBoxDiagonal(vertices);
  return {
    diag,
    weld: 1e-9 * diag,
    contact: 1e-8 * diag,
    height: 1e-10 * diag,
  };
}

export function prepareFromTriangles(triangles) {
  const raw = triangles.flatMap((tri) => tri);
  const prelim = scaledTolerances(raw);
  const welded = weldTriangles(triangles, prelim.weld);
  if (!isWatertightManifold(welded)) throw new Error("mesh is not watertight or not 2-manifold");
  const oriented = orientMesh(welded);
  const scaled = scaledTolerances(oriented.vertices);
  return { mesh: oriented, tolerances: scaled };
}

export function meshFromIndexed(vertices, faces) {
  const triangles = faces.map((face) => face.map((i) => vertices[i].slice()));
  return prepareFromTriangles(triangles);
}

export function neighborEdges(mesh, vertexIndex) {
  return mesh.edges
    .map((edge, i) => ({ edge, i }))
    .filter(({ edge }) => edge[0] === vertexIndex || edge[1] === vertexIndex);
}
