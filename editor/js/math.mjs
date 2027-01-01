export function vec(x = 0, y = 0, z = 0) {
  return [x, y, z];
}

export function clone(v) {
  return [v[0], v[1], v[2]];
}

export function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function mul(a, b) {
  return [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
}

export function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function norm2(a) {
  return dot(a, a);
}

export function norm(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function unit(a) {
  const n = norm(a);
  if (n <= 0) return [0, 0, 0];
  return [a[0] / n, a[1] / n, a[2] / n];
}

export function lerp(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export function dist(a, b) {
  return norm(sub(a, b));
}

export function almostEqual(a, b, tol) {
  return dist(a, b) <= tol;
}

export function centroid(points) {
  const c = [0, 0, 0];
  if (!points.length) return c;
  for (const p of points) {
    c[0] += p[0];
    c[1] += p[1];
    c[2] += p[2];
  }
  const inv = 1 / points.length;
  return [c[0] * inv, c[1] * inv, c[2] * inv];
}

export function boundingBoxDiagonal(vertices) {
  if (!vertices.length) return 0;
  let minx = Infinity, miny = Infinity, minz = Infinity;
  let maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
  for (const v of vertices) {
    if (v[0] < minx) minx = v[0];
    if (v[1] < miny) miny = v[1];
    if (v[2] < minz) minz = v[2];
    if (v[0] > maxx) maxx = v[0];
    if (v[1] > maxy) maxy = v[1];
    if (v[2] > maxz) maxz = v[2];
  }
  return Math.hypot(maxx - minx, maxy - miny, maxz - minz);
}

export function rotateAroundAxis(point, origin, axis, angle) {
  const u = unit(axis);
  if (norm(u) === 0) return clone(point);
  const p = sub(point, origin);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const term1 = scale(p, c);
  const term2 = scale(cross(u, p), s);
  const term3 = scale(u, dot(u, p) * (1 - c));
  return add(origin, add(term1, add(term2, term3)));
}

export function projectOnPlane(point, origin, normal) {
  const n = unit(normal);
  const d = dot(sub(point, origin), n);
  return sub(point, scale(n, d));
}

export function orthonormalBasis(normal) {
  const n = unit(normal);
  const helper = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const u = unit(cross(helper, n));
  const v = cross(n, u);
  return { n, u, v };
}

export function pointSegmentDistance(p, a, b) {
  const ab = sub(b, a);
  const length2 = dot(ab, ab);
  if (length2 === 0) return dist(p, a);
  let t = dot(sub(p, a), ab) / length2;
  t = Math.min(1, Math.max(0, t));
  return dist(p, add(a, scale(ab, t)));
}

export function closestPointOnSegment(p, a, b) {
  const ab = sub(b, a);
  const length2 = dot(ab, ab);
  if (length2 === 0) return clone(a);
  let t = dot(sub(p, a), ab) / length2;
  t = Math.min(1, Math.max(0, t));
  return add(a, scale(ab, t));
}

export function mat3Identity() {
  return [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

export function mat3MulVec(m, v) {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

export function rotationToAlign(source, target) {
  const a = unit(source);
  const b = unit(target);
  const axis = cross(a, b);
  const sine = norm(axis);
  const cosine = dot(a, b);
  if (sine <= 1e-15) {
    if (cosine > 0) return mat3Identity();
    return [1, 0, 0, 0, -1, 0, 0, 0, -1];
  }
  const u = scale(axis, 1 / sine);
  const kx = u[0], ky = u[1], kz = u[2];
  const skew = [0, -kz, ky, kz, 0, -kx, -ky, kx, 0];
  const skew2 = [
    skew[0] * skew[0] + skew[1] * skew[3] + skew[2] * skew[6],
    skew[0] * skew[1] + skew[1] * skew[4] + skew[2] * skew[7],
    skew[0] * skew[2] + skew[1] * skew[5] + skew[2] * skew[8],
    skew[3] * skew[0] + skew[4] * skew[3] + skew[5] * skew[6],
    skew[3] * skew[1] + skew[4] * skew[4] + skew[5] * skew[7],
    skew[3] * skew[2] + skew[4] * skew[5] + skew[5] * skew[8],
    skew[6] * skew[0] + skew[7] * skew[3] + skew[8] * skew[6],
    skew[6] * skew[1] + skew[7] * skew[4] + skew[8] * skew[7],
    skew[6] * skew[2] + skew[7] * skew[5] + skew[8] * skew[8],
  ];
  const out = mat3Identity();
  for (let i = 0; i < 9; i++) {
    out[i] += sine * skew[i] + (1 - cosine) * skew2[i];
  }
  return out;
}
