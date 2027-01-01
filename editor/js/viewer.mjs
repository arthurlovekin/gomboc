import * as THREE from "../vendor/three.module.js";
import { dist } from "./math.mjs";

const STABLE = 0x3dbe7a;
const UNSTABLE = 0xe25b4a;
const SADDLE = 0xe0b341;
const SELECT = 0xf2d16b;
const COM = 0x7ec8ff;

function colorForRadius(t) {
  const c = new THREE.Color();
  c.setHSL(0.66 * (1 - t), 0.75, 0.5);
  return c;
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x12151c);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
    this.target = new THREE.Vector3(0, 0, 0);
    this.spherical = { radius: 4.2, theta: 0.9, phi: 1.15 };
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 0.85);
    key.position.set(2.5, 3.2, 4.0);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x9bb7ff, 0.25);
    fill.position.set(-3, -1, -2);
    this.scene.add(fill);
    this.solid = null;
    this.edges = null;
    this.verts = null;
    this.highlight = null;
    this.overlay = null;
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.comMarker = null;
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.resize();
    this.updateCamera();
  }

  resize() {
    const width = this.canvas.clientWidth || 800;
    const height = this.canvas.clientHeight || 600;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / Math.max(height, 1);
    this.camera.updateProjectionMatrix();
  }

  fit(vertices) {
    if (!vertices.length) return;
    let minx = Infinity, miny = Infinity, minz = Infinity;
    let maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
    for (const v of vertices) {
      minx = Math.min(minx, v[0]); miny = Math.min(miny, v[1]); minz = Math.min(minz, v[2]);
      maxx = Math.max(maxx, v[0]); maxy = Math.max(maxy, v[1]); maxz = Math.max(maxz, v[2]);
    }
    this.target.set((minx + maxx) / 2, (miny + maxy) / 2, (minz + maxz) / 2);
    const diag = Math.hypot(maxx - minx, maxy - miny, maxz - minz);
    this.spherical.radius = Math.max(1.2, diag * 1.35);
    this.updateCamera();
  }

  updateCamera() {
    const { radius, theta, phi } = this.spherical;
    const sinPhi = Math.sin(phi);
    this.camera.position.set(
      this.target.x + radius * sinPhi * Math.cos(theta),
      this.target.y + radius * Math.cos(phi),
      this.target.z + radius * sinPhi * Math.sin(theta),
    );
    this.camera.lookAt(this.target);
  }

  orbit(dx, dy) {
    this.spherical.theta -= dx * 0.008;
    this.spherical.phi = Math.min(Math.PI - 0.05, Math.max(0.05, this.spherical.phi + dy * 0.008));
    this.updateCamera();
  }

  pan(dx, dy) {
    const panScale = this.spherical.radius * 0.0018;
    const right = new THREE.Vector3();
    const up = new THREE.Vector3();
    this.camera.matrixWorld.extractBasis(right, up, new THREE.Vector3());
    this.target.addScaledVector(right, -dx * panScale);
    this.target.addScaledVector(up, dy * panScale);
    this.updateCamera();
  }

  zoom(delta) {
    this.spherical.radius = Math.min(20, Math.max(1.2, this.spherical.radius * (delta > 0 ? 1.08 : 0.92)));
    this.updateCamera();
  }

  setPointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  }

  screenOf(point) {
    const v = new THREE.Vector3(point[0], point[1], point[2]).project(this.camera);
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: ((v.x + 1) / 2) * rect.width,
      y: ((-v.y + 1) / 2) * rect.height,
      z: v.z,
    };
  }

  pick(event, mesh, mode) {
    this.setPointer(event);
    const rect = this.canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    if (mode === "vertex") {
      let best = -1;
      let bestD = 22;
      mesh.vertices.forEach((p, i) => {
        const s = this.screenOf(p);
        if (s.z < -1 || s.z > 1) return;
        const d = Math.hypot(s.x - mx, s.y - my);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      });
      return best >= 0 ? { kind: "vertex", index: best } : null;
    }
    if (mode === "edge") {
      let best = -1;
      let bestD = 14;
      mesh.edges.forEach((edge, i) => {
        const a = this.screenOf(mesh.vertices[edge[0]]);
        const b = this.screenOf(mesh.vertices[edge[1]]);
        const d = pointSeg(mx, my, a.x, a.y, b.x, b.y);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      });
      return best >= 0 ? { kind: "edge", index: best } : null;
    }
    this.raycaster.setFromCamera(this.pointer, this.camera);
    if (!this.solid) return null;
    const hits = this.raycaster.intersectObject(this.solid, false);
    if (!hits.length) return null;
    return { kind: "face", index: hits[0].faceIndex };
  }

  cameraPlanePoint(event, origin) {
    this.setPointer(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const normal = new THREE.Vector3();
    this.camera.getWorldDirection(normal);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(
      normal,
      new THREE.Vector3(origin[0], origin[1], origin[2]),
    );
    const hit = new THREE.Vector3();
    this.raycaster.ray.intersectPlane(plane, hit);
    return hit ? [hit.x, hit.y, hit.z] : origin.slice();
  }

  visiblePoint(point) {
    this.raycaster.setFromCamera(
      (() => {
        const s = this.screenOf(point);
        const rect = this.canvas.getBoundingClientRect();
        return new THREE.Vector2((s.x / rect.width) * 2 - 1, -((s.y / rect.height) * 2 - 1));
      })(),
      this.camera,
    );
    if (!this.solid) return false;
    const hits = this.raycaster.intersectObject(this.solid, false);
    if (!hits.length) return false;
    const hit = hits[0].point;
    return dist([hit.x, hit.y, hit.z], point) < 0.03;
  }

  clearMarkers() {
    while (this.markers.children.length) {
      const child = this.markers.children.pop();
      child.geometry?.dispose();
      child.material?.dispose();
    }
    this.comMarker = null;
  }

  setCheckMarkers(report) {
    this.clearMarkers();
    if (!report || !report.com) return;
    const com = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 16, 12),
      new THREE.MeshBasicMaterial({ color: COM, depthTest: false }),
    );
    com.renderOrder = 10;
    com.position.set(report.com[0], report.com[1], report.com[2]);
    this.markers.add(com);
    this.comMarker = com;
    for (const eq of report.equilibria || []) {
      if (!this.visiblePoint(eq.point)) continue;
      const color = eq.kind === "stable" ? STABLE : eq.kind === "unstable" ? UNSTABLE : SADDLE;
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(eq.kind === "saddle" ? 0.016 : 0.02, 12, 10),
        new THREE.MeshBasicMaterial({ color }),
      );
      marker.position.set(eq.point[0], eq.point[1], eq.point[2]);
      this.markers.add(marker);
    }
  }

  setOverlay(overlayMesh, enabled) {
    if (this.overlay) {
      this.scene.remove(this.overlay);
      this.overlay.geometry.dispose();
      this.overlay.material.dispose();
      this.overlay = null;
    }
    if (!enabled || !overlayMesh) return;
    const geometry = meshGeometry(overlayMesh);
    const material = new THREE.MeshPhongMaterial({
      color: 0x88aadd,
      transparent: true,
      opacity: 0.18,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.overlay = new THREE.Mesh(geometry, material);
    this.scene.add(this.overlay);
  }

  setMesh(mesh, options = {}) {
    const {
      selectedVertices = [],
      selectedEdges = [],
      selectedFaces = [],
      radiusColors = null,
      assembled = null,
    } = options;
    if (this.solid) {
      this.scene.remove(this.solid);
      this.solid.geometry.dispose();
      this.solid.material.dispose();
    }
    if (this.edges) {
      this.scene.remove(this.edges);
      this.edges.geometry.dispose();
      this.edges.material.dispose();
    }
    if (this.verts) {
      this.scene.remove(this.verts);
      this.verts.geometry.dispose();
      this.verts.material.dispose();
    }
    if (this.highlight) {
      this.scene.remove(this.highlight);
      this.highlight.geometry.dispose();
      this.highlight.material.dispose();
      this.highlight = null;
    }
    const geometry = meshGeometry(mesh);
    const material = new THREE.MeshPhongMaterial({
      color: 0xc9b48a,
      shininess: 18,
      side: THREE.DoubleSide,
      flatShading: true,
      transparent: true,
      opacity: 0.92,
    });
    this.solid = new THREE.Mesh(geometry, material);
    this.scene.add(this.solid);

    const edgePositions = [];
    const edgeColors = [];
    const edges = assembled ? assembled.edges : uniqueEdges(mesh.faces);
    const selectedEdgeSet = new Set(selectedEdges);
    edges.forEach((edge, i) => {
      const a = mesh.vertices[edge[0]];
      const b = mesh.vertices[edge[1]];
      edgePositions.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      let color = new THREE.Color(0x2a3140);
      if (radiusColors) {
        const t = 0.5 * (radiusColors[edge[0]] + radiusColors[edge[1]]);
        color = colorForRadius(t);
      }
      if (selectedEdgeSet.has(i)) color = new THREE.Color(SELECT);
      edgeColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
    });
    const edgeGeo = new THREE.BufferGeometry();
    edgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(edgePositions, 3));
    edgeGeo.setAttribute("color", new THREE.Float32BufferAttribute(edgeColors, 3));
    this.edges = new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    this.scene.add(this.edges);

    const vertPos = [];
    const vertCol = [];
    const selectedVertSet = new Set(selectedVertices);
    mesh.vertices.forEach((p, i) => {
      vertPos.push(p[0], p[1], p[2]);
      let color = new THREE.Color(0xf0e6d2);
      if (radiusColors) color = colorForRadius(radiusColors[i]);
      if (selectedVertSet.has(i)) color = new THREE.Color(SELECT);
      vertCol.push(color.r, color.g, color.b);
    });
    const vertGeo = new THREE.BufferGeometry();
    vertGeo.setAttribute("position", new THREE.Float32BufferAttribute(vertPos, 3));
    vertGeo.setAttribute("color", new THREE.Float32BufferAttribute(vertCol, 3));
    this.verts = new THREE.Points(
      vertGeo,
      new THREE.PointsMaterial({ size: 0.028, vertexColors: true, sizeAttenuation: true }),
    );
    this.scene.add(this.verts);

    if (selectedFaces.length && this.solid) {
      const highlight = new THREE.MeshPhongMaterial({
        color: SELECT,
        transparent: true,
        opacity: 0.35,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const hg = highlightGeometry(mesh, selectedFaces);
      this.highlight = new THREE.Mesh(hg, highlight);
      this.scene.add(this.highlight);
    }
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}

function meshGeometry(mesh) {
  const positions = [];
  for (const face of mesh.faces) {
    for (const vi of face) {
      const p = mesh.vertices[vi];
      positions.push(p[0], p[1], p[2]);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

function highlightGeometry(mesh, faceIds) {
  const positions = [];
  for (const fi of faceIds) {
    const face = mesh.faces[fi];
    if (!face) continue;
    for (const vi of face) {
      const p = mesh.vertices[vi];
      positions.push(p[0], p[1], p[2]);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

function uniqueEdges(faces) {
  const seen = new Set();
  const edges = [];
  for (const face of faces) {
    for (const [a, b] of [
      [face[0], face[1]],
      [face[1], face[2]],
      [face[2], face[0]],
    ]) {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push(a < b ? [a, b] : [b, a]);
    }
  }
  return edges;
}

function pointSeg(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(px - ax, py - ay);
  let t = ((px - ax) * dx + (py - ay) * dy) / len2;
  t = Math.min(1, Math.max(0, t));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}
