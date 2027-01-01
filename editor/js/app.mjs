import { Viewer } from "./viewer.mjs";
import { evenSampleVerifiedBody, analyticalOverlayMesh, START_BODY_NAME, START_SUBDIVISIONS } from "./sample.mjs";
import { loadStl, encodeBinaryStl, downloadBlob } from "./stl.mjs";
import { assembleMesh, scaledTolerances } from "./topology.mjs";
import {
  groupFacesForDisplay,
  inspectConvexity,
  radiusStats,
  runPolyhedralCheck,
} from "./check.mjs";
import {
  cloneMesh,
  faceCentroid,
  faceNormalOf,
  facePlaneBasis,
  faceVertices,
  makeFacesCoplanar,
  rebuildHull,
  rotateMesh,
  rotateVertices,
  scaleMesh,
  splitFaceAtCorner,
  translateVertices,
} from "./ops.mjs";
import { add, dist, dot, rotationToAlign, scale, sub, unit } from "./math.mjs";

const canvas = document.getElementById("view");
const viewer = new Viewer(canvas);
const fileInput = document.getElementById("file-input");
const moveSizeInput = document.getElementById("move-size");
const checkPanel = document.getElementById("check-panel");
const warningEl = document.getElementById("warning");
const statusEl = document.getElementById("status");
const selectionLabel = document.getElementById("selection-label");
const toolLabel = document.getElementById("tool-label");
const meshLabel = document.getElementById("mesh-label");

const state = {
  mesh: null,
  assembled: null,
  groups: null,
  selectMode: "vertex",
  tool: "select",
  axisLock: null,
  planeNormal: false,
  selectedVertex: null,
  selectedEdge: null,
  selectedFaces: [],
  mergeFaces: [],
  undo: [],
  redo: [],
  check: null,
  overlay: false,
  overlayMesh: null,
  radiusColor: false,
  radiusT: null,
  dragging: null,
  lastPointer: null,
};

function moveSize() {
  const value = Number(moveSizeInput.value);
  return Number.isFinite(value) && value > 0 ? value : 0.01;
}

function snapshot() {
  state.undo.push(cloneMesh(state.mesh));
  if (state.undo.length > 80) state.undo.shift();
  state.redo = [];
}

function restore(mesh) {
  state.mesh = cloneMesh(mesh);
  state.check = null;
  state.radiusColor = false;
  state.radiusT = null;
  refreshAssembly();
  updateWarning();
  renderCheckPanel();
  draw();
}

function refreshAssembly() {
  try {
    const grouped = groupFacesForDisplay(state.mesh.vertices, state.mesh.faces);
    if (grouped) {
      state.assembled = grouped.mesh;
      state.groups = grouped.groups;
      state.mesh = { vertices: grouped.mesh.vertices.map((v) => v.slice()), faces: grouped.mesh.faces.map((f) => f.slice()) };
      return;
    }
  } catch {
    /* keep raw mesh */
  }
  try {
    state.assembled = assembleMesh(state.mesh.vertices, state.mesh.faces);
  } catch {
    state.assembled = {
      vertices: state.mesh.vertices,
      faces: state.mesh.faces,
      edges: uniqueEdges(state.mesh.faces),
      edgeFaces: [],
      vertexFaces: [],
      faceNeighbors: [],
    };
  }
  state.groups = null;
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

function selectedFaceTriangles() {
  if (!state.selectedFaces.length) return [];
  if (!state.groups) return state.selectedFaces.slice();
  const out = new Set();
  for (const fi of state.selectedFaces) {
    for (const members of state.groups.values()) {
      if (members.includes(fi)) members.forEach((m) => out.add(m));
    }
  }
  return [...out];
}

function expandFace(triangleIndex) {
  if (!state.groups) return [triangleIndex];
  for (const members of state.groups.values()) {
    if (members.includes(triangleIndex)) return members.slice();
  }
  return [triangleIndex];
}

function setStatus(text) {
  statusEl.textContent = text;
}

function updateWarning() {
  const info = inspectConvexity(state.mesh.vertices, state.mesh.faces);
  if (!info.ok) {
    warningEl.textContent = `Mesh warning: ${info.error}`;
    warningEl.classList.remove("hidden");
    return;
  }
  if (!info.convex) {
    warningEl.textContent = "This body is not convex. Hull rebuild stays a chosen tool (H).";
    warningEl.classList.remove("hidden");
    return;
  }
  warningEl.classList.add("hidden");
}

function renderCheckPanel() {
  if (!state.check) {
    checkPanel.dataset.checked = "false";
    checkPanel.innerHTML = "<p>The polyhedral check runs only when you press C or Check.</p>";
    viewer.setCheckMarkers(null);
    return;
  }
  const r = state.check;
  checkPanel.dataset.checked = "true";
  const radius = r.radius
    ? `${r.radius.minRadius.toFixed(6)} … ${r.radius.maxRadius.toFixed(6)} (range ${r.radius.range.toFixed(6)})`
    : "n/a";
  checkPanel.innerHTML = `
    <p class="${r.ok ? "ok" : "fail"}">${r.ok ? "Certificate counts match S=1 U=1 saddle=0." : "Check finished."}</p>
    <dl>
      <dt>Convex</dt><dd>${r.convex ? "yes" : "no"}</dd>
      <dt>Watertight</dt><dd>${r.watertight ? "yes" : "no"}</dd>
      <dt>Merged faces</dt><dd>${r.mergedFaces ?? "n/a"}</dd>
      <dt>Stable faces</dt><dd>${r.counts.S}</dd>
      <dt>Unstable vertices</dt><dd>${r.counts.U}</dd>
      <dt>Saddles</dt><dd>${r.counts.saddle}</dd>
      <dt>Radius range</dt><dd>${radius}</dd>
      <dt>Center of mass</dt><dd>${r.com ? r.com.map((x) => x.toFixed(5)).join(", ") : "n/a"}</dd>
    </dl>
    ${r.reasons.length ? `<p class="fail">${r.reasons.map(escapeHtml).join("<br>")}</p>` : ""}
  `;
  viewer.setCheckMarkers(r);
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function draw() {
  const selectedVertices = [];
  if (state.selectedVertex != null) selectedVertices.push(state.selectedVertex);
  if (state.selectedEdge != null && state.assembled) {
    const edge = state.assembled.edges[state.selectedEdge];
    if (edge) selectedVertices.push(edge[0], edge[1]);
  }
  viewer.setMesh(state.mesh, {
    selectedVertices,
    selectedEdges: state.selectedEdge != null ? [state.selectedEdge] : [],
    selectedFaces: selectedFaceTriangles(),
    radiusColors: state.radiusT,
    assembled: state.assembled,
  });
  viewer.setOverlay(state.overlayMesh, state.overlay);
  if (state.check) viewer.setCheckMarkers(state.check);
  viewer.render();
  updateLabels();
}

function updateLabels() {
  const bits = [];
  if (state.selectedVertex != null) bits.push(`vertex ${state.selectedVertex}`);
  if (state.selectedEdge != null) bits.push(`edge ${state.selectedEdge}`);
  if (state.selectedFaces.length) bits.push(`face ${state.selectedFaces[0]}`);
  if (state.mergeFaces.length) bits.push(`merge faces ${state.mergeFaces.join(", ")}`);
  selectionLabel.textContent = bits.length ? bits.join(" · ") : `No selection. Mode ${state.selectMode}.`;
  const lock = state.axisLock ? ` axis ${state.axisLock}` : "";
  const pn = state.tool === "P" ? (state.planeNormal ? " normal" : " plane") : "";
  toolLabel.textContent = `Tool: ${state.tool}${lock}${pn}`;
}

function applyMesh(next, message, reweld = true) {
  state.mesh = next;
  state.check = null;
  if (reweld) refreshAssembly();
  else {
    try {
      state.assembled = assembleMesh(state.mesh.vertices, state.mesh.faces);
    } catch {
      state.assembled = {
        vertices: state.mesh.vertices,
        faces: state.mesh.faces,
        edges: uniqueEdges(state.mesh.faces),
        edgeFaces: [],
        vertexFaces: [],
        faceNeighbors: [],
      };
    }
  }
  updateWarning();
  renderCheckPanel();
  draw();
  if (message) setStatus(message);
}

function commit(next, message) {
  snapshot();
  applyMesh(next, message);
}

function currentFaceIds() {
  const ids = selectedFaceTriangles();
  if (ids.length) return ids;
  if (state.selectedVertex != null && state.assembled) {
    const incident = state.assembled.vertexFaces[state.selectedVertex] || [];
    if (incident.length) return expandFace(incident[0]);
  }
  if (state.selectedEdge != null && state.assembled?.edgeFaces[state.selectedEdge]) {
    const f0 = state.assembled.edgeFaces[state.selectedEdge][0];
    if (f0 >= 0) return expandFace(f0);
  }
  return [];
}

function selectedVertexIndices() {
  if (state.selectMode === "vertex" && state.selectedVertex != null) return [state.selectedVertex];
  if (state.selectMode === "edge" && state.selectedEdge != null && state.assembled) {
    return state.assembled.edges[state.selectedEdge].slice();
  }
  if (state.selectMode === "face") return faceVertices(state.mesh, selectedFaceTriangles());
  if (state.selectedVertex != null) return [state.selectedVertex];
  return [];
}

function constraintDelta(rawDelta) {
  if (state.tool === "G" || state.tool === "select") {
    if (state.axisLock === "X") return [rawDelta[0], 0, 0];
    if (state.axisLock === "Y") return [0, rawDelta[1], 0];
    if (state.axisLock === "Z") return [0, 0, rawDelta[2]];
    return rawDelta;
  }
  const faces = currentFaceIds();
  if (state.tool === "P" && faces.length) {
    const basis = facePlaneBasis(state.mesh, faces);
    if (state.planeNormal) return scale(basis.n, dot(rawDelta, basis.n));
    return sub(rawDelta, scale(basis.n, dot(rawDelta, basis.n)));
  }
  if (state.tool === "L" && state.selectedVertex != null && state.selectedEdge != null && state.assembled) {
    const edge = state.assembled.edges[state.selectedEdge];
    const dir = unit(sub(state.mesh.vertices[edge[1]], state.mesh.vertices[edge[0]]));
    return scale(dir, dot(rawDelta, dir));
  }
  return rawDelta;
}

function nudge(direction) {
  const indices = selectedVertexIndices();
  if (!indices.length) return;
  const delta = constraintDelta(scale(direction, moveSize()));
  commit(translateVertices(state.mesh, indices, delta), "Nudged selection.");
}

function runCheck() {
  state.check = runPolyhedralCheck(state.mesh.vertices, state.mesh.faces);
  renderCheckPanel();
  draw();
  setStatus("Equilibrium check finished.");
}

function toggleRadiusColor() {
  if (state.radiusColor) {
    state.radiusColor = false;
    state.radiusT = null;
    draw();
    setStatus("Radius coloring off.");
    return;
  }
  try {
    const report = inspectConvexity(state.mesh.vertices, state.mesh.faces);
    const com = report.com || [0, 0, 0];
    const stats = radiusStats(state.mesh.vertices, com);
    const span = Math.max(stats.maxRadius - stats.minRadius, 1e-12);
    state.radiusT = stats.radii.map((r) => (r - stats.minRadius) / span);
    state.radiusColor = true;
    draw();
    setStatus("Vertices and edges colored by radius from the center of mass.");
  } catch (err) {
    setStatus(`Could not color by radius: ${err.message}`);
  }
}

function saveStl(stableDown = false) {
  let mesh = state.mesh;
  if (stableDown) {
    const report = state.check || runPolyhedralCheck(mesh.vertices, mesh.faces);
    const stable = (report.equilibria || []).filter((e) => e.kind === "stable");
    if (stable.length !== 1 || !report.normals) {
      setStatus("Stable-side down export needs exactly one stable face. Press C first.");
      return;
    }
    const faceId = Math.min(...(stable[0].mergedFaceIds || [stable[0].index]));
    const normal = report.normals[faceId];
    const rot = rotationToAlign(normal, [0, 0, -1]);
    mesh = rotateMesh(mesh, rot);
  }
  const grouped = groupFacesForDisplay(mesh.vertices, mesh.faces);
  const normals = grouped ? grouped.normals : null;
  const buffer = encodeBinaryStl(mesh.vertices, mesh.faces, normals);
  downloadBlob(buffer, stableDown ? "polyhedron-stable-down.stl" : "polyhedron.stl");
  setStatus(stableDown ? "Exported stable-side down STL." : "Saved STL.");
}

function loadTriangles(triangles, label) {
  const rawVerts = [];
  const index = new Map();
  const faces = [];
  const keyOf = (p) => p.map((x) => x.toFixed(9)).join(",");
  for (const tri of triangles) {
    const face = [];
    for (const p of tri) {
      const key = keyOf(p);
      if (!index.has(key)) {
        index.set(key, rawVerts.length);
        rawVerts.push(p.slice());
      }
      face.push(index.get(key));
    }
    faces.push(face);
  }
  state.mesh = { vertices: rawVerts, faces };
  state.undo = [];
  state.redo = [];
  state.check = null;
  state.selectedVertex = null;
  state.selectedEdge = null;
  state.selectedFaces = [];
  state.mergeFaces = [];
  meshLabel.textContent = label;
  refreshAssembly();
  updateWarning();
  renderCheckPanel();
  viewer.fit(state.mesh.vertices);
  draw();
}

function loadStart() {
  const sample = evenSampleVerifiedBody(START_SUBDIVISIONS);
  state.mesh = sample;
  meshLabel.textContent = `Even icosahedral sample, subdivisions ${START_SUBDIVISIONS}: ${START_BODY_NAME}`;
  refreshAssembly();
  updateWarning();
  renderCheckPanel();
  viewer.fit(state.mesh.vertices);
  draw();
  setStatus(`Loaded ${state.mesh.vertices.length} vertices and ${state.mesh.faces.length} triangles.`);
}

function pick(event) {
  const assembled = state.assembled || { edges: uniqueEdges(state.mesh.faces) };
  const hit = viewer.pick(event, { vertices: state.mesh.vertices, edges: assembled.edges, faces: state.mesh.faces }, state.selectMode);
  if (!hit) return;
  if (hit.kind === "vertex") {
    state.selectedVertex = hit.index;
    state.selectMode = "vertex";
  } else if (hit.kind === "edge") {
    state.selectedEdge = hit.index;
    state.selectMode = "edge";
    const edge = assembled.edges[hit.index];
    if (edge) state.selectedVertex = edge[0];
  } else if (hit.kind === "face") {
    const group = expandFace(hit.index);
    if (event.shiftKey) {
      state.mergeFaces = [...new Set([...state.mergeFaces, group[0]])].slice(-2);
    }
    state.selectedFaces = group;
    state.selectMode = "face";
  }
  draw();
}

function applyToolAction() {
  if (state.tool === "M") {
    const faces = state.mergeFaces.length === 2 ? state.mergeFaces : state.selectedFaces;
    if (state.mergeFaces.length < 2 && state.selectedFaces.length) {
      state.mergeFaces.push(state.selectedFaces[0]);
    }
    if (state.mergeFaces.length === 2) {
      commit(
        makeFacesCoplanar(state.mesh, expandFace(state.mergeFaces[0]), expandFace(state.mergeFaces[1])),
        "Made the two faces coplanar.",
      );
      state.mergeFaces = [];
    } else {
      setStatus("Select a second face, then press M again.");
    }
    return;
  }
  if (state.tool === "S") {
    if (!state.selectedFaces.length || state.selectedVertex == null) {
      setStatus("Select a face and a corner, then press S.");
      return;
    }
    try {
      commit(splitFaceAtCorner(state.mesh, state.selectedFaces[0], state.selectedVertex), "Split the face.");
    } catch (err) {
      setStatus(err.message);
    }
    return;
  }
  if (state.tool === "H") {
    const selected = selectedFaceTriangles();
    commit(rebuildHull(state.mesh, selected.length ? selected : null), selected.length ? "Rebuilt hull of selected faces." : "Rebuilt convex hull.");
  }
}

function beginDrag(event) {
  state.lastPointer = { x: event.clientX, y: event.clientY };
  const pan = event.button === 2 || event.shiftKey || event.button === 1;
  if (pan) {
    state.dragging = { kind: "pan" };
    return;
  }
  const assembled = state.assembled || { edges: uniqueEdges(state.mesh.faces) };
  if (state.tool === "R" && state.selectedFaces.length) {
    const faces = selectedFaceTriangles();
    const origin = faceCentroid(state.mesh, faces);
    const normal = faceNormalOf(state.mesh, faces);
    const handle = add(origin, scale(normal, 0.18));
    const screen = viewer.screenOf(handle);
    const rect = canvas.getBoundingClientRect();
    const d = Math.hypot(screen.x - (event.clientX - rect.left), screen.y - (event.clientY - rect.top));
    if (d < 18 || state.selectMode === "face") {
      snapshot();
      let axis = normal;
      let pivot = origin;
      if (state.selectedEdge != null && assembled.edges[state.selectedEdge]) {
        const edge = assembled.edges[state.selectedEdge];
        axis = sub(state.mesh.vertices[edge[1]], state.mesh.vertices[edge[0]]);
        pivot = state.mesh.vertices[edge[0]];
      }
      state.dragging = {
        kind: "rotate-face",
        faces,
        axis,
        pivot,
        start: viewer.cameraPlanePoint(event, origin),
        original: cloneMesh(state.mesh),
      };
      return;
    }
  }
  if (state.selectMode === "vertex" || state.tool === "select" || ["G", "P", "L", "T"].includes(state.tool)) {
    const hit = viewer.pick(event, { vertices: state.mesh.vertices, edges: assembled.edges, faces: state.mesh.faces }, "vertex");
    if (hit) {
      state.selectedVertex = hit.index;
      snapshot();
      const origin = state.mesh.vertices[hit.index];
      let tilt = null;
      if (state.tool === "T") {
        const faces = currentFaceIds();
        const ids = faces.length ? faceVertices(state.mesh, faces) : [];
        const others = ids.filter((i) => i !== hit.index);
        if (others.length >= 2) {
          tilt = { a: others[0], b: others[1] };
        }
      }
      state.dragging = {
        kind: state.tool === "T" ? "tilt" : "vertex",
        index: hit.index,
        origin: origin.slice(),
        start: viewer.cameraPlanePoint(event, origin),
        original: cloneMesh(state.mesh),
        tilt,
      };
      draw();
      return;
    }
  }
  pick(event);
  state.dragging = { kind: "orbit" };
}

function moveDrag(event) {
  if (!state.dragging) return;
  const dx = event.clientX - state.lastPointer.x;
  const dy = event.clientY - state.lastPointer.y;
  state.lastPointer = { x: event.clientX, y: event.clientY };
  if (state.dragging.kind === "orbit") {
    viewer.orbit(dx, dy);
    viewer.render();
    return;
  }
  if (state.dragging.kind === "pan") {
    viewer.pan(dx, dy);
    viewer.render();
    return;
  }
  if (state.dragging.kind === "vertex") {
    const now = viewer.cameraPlanePoint(event, state.dragging.origin);
    let delta = sub(now, state.dragging.start);
    delta = constraintDelta(delta);
    const next = cloneMesh(state.dragging.original);
    next.vertices[state.dragging.index] = add(state.dragging.origin, delta);
    applyMesh(next, null, false);
    return;
  }
  if (state.dragging.kind === "tilt" && state.dragging.tilt) {
    const now = viewer.cameraPlanePoint(event, state.dragging.origin);
    const axis = sub(state.mesh.vertices[state.dragging.tilt.b], state.dragging.original.vertices[state.dragging.tilt.a]);
    const pivot = state.dragging.original.vertices[state.dragging.tilt.a];
    const from = sub(state.dragging.origin, pivot);
    const to = sub(now, pivot);
    const angle = Math.atan2(dot(unit(axis), cross(from, to)), dot(unit(from), unit(to)));
    applyMesh(rotateVertices(state.dragging.original, [state.dragging.index], pivot, axis, angle), null, false);
    return;
  }
  if (state.dragging.kind === "rotate-face") {
    const origin = faceCentroid(state.dragging.original, state.dragging.faces);
    const now = viewer.cameraPlanePoint(event, origin);
    const from = sub(state.dragging.start, state.dragging.pivot);
    const to = sub(now, state.dragging.pivot);
    const axis = unit(state.dragging.axis);
    const angle = Math.atan2(dot(axis, cross(from, to)), dot(unit(from), unit(to)));
    const ids = faceVertices(state.dragging.original, state.dragging.faces);
    applyMesh(rotateVertices(state.dragging.original, ids, state.dragging.pivot, state.dragging.axis, angle), null, false);
  }
}

function endDrag() {
  if (state.dragging && ["vertex", "tilt", "rotate-face"].includes(state.dragging.kind)) {
    refreshAssembly();
    updateWarning();
    renderCheckPanel();
    draw();
  }
  state.dragging = null;
}

function undo() {
  if (!state.undo.length) return;
  state.redo.push(cloneMesh(state.mesh));
  restore(state.undo.pop());
}

function redo() {
  if (!state.redo.length) return;
  state.undo.push(cloneMesh(state.mesh));
  restore(state.redo.pop());
}

function onKey(event) {
  const tag = event.target && event.target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  const key = event.key;
  if ((event.ctrlKey || event.metaKey) && key.toLowerCase() === "s") {
    event.preventDefault();
    saveStl(false);
    return;
  }
  if (key === "z" || key === "Z") {
    if (event.shiftKey) redo();
    else undo();
    return;
  }
  if (key === "+" || key === "=") {
    commit(scaleMesh(state.mesh, 1.02), "Rescaled mesh up.");
    return;
  }
  if (key === "-" || key === "_") {
    commit(scaleMesh(state.mesh, 1 / 1.02), "Rescaled mesh down.");
    return;
  }
  const upper = key.length === 1 ? key.toUpperCase() : key;
  if (state.tool === "G" && ["X", "Y", "Z"].includes(upper) && !event.ctrlKey) {
    if (upper === "X" && event.shiftKey) return;
    state.axisLock = state.axisLock === upper ? null : upper;
    updateLabels();
    return;
  }
  if (state.tool === "P" && upper === "N") {
    state.planeNormal = !state.planeNormal;
    updateLabels();
    return;
  }
  if (upper === "C") return runCheck();
  if (upper === "V") {
    state.selectMode = "vertex";
    state.tool = "select";
    draw();
    return;
  }
  if (upper === "E") {
    state.selectMode = "edge";
    state.tool = "select";
    draw();
    return;
  }
  if (upper === "F") {
    state.selectMode = "face";
    state.tool = "select";
    draw();
    return;
  }
  if (upper === "G") {
    state.tool = "G";
    state.axisLock = null;
    updateLabels();
    return;
  }
  if (upper === "P") {
    state.tool = "P";
    state.planeNormal = false;
    updateLabels();
    return;
  }
  if (upper === "L") {
    state.tool = "L";
    updateLabels();
    return;
  }
  if (upper === "T") {
    state.tool = "T";
    updateLabels();
    return;
  }
  if (upper === "R") {
    state.tool = "R";
    updateLabels();
    return;
  }
  if (upper === "M") {
    state.tool = "M";
    applyToolAction();
    return;
  }
  if (upper === "S") {
    state.tool = "S";
    applyToolAction();
    return;
  }
  if (upper === "H") {
    state.tool = "H";
    applyToolAction();
    return;
  }
  if (upper === "A") {
    state.overlay = !state.overlay;
    if (state.overlay && !state.overlayMesh) {
      const overlay = analyticalOverlayMesh(3);
      state.overlayMesh = {
        vertices: overlay.vertices.map((v) => v.map((x) => x * 1.012)),
        faces: overlay.faces,
      };
    }
    draw();
    setStatus(state.overlay ? "Analytical certified helix overlay on." : "Analytical overlay off.");
    return;
  }
  if (upper === "K") return toggleRadiusColor();
  if (upper === "O") {
    fileInput.click();
    return;
  }
  if (upper === "X" && state.tool !== "G") {
    saveStl(true);
    return;
  }
  const step = moveSize();
  if (key === "ArrowLeft") return nudge([-step, 0, 0]);
  if (key === "ArrowRight") return nudge([step, 0, 0]);
  if (key === "ArrowUp") return nudge([0, step, 0]);
  if (key === "ArrowDown") return nudge([0, -step, 0]);
  if (key === "PageUp") return nudge([0, 0, step]);
  if (key === "PageDown") return nudge([0, 0, -step]);
}

function bind() {
  window.addEventListener("resize", () => {
    viewer.resize();
    viewer.render();
  });
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    beginDrag(event);
  });
  canvas.addEventListener("pointermove", moveDrag);
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    viewer.zoom(event.deltaY);
    viewer.render();
  }, { passive: false });
  window.addEventListener("keydown", onKey);
  document.getElementById("btn-check").addEventListener("click", runCheck);
  document.getElementById("btn-open").addEventListener("click", () => fileInput.click());
  document.getElementById("btn-save").addEventListener("click", () => saveStl(false));
  document.getElementById("btn-export").addEventListener("click", () => saveStl(true));
  document.getElementById("btn-overlay").addEventListener("click", () => onKey({ key: "A", target: document.body }));
  document.getElementById("btn-radius").addEventListener("click", toggleRadiusColor);
  document.getElementById("btn-undo").addEventListener("click", undo);
  document.getElementById("btn-redo").addEventListener("click", redo);
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectMode = btn.dataset.mode;
      state.tool = "select";
      draw();
    });
  });
  document.querySelectorAll("[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      onKey({ key: btn.dataset.tool, target: document.body, preventDefault() {} });
    });
  });
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    const buffer = await file.arrayBuffer();
    loadTriangles(loadStl(buffer), file.name);
    setStatus(`Loaded ${file.name}.`);
    fileInput.value = "";
  });
}

window.__editor = {
  state,
  runCheck,
  saveStl,
  loadStart,
  getCheckPanelText: () => checkPanel.innerText,
};

bind();
viewer.resize();
loadStart();
requestAnimationFrame(function loop() {
  viewer.render();
  requestAnimationFrame(loop);
});
