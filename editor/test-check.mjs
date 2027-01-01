import { evenSampleVerifiedBody } from "./js/sample.mjs";
import { runPolyhedralCheck } from "./js/check.mjs";
import { encodeBinaryStl, loadStl } from "./js/stl.mjs";
import { splitFaceAtCorner } from "./js/ops.mjs";
import { inspectConvexity } from "./js/check.mjs";

function assert(cond, message) {
  if (!cond) throw new Error(message);
}

const mesh = evenSampleVerifiedBody(2);
assert(mesh.vertices.length === 162, `expected 162 vertices, got ${mesh.vertices.length}`);
assert(mesh.faces.length === 320, `expected 320 faces, got ${mesh.faces.length}`);

const report = runPolyhedralCheck(mesh.vertices, mesh.faces);
assert(report.convex === true, "start mesh should be convex");
assert(report.watertight === true, "start mesh should be watertight");
assert(report.mergedFaces === 320, `merged faces ${report.mergedFaces}`);
assert(report.counts.S === 159, `S=${report.counts.S}`);
assert(report.counts.U === 105, `U=${report.counts.U}`);
assert(report.counts.saddle === 262, `saddle=${report.counts.saddle}`);
assert(Math.abs(report.radius.range - 0.13050077270734844) < 1e-6, `range ${report.radius.range}`);
assert(Math.abs(report.com[0] + 0.0051605255205296584) < 1e-6, `com x ${report.com[0]}`);

const stl = encodeBinaryStl(mesh.vertices, mesh.faces, report.normals);
const loaded = loadStl(stl);
assert(loaded.length === 320, "saved STL should reload 320 triangles");

const split = splitFaceAtCorner(mesh, 0, mesh.faces[0][0]);
const splitInfo = inspectConvexity(split.vertices, split.faces);
assert(splitInfo.watertight, `split should stay watertight: ${splitInfo.error || ""}`);

console.log(JSON.stringify({
  vertices: mesh.vertices.length,
  faces: mesh.faces.length,
  mergedFaces: report.mergedFaces,
  counts: report.counts,
  range: report.radius.range,
  com: report.com,
  splitFaces: split.faces.length,
}, null, 2));
