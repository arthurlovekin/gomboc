function isAsciiStl(buffer) {
  const bytes = new Uint8Array(buffer);
  const start = new TextDecoder("latin1").decode(bytes.slice(0, 80)).trimStart().toLowerCase();
  const startsSolid = start.startsWith("solid");
  if (bytes.length >= 84) {
    const view = new DataView(buffer);
    const count = view.getUint32(80, true);
    const expected = 84 + count * 50;
    if (expected === bytes.length) {
      const text = new TextDecoder("latin1").decode(bytes).toLowerCase();
      const hasTokens = text.includes("facet") && text.includes("vertex") && text.includes("endsolid");
      let printable = 0;
      for (const b of bytes) {
        if (b === 9 || b === 10 || b === 13 || (b >= 32 && b <= 126)) printable++;
      }
      const mostlyText = printable / bytes.length >= 0.95;
      return startsSolid && hasTokens && mostlyText;
    }
  }
  const text = new TextDecoder("latin1").decode(bytes).toLowerCase();
  return startsSolid || (text.includes("facet") && text.includes("vertex") && text.includes("endsolid"));
}

function loadAscii(buffer) {
  const text = new TextDecoder("utf-8").decode(buffer);
  const corners = [];
  for (const line of text.split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] && parts[0].toLowerCase() === "vertex" && parts.length >= 4) {
      corners.push([Number(parts[1]), Number(parts[2]), Number(parts[3])]);
    }
  }
  const triangles = [];
  for (let i = 0; i + 2 < corners.length; i += 3) {
    triangles.push([corners[i], corners[i + 1], corners[i + 2]]);
  }
  return triangles;
}

function loadBinary(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 84) throw new Error("empty mesh");
  const count = view.getUint32(80, true);
  const triangles = [];
  let offset = 84;
  for (let i = 0; i < count; i++) {
    offset += 12;
    const tri = [];
    for (let k = 0; k < 3; k++) {
      tri.push([view.getFloat32(offset, true), view.getFloat32(offset + 4, true), view.getFloat32(offset + 8, true)]);
      offset += 12;
    }
    offset += 2;
    triangles.push(tri);
  }
  return triangles;
}

export function loadStl(buffer) {
  const triangles = isAsciiStl(buffer) ? loadAscii(buffer) : loadBinary(buffer);
  if (!triangles.length) throw new Error("empty mesh");
  return triangles;
}

export function encodeBinaryStl(vertices, faces, normals) {
  const buffer = new ArrayBuffer(84 + faces.length * 50);
  const view = new DataView(buffer);
  const header = "gomboc polyhedron editor";
  for (let i = 0; i < 80; i++) view.setUint8(i, i < header.length ? header.charCodeAt(i) : 0);
  view.setUint32(80, faces.length, true);
  let offset = 84;
  faces.forEach((face, fi) => {
    const n = normals ? normals[fi] : [0, 0, 0];
    view.setFloat32(offset, n[0], true);
    view.setFloat32(offset + 4, n[1], true);
    view.setFloat32(offset + 8, n[2], true);
    offset += 12;
    for (const vi of face) {
      const p = vertices[vi];
      view.setFloat32(offset, p[0], true);
      view.setFloat32(offset + 4, p[1], true);
      view.setFloat32(offset + 8, p[2], true);
      offset += 12;
    }
    view.setUint16(offset, 0, true);
    offset += 2;
  });
  return buffer;
}

export function downloadBlob(buffer, filename) {
  const blob = new Blob([buffer], { type: "model/stl" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
