"""Stable-down views of a certified or candidate mesh.

`python -m eval.render mesh.stl --out prefix` writes `prefix-front.png` and
`prefix-back.png`. The unique stable support face is rotated to the bottom.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.validator import prepare_mesh, validate_stl


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        raise ValueError("zero direction")
    return v / n


def rotation_stable_down(outward_normal: np.ndarray) -> np.ndarray:
    """Rotation that sends the stable outward normal to -Z."""
    source = _unit(np.asarray(outward_normal, dtype=np.float64))
    target = np.array([0.0, 0.0, -1.0])
    axis = np.cross(source, target)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.dot(source, target))
    if sine <= 1e-15:
        if cosine > 0.0:
            return np.eye(3)
        return np.diag([1.0, -1.0, -1.0])
    axis = axis / sine
    kx, ky, kz = axis
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)


def _stable_normal(report: dict, welded) -> np.ndarray:
    stable = [item for item in report.get("equilibria") or [] if item["kind"] == "stable"]
    if len(stable) != 1:
        raise ValueError("stable-down view needs exactly one stable support")
    normals = face_normals(welded)
    face_ids = stable[0].get("merged_face_ids") or [stable[0]["index"]]
    return normals[int(min(face_ids))]


def render_views(vertices: np.ndarray, faces: np.ndarray, out_prefix: str) -> list[str]:
    paths = []
    for name, elev, azim in (("front", 18.0, -60.0), ("back", 18.0, 120.0)):
        fig = plt.figure(figsize=(5.0, 5.0))
        axis = fig.add_subplot(111, projection="3d")
        collection = Poly3DCollection(
            vertices[faces],
            facecolor=(0.75, 0.78, 0.82, 1.0),
            edgecolor=(0.15, 0.15, 0.15, 1.0),
            linewidths=0.4,
        )
        axis.add_collection3d(collection)
        center = vertices.mean(axis=0)
        span = float(np.max(np.linalg.norm(vertices - center, axis=1)))
        axis.set_xlim(center[0] - span, center[0] + span)
        axis.set_ylim(center[1] - span, center[1] + span)
        axis.set_zlim(center[2] - span, center[2] + span)
        axis.view_init(elev=elev, azim=azim)
        axis.set_axis_off()
        path = f"{out_prefix}-{name}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def render_stable_down(stl_path: str, out_prefix: str) -> dict:
    report = validate_stl(stl_path)
    triangles = load_triangles(stl_path)
    welded, _scaled = prepare_mesh(triangles)
    normal = _stable_normal(report, welded)
    rotation = rotation_stable_down(normal)
    vertices = welded.vertices @ rotation.T
    paths = render_views(vertices, welded.faces, out_prefix)
    return {"report": report, "images": paths, "stable_normal": normal.tolist()}


def main():
    parser = argparse.ArgumentParser(description="Render a stable-down view.")
    parser.add_argument("stl_path")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result = render_stable_down(args.stl_path, args.out)
    print("wrote", ", ".join(result["images"]))


if __name__ == "__main__":
    main()
