"""Render closest polyhedral search meshes with recomputed equilibria.

Each solid is drawn stable-side down. A stable face is green, a visible
unstable vertex is red, and a saddle is marked only when that edge is
visible on the solid.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from bodies.mesh_radial import write_stl
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.render import rotation_stable_down
from eval.support import coplanar_face_groups, _outer_boundary_distance, _point_on_merged_face
from eval.validator import prepare_mesh, validate_stl
from search.halfplane import halfplane_mesh
from eval.score import score_mesh
from search.polyhedral_eval import merged_face_count

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
STATUS = Path(__file__).resolve().parents[1] / "results" / "polyhedral_search" / "status.json"

# Scheduled counts whose compact best reached S=2, U=2, saddle=2, plus the
# high-cap bests, which have different support counts.
CLOSEST_TARGETS = (6, 7, 8, 9, 10, 11, 12, 16, 48, 64, 80, 96)

ELEV = 32.0
AZIM = -48.0


def camera_direction(elev: float, azim: float) -> np.ndarray:
    elev_r = np.deg2rad(elev)
    azim_r = np.deg2rad(azim)
    return np.array(
        [
            np.cos(elev_r) * np.cos(azim_r),
            np.cos(elev_r) * np.sin(azim_r),
            np.sin(elev_r),
        ],
        dtype=np.float64,
    )


def _face_inside_margin(welded, com, members, normals, contact_tol) -> float:
    i = min(int(m) for m in members)
    normal = normals[i]
    anchor = welded.vertices[welded.faces[i][0]]
    signed = float(np.dot(com - anchor, normal))
    proj = com - signed * normal
    inside = _point_on_merged_face(proj, welded, members, contact_tol)
    boundary = _outer_boundary_distance(proj, welded, members)
    return float(boundary if inside else -boundary)


def choose_stable_down(report: dict, welded, scaled) -> dict:
    stable = [item for item in report.get("equilibria") or [] if item["kind"] == "stable"]
    if not stable:
        raise ValueError("no stable face to place downward")
    normals = face_normals(welded)
    com = np.asarray(report["com"], dtype=np.float64)
    best = None
    best_margin = float("-inf")
    for item in stable:
        members = item.get("merged_face_ids") or [item["index"]]
        margin = _face_inside_margin(welded, com, members, normals, scaled["contact"])
        if margin > best_margin:
            best_margin = margin
            best = item
    return best


def visible_faces(normals: np.ndarray, view: np.ndarray) -> np.ndarray:
    return np.asarray(normals @ view > 1e-8, dtype=bool)


def render_annotated(stl_path: Path, png_path: Path) -> dict:
    report = validate_stl(str(stl_path))
    geometry = merged_face_count(str(stl_path))
    welded, scaled = prepare_mesh(load_triangles(str(stl_path)))
    chosen = choose_stable_down(report, welded, scaled)
    normals = face_normals(welded)
    face_ids = chosen.get("merged_face_ids") or [chosen["index"]]
    rotation = rotation_stable_down(normals[int(min(face_ids))])
    vertices = welded.vertices @ rotation.T
    turned_normals = normals @ rotation.T
    view = camera_direction(ELEV, AZIM)
    face_visible = visible_faces(turned_normals, view)

    groups = coplanar_face_groups(welded, normals, scaled["contact"])
    stable_ids = set()
    for item in report.get("equilibria") or []:
        if item["kind"] == "stable":
            stable_ids.update(int(i) for i in (item.get("merged_face_ids") or [item["index"]]))

    face_colors = []
    for fi in range(welded.faces.shape[0]):
        if fi in stable_ids:
            face_colors.append((0.18, 0.62, 0.28, 1.0))
        else:
            face_colors.append((0.75, 0.78, 0.82, 1.0))

    fig = plt.figure(figsize=(6.2, 6.2))
    axis = fig.add_subplot(111, projection="3d")
    collection = Poly3DCollection(
        vertices[welded.faces],
        facecolors=face_colors,
        edgecolor=(0.15, 0.15, 0.15, 1.0),
        linewidths=0.35,
    )
    axis.add_collection3d(collection)

    marked = {"stable_faces": 0, "unstable_vertices": 0, "saddles": 0, "hidden_saddles": 0}
    for item in report.get("equilibria") or []:
        point = np.asarray(item["point"], dtype=np.float64) @ rotation.T
        # Lift markers slightly toward the camera so the solid does not hide them.
        lifted = point + 0.03 * float(np.max(np.ptp(vertices, axis=0))) * view
        if item["kind"] == "stable":
            marked["stable_faces"] += 1
            continue
        if item["kind"] == "unstable":
            incident = welded.vertex_faces[int(item["index"])]
            if any(face_visible[int(fi)] for fi in incident):
                axis.scatter(*lifted, c="red", s=54, depthshade=False, zorder=10)
                marked["unstable_vertices"] += 1
            continue
        if item["kind"] == "saddle":
            f0, f1 = welded.edge_faces[int(item["index"])]
            visible = bool(face_visible[int(f0)] or face_visible[int(f1)])
            if visible:
                axis.scatter(*lifted, c="#d97706", s=42, marker="D", depthshade=False, zorder=10)
                marked["saddles"] += 1
            else:
                marked["hidden_saddles"] += 1

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    center = 0.5 * (mins + maxs)
    extent = np.maximum(maxs - mins, 1e-6)
    pad = 0.08 * float(np.max(extent))
    axis.set_xlim(center[0] - 0.5 * extent[0] - pad, center[0] + 0.5 * extent[0] + pad)
    axis.set_ylim(center[1] - 0.5 * extent[1] - pad, center[1] + 0.5 * extent[1] + pad)
    axis.set_zlim(center[2] - 0.5 * extent[2] - pad, center[2] + 0.5 * extent[2] + pad)
    axis.set_box_aspect(tuple(extent + 2.0 * pad))
    axis.view_init(elev=ELEV, azim=AZIM)
    axis.set_axis_off()
    counts = report["support_counts"]
    axis.set_title(
        f"{geometry['merged_faces']} faces   "
        f"S={counts['S']} U={counts['U']} saddle={counts['saddle']}",
        fontsize=11,
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=130, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return {
        "report": report,
        "merged_faces": geometry["merged_faces"],
        "triangles": geometry["triangles"],
        "vertices": geometry["vertices"],
        "marked": marked,
        "png": str(png_path),
        "stl": str(stl_path),
        "groups": len(groups),
    }


def recover_and_render() -> list[dict]:
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    rows = []
    MEDIA.mkdir(parents=True, exist_ok=True)
    for target in CLOSEST_TARGETS:
        stored = status["best_by_count"][str(target)]
        normals = np.asarray(stored["planes"]["normals"], dtype=np.float64)
        offsets = np.asarray(stored["planes"]["offsets"], dtype=np.float64)
        vertices, faces = halfplane_mesh(normals, offsets)
        stl_path = MEDIA / f"closest-{target}f.stl"
        png_path = MEDIA / f"closest-{target}f.png"
        write_stl(str(stl_path), vertices, faces)
        rendered = render_annotated(stl_path, png_path)
        report = rendered["report"]
        welded, _scaled = prepare_mesh(load_triangles(str(stl_path)))
        score = score_mesh(report, welded.vertices) if report.get("com") is not None else None
        row = {
            "target_faces": target,
            "merged_faces": rendered["merged_faces"],
            "support_counts": report["support_counts"],
            "range": None if score is None else float(score["range"]),
            "passed": bool(report.get("passed")),
            "png": str(png_path),
            "stl": str(stl_path),
            "png_exists": png_path.is_file(),
            "stl_exists": stl_path.is_file(),
            "marked": rendered["marked"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    rows = recover_and_render()
    missing = [row for row in rows if not row["png_exists"] or not row["stl_exists"]]
    if missing:
        raise SystemExit(f"missing render files: {missing}")
    summary = MEDIA / "closest-render-summary.json"
    summary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", summary)


if __name__ == "__main__":
    main()
