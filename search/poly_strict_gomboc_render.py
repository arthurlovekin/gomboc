"""Stable-down front/back renders for poly_strict_gomboc with visible-only markers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from eval.geometry import face_normals, mass_properties
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from search.exact_polyhedral_equilibria import exact_polyhedral_report

STORE_MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
SRC_STL = Path(__file__).resolve().parents[1] / "results/few_face_polyhedra/poly_strict_gomboc_9mf.stl"


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def stable_face_outward_normal(welded, merged_face_ids: tuple[int, ...]) -> np.ndarray:
    normals = face_normals(welded)
    i = int(min(merged_face_ids))
    return normals[i]


def height_metrics(report: dict, welded) -> dict:
    com = np.asarray(report["com"], dtype=np.float64)
    stable = next(r for r in report["per_equilibrium"] if r["classified"] == "stable")
    unstable = next(r for r in report["per_equilibrium"] if r["classified"] == "unstable")
    stable_pt = np.asarray(stable["point"], dtype=np.float64)
    unstable_pt = np.asarray(unstable["point"], dtype=np.float64)
    n_out = stable_face_outward_normal(welded, tuple(int(x) for x in stable["merged_face_ids"]))
    up = -n_out
    com_above_face = float(-np.dot(com - stable_pt, n_out))
    unstable_above_face = float(np.dot(unstable_pt - stable_pt, up))
    unstable_dist_com = float(np.linalg.norm(unstable_pt - com))
    return {
        "com_height_above_stable_face": com_above_face,
        "unstable_vertex_height_above_stable_face_plane": unstable_above_face,
        "unstable_vertex_distance_from_com": unstable_dist_com,
        "next_supporting_feature": "unstable_vertex",
        "next_supporting_feature_height_above_stable_face_plane": unstable_above_face,
        "stable_face_outward_normal": n_out.tolist(),
        "stable_contact_point": stable_pt.tolist(),
        "unstable_vertex": unstable_pt.tolist(),
    }


def _rotation_to_align(down: np.ndarray) -> np.ndarray:
    """3x3 rotation mapping unit vector down -> (0, 0, -1)."""
    down = _unit(down)
    target = np.array([0.0, 0.0, -1.0])
    v = np.cross(down, target)
    c = float(np.dot(down, target))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _yaw_rotation(yaw_rad: float) -> np.ndarray:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _camera_position_from_view(elev_deg: float, azim_deg: float, dist: float = 2.0) -> np.ndarray:
    """Match Matplotlib 3D default camera on +z axis before view_init rotation."""
    elev = np.radians(elev_deg)
    azim = np.radians(azim_deg)
    # eye position in axes coordinates (same convention as mplot3d.proj3d).
    x = dist * np.cos(elev) * np.sin(azim)
    y = -dist * np.cos(elev) * np.cos(azim)
    z = dist * np.sin(elev)
    return np.array([x, y, z], dtype=np.float64)


def _eye_world(ax, focal: np.ndarray) -> np.ndarray:
    elev = float(ax.elev)
    azim = float(ax.azim)
    dist = float(np.linalg.norm(ax.get_xlim3d()[1] - ax.get_xlim3d()[0]))
    dist = max(dist * 1.8, 2.0)
    return focal + _camera_position_from_view(elev, azim, dist=dist)


def _marker_visible_normal(
    eye: np.ndarray,
    point: np.ndarray,
    outward: np.ndarray,
    *,
    graze_tol: float = 0.08,
) -> bool:
    """True when the camera sees the outward side of the supporting feature."""
    v = eye - point
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return True
    return float(np.dot(v / n, outward)) > graze_tol


def _ray_triangle(
    origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
):
    direction = _unit(direction)
    eps = 1e-9
    pvec = np.cross(direction, c - b)
    det = float(np.dot(a - b, pvec))
    if abs(det) < eps:
        return None
    inv = 1.0 / det
    tvec = origin - b
    u = float(np.dot(tvec, pvec) * inv)
    if u < 0.0 or u > 1.0:
        return None
    qvec = np.cross(tvec, a - b)
    v = float(np.dot(direction, qvec) * inv)
    if v < 0.0 or u + v > 1.0:
        return None
    t = float(np.dot(c - b, qvec) * inv)
    if t > eps:
        return t
    return None


def _marker_visible(
    eye: np.ndarray,
    target: np.ndarray,
    center: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
) -> bool:
    direction = target - eye
    dist = float(np.linalg.norm(direction))
    if dist <= 1e-12:
        return True
    direction = direction / dist
    blocked = False
    for fi in range(faces.shape[0]):
        ia, ib, ic = faces[fi]
        t = _ray_triangle(eye, direction, verts[ia], verts[ib], verts[ic])
        if t is not None and t < dist - 2.5e-3:
            blocked = True
            break
    return not blocked


def render_views(
    stl_path: Path,
    report: dict,
    media_dir: Path,
    *,
    basename: str = "poly_strict_gomboc_9mf",
) -> dict:
    tris = load_triangles(str(stl_path))
    welded = weld_mesh(tris, scaled_tolerances(tris.reshape(-1, 3))["weld"])
    com = np.asarray(report["com"], dtype=np.float64)
    stable_row = next(r for r in report["per_equilibrium"] if r["classified"] == "stable")
    unstable_row = next(r for r in report["per_equilibrium"] if r["classified"] == "unstable")
    stable_pt = np.asarray(stable_row["point"], dtype=np.float64)
    unstable_pt = np.asarray(unstable_row["point"], dtype=np.float64)

    n_out = stable_face_outward_normal(
        welded, tuple(int(x) for x in stable_row["merged_face_ids"])
    )
    down = n_out
    r_align = _rotation_to_align(down)
    horiz = com - stable_pt
    horiz = horiz - np.dot(horiz, down) * down
    if float(np.linalg.norm(horiz)) < 1e-8:
        horiz = unstable_pt - stable_pt
        horiz = horiz - np.dot(horiz, down) * down
    front = _unit(horiz)
    front_xy = r_align @ front
    yaw = float(np.arctan2(front_xy[1], front_xy[0]))

    def transform(points: np.ndarray) -> np.ndarray:
        centered = points - stable_pt
        return (r_align @ centered.T).T + stable_pt

    verts = transform(welded.vertices.astype(np.float64))
    com_r = transform(com.reshape(1, 3))[0]
    stable_r = transform(stable_pt.reshape(1, 3))[0]
    unstable_r = transform(unstable_pt.reshape(1, 3))[0]
    faces = welded.faces

    azim_base = float(np.degrees(-yaw))
    sc = report["support_counts"]
    mf = report["coplanar_merged_faces"]
    title_base = (
        f"support gömböc S={sc['S']} U={sc['U']} saddle={sc['saddle']} "
        f"{mf} merged faces range={report['range']:.3f}"
    )

    outputs = {}
    center = stable_r.copy()
    # Stable face horizontal (outward normal ≈ −Z). Front/back at moderate elevation
    # so the bottom stable patch and top unstable vertex can both face the camera.
    views_cfg = (
        ("stable-down-front", 0.0, -16.0),
        ("stable-down-back", 180.0, -16.0),
    )
    n_out_r = transform(n_out.reshape(1, 3))[0]
    unstable_out = _unit(unstable_pt - com)
    unstable_out_r = transform(unstable_out.reshape(1, 3))[0]

    for label, azim_off, elev in views_cfg:
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(111, projection="3d")
        polys = Poly3DCollection(verts[faces], alpha=0.92, linewidths=0.25, edgecolor="#1a1a1a")
        polys.set_facecolor("#9ecae1")
        ax.add_collection3d(polys)
        azim = azim_base + azim_off
        ax.view_init(elev=elev, azim=azim, roll=0)
        lims = np.array([verts.min(0), verts.max(0)])
        mid = 0.5 * (lims[0] + lims[1])
        span = 0.55 * float(np.max(lims[1] - lims[0]))
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(f"{title_base}\n{label.replace('-', ' ')}")

        fig.canvas.draw()
        eye = _eye_world(ax, mid)

        show_stable = _marker_visible_normal(eye, stable_r, n_out_r)
        if show_stable and _marker_visible(eye, stable_r, center, verts, faces):
            ax.scatter(
                stable_r[0],
                stable_r[1],
                stable_r[2],
                c="#00aa00",
                s=220,
                depthshade=False,
                edgecolors="#003300",
                linewidths=1.2,
                zorder=10,
            )
        show_unstable = _marker_visible_normal(eye, unstable_r, unstable_out_r)
        if show_unstable and _marker_visible(eye, unstable_r, center, verts, faces):
            ax.scatter(
                unstable_r[0],
                unstable_r[1],
                unstable_r[2],
                c="#cc0000",
                s=190,
                marker="^",
                depthshade=False,
                edgecolors="#440000",
                linewidths=1.0,
                zorder=10,
            )

        png = media_dir / f"{basename}-{label}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=160, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        outputs[label] = str(png)

    return outputs


def main():
    media_dir = STORE_MEDIA
    dest_stl = media_dir / "poly_strict_gomboc_9mf.stl"
    media_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_STL, dest_stl)

    report = exact_polyhedral_report(str(dest_stl))
    tris = load_triangles(str(dest_stl))
    welded = weld_mesh(tris, scaled_tolerances(tris.reshape(-1, 3))["weld"])
    heights = height_metrics(report, welded)
    views = render_views(dest_stl, report, media_dir)

    summary = {
        "stl": str(dest_stl),
        "report": {
            "support_counts": report["support_counts"],
            "coplanar_merged_faces": report["coplanar_merged_faces"],
            "range": report["range"],
        },
        "height_gaps": heights,
        "renders": views,
    }
    out_json = media_dir / "poly_strict_gomboc_9mf_render.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()