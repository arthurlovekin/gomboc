"""Render closest polyhedral search meshes with recomputed equilibria.

Each solid is drawn stable-side down. A stable face is green, a visible
unstable vertex is red, and a saddle is marked only when that point is
visible. The camera is chosen so the body reads in three dimensions. If any
equilibrium is hidden, a second view from the opposite side is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.render import rotation_stable_down
from eval.score import score_mesh
from eval.support import _outer_boundary_distance, _point_on_merged_face
from eval.validator import prepare_mesh, validate_stl
from search.polyhedral_eval import merged_face_count

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")

# Scheduled counts whose compact best reached S=2, U=2, saddle=2, plus the
# high-cap bests, which have different support counts.
CLOSEST_TARGETS = (6, 7, 8, 9, 10, 11, 12, 16, 48, 64, 80, 96)

# Look down onto the stable face, with enough tilt to keep a side wall.
ELEVATIONS = (56.0, 62.0, 68.0)
AZIMUTHS = tuple(float(a) for a in range(-180, 180, 6))
GRAZE = 0.08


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


def _separate_markers(markers: list[tuple[str, np.ndarray]], min_dist: float) -> list[tuple[str, np.ndarray]]:
    """Nudge markers that land on the same screen point so each one stays visible."""
    placed = [(kind, point.copy()) for kind, point in markers]
    if len(placed) < 2 or min_dist <= 0.0:
        return placed
    for _ in range(12):
        moved = False
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                delta = placed[j][1] - placed[i][1]
                dist = float(np.linalg.norm(delta))
                if dist >= min_dist:
                    continue
                if dist < 1e-9:
                    delta = np.array([1.0, 0.35], dtype=np.float64)
                    dist = float(np.linalg.norm(delta))
                push = 0.5 * (min_dist - dist) * delta / dist
                placed[i] = (placed[i][0], placed[i][1] - push)
                placed[j] = (placed[j][0], placed[j][1] + push)
                moved = True
        if not moved:
            break
    return placed


def opposite_camera(elev: float, azim: float) -> tuple[float, float]:
    """Camera on the opposite side, still looking at the same stable-down solid."""
    return -float(elev), float(azim) + 180.0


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


def view_basis(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    view = view / np.linalg.norm(view)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up, view))) > 0.94:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, view)
    right = right / np.linalg.norm(right)
    up = np.cross(view, right)
    up = up / np.linalg.norm(up)
    return right, up


def silhouette_metrics(vertices: np.ndarray, view: np.ndarray) -> tuple[float, float, float]:
    """Projected hull area, PCA aspect, and diameter.

    PCA aspect is the short-to-long spread of the projected points. An
    axis-aligned box can look square even when a thin plate is edge-on.
    """
    right, up = view_basis(view)
    xy = np.column_stack((vertices @ right, vertices @ up))
    hull = ConvexHull(xy)
    centered = xy - xy.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    aspect = float(singular[-1] / max(float(singular[0]), 1e-9))
    diameter = float(np.max(np.linalg.norm(vertices - vertices.mean(axis=0), axis=1)))
    return float(hull.volume), aspect, diameter


def face_visible(normals: np.ndarray, view: np.ndarray) -> np.ndarray:
    return np.asarray(normals @ view > GRAZE, dtype=bool)


def equilibrium_visibility(report: dict, welded, normals: np.ndarray, view: np.ndarray) -> list[dict]:
    visible_faces = face_visible(normals, view)
    shown = []
    for item in report.get("equilibria") or []:
        kind = item["kind"]
        if kind == "stable":
            members = [int(i) for i in (item.get("merged_face_ids") or [item["index"]])]
            visible = any(bool(visible_faces[i]) for i in members)
        elif kind == "unstable":
            incident = welded.vertex_faces[int(item["index"])]
            visible = any(bool(visible_faces[int(fi)]) for fi in incident)
        elif kind == "saddle":
            f0, f1 = welded.edge_faces[int(item["index"])]
            visible = bool(visible_faces[int(f0)] or visible_faces[int(f1)])
        else:
            visible = False
        shown.append(
            {
                "kind": kind,
                "index": int(item["index"]),
                "visible": bool(visible),
            }
        )
    return shown


def choose_camera(report: dict, welded, vertices: np.ndarray, normals: np.ndarray) -> tuple[float, float]:
    plan_area, plan_aspect, diameter = silhouette_metrics(vertices, np.array([0.0, 0.0, 1.0]))
    best = None
    for elev in ELEVATIONS:
        for azim in AZIMUTHS:
            view = camera_direction(elev, azim)
            area, aspect, _diameter = silhouette_metrics(vertices, view)
            # Reject edge-on views: the projected face must stay close to the plan.
            if area < 0.72 * plan_area or aspect < 0.62 * plan_aspect:
                continue
            shown = equilibrium_visibility(report, welded, normals, view)
            visible_count = sum(1 for item in shown if item["visible"])
            stable_shown = sum(1 for item in shown if item["kind"] == "stable" and item["visible"])
            side_faces = int(np.count_nonzero((np.abs(normals[:, 2]) < 0.75) & (normals @ view > GRAZE)))
            score = (
                stable_shown,
                visible_count,
                side_faces,
                area / max(diameter * diameter, 1e-9),
                aspect,
                -abs(elev - 62.0),
            )
            if best is None or score > best[0]:
                best = (score, elev, azim)
    if best is None:
        for elev in ELEVATIONS:
            for azim in AZIMUTHS:
                view = camera_direction(elev, azim)
                area, aspect, _diameter = silhouette_metrics(vertices, view)
                score = (area, aspect)
                if best is None or score > best[0]:
                    best = (score, elev, azim)
    return float(best[1]), float(best[2])


def _draw(
    png_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colors: list,
    report: dict,
    welded,
    normals: np.ndarray,
    rotation: np.ndarray,
    elev: float,
    azim: float,
    merged_faces: int,
    view_name: str,
) -> dict:
    view = camera_direction(elev, azim)
    right, up = view_basis(view)
    visibility = equilibrium_visibility(report, welded, normals, view)
    by_key = {(item["kind"], item["index"]): item["visible"] for item in visibility}

    projected = np.column_stack((vertices @ right, vertices @ up))
    depth = vertices @ view
    order = np.argsort(depth[faces].mean(axis=1))

    fig, axis = plt.subplots(figsize=(7.4, 7.4))
    for fi in order:
        if float(normals[int(fi)] @ view) <= 0.0:
            continue
        axis.add_patch(
            Polygon(
                projected[faces[int(fi)]],
                closed=True,
                facecolor=face_colors[int(fi)],
                edgecolor=(0.12, 0.12, 0.12, 1.0),
                linewidth=0.55,
                joinstyle="round",
            )
        )

    shown = {"stable": [], "unstable": [], "saddle": []}
    hidden = {"stable": [], "unstable": [], "saddle": []}
    markers = []
    for item in report.get("equilibria") or []:
        kind = item["kind"]
        index = int(item["index"])
        visible = by_key[(kind, index)]
        bucket = shown if visible else hidden
        bucket[kind].append(index)
        if kind == "stable" or not visible:
            continue
        point = np.asarray(item["point"], dtype=np.float64) @ rotation.T
        markers.append((kind, np.array([float(point @ right), float(point @ up)], dtype=np.float64)))

    span_guess = float(np.max(np.ptp(projected, axis=0)))
    markers = _separate_markers(markers, 0.055 * max(span_guess, 1e-6))
    for kind, xy in markers:
        if kind == "unstable":
            axis.scatter(
                float(xy[0]),
                float(xy[1]),
                c="red",
                s=260,
                zorder=21,
                edgecolors="white",
                linewidths=1.2,
            )
        elif kind == "saddle":
            axis.scatter(
                float(xy[0]),
                float(xy[1]),
                c="#d97706",
                s=190,
                marker="D",
                zorder=20,
                edgecolors="white",
                linewidths=1.1,
            )

    mins = projected.min(axis=0)
    maxs = projected.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    pad = 0.16 * span
    axis.set_xlim(center[0] - 0.5 * span - pad, center[0] + 0.5 * span + pad)
    axis.set_ylim(center[1] - 0.5 * span - pad, center[1] + 0.5 * span + pad)
    axis.set_aspect("equal")
    axis.set_axis_off()
    counts = report["support_counts"]
    axis.set_title(
        f"{merged_faces} faces   S={counts['S']} U={counts['U']} saddle={counts['saddle']}   {view_name}",
        fontsize=12,
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=140, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return {
        "png": str(png_path),
        "elev": elev,
        "azim": azim,
        "shown": shown,
        "hidden": hidden,
        "exists": png_path.is_file() and png_path.stat().st_size > 0,
    }


def render_stl(stl_path: Path, png_path: Path, back_path: Path) -> dict:
    report = validate_stl(str(stl_path))
    geometry = merged_face_count(str(stl_path))
    welded, scaled = prepare_mesh(load_triangles(str(stl_path)))
    chosen = choose_stable_down(report, welded, scaled)
    normals = face_normals(welded)
    face_ids = chosen.get("merged_face_ids") or [chosen["index"]]
    rotation = rotation_stable_down(normals[int(min(face_ids))])
    vertices = welded.vertices @ rotation.T
    turned_normals = normals @ rotation.T

    stable_ids = set()
    for item in report.get("equilibria") or []:
        if item["kind"] == "stable":
            stable_ids.update(int(i) for i in (item.get("merged_face_ids") or [item["index"]]))
    face_colors = []
    for fi in range(welded.faces.shape[0]):
        if fi in stable_ids:
            face_colors.append((0.16, 0.64, 0.28, 1.0))
        else:
            face_colors.append((0.75, 0.78, 0.82, 1.0))

    elev, azim = choose_camera(report, welded, vertices, turned_normals)
    front = _draw(
        png_path,
        vertices,
        welded.faces,
        face_colors,
        report,
        welded,
        turned_normals,
        rotation,
        elev,
        azim,
        geometry["merged_faces"],
        "front",
    )
    hidden_any = any(front["hidden"][kind] for kind in ("stable", "unstable", "saddle"))
    back = None
    if hidden_any:
        back_elev, back_azim = opposite_camera(elev, azim)
        back = _draw(
            back_path,
            vertices,
            welded.faces,
            face_colors,
            report,
            welded,
            turned_normals,
            rotation,
            back_elev,
            back_azim,
            geometry["merged_faces"],
            "back",
        )
    elif back_path.exists():
        back_path.unlink()

    covered = {"stable": set(), "unstable": set(), "saddle": set()}
    for view in (front, back):
        if view is None:
            continue
        for kind in covered:
            covered[kind].update(view["shown"][kind])
    missing = {
        kind: sorted(
            int(item["index"])
            for item in report.get("equilibria") or []
            if item["kind"] == kind and int(item["index"]) not in covered[kind]
        )
        for kind in covered
    }
    score = score_mesh(report, welded.vertices) if report.get("com") is not None else None
    return {
        "stl": str(stl_path),
        "merged_faces": geometry["merged_faces"],
        "support_counts": report["support_counts"],
        "range": None if score is None else float(score["range"]),
        "passed": bool(report.get("passed")),
        "bottom_stable_index": int(chosen["index"]),
        "front": front,
        "back": back,
        "uncovered": missing,
    }


def render_media() -> list[dict]:
    rows = []
    MEDIA.mkdir(parents=True, exist_ok=True)
    for target in CLOSEST_TARGETS:
        stl_path = MEDIA / f"closest-{target}f.stl"
        png_path = MEDIA / f"closest-{target}f.png"
        back_path = MEDIA / f"closest-{target}f-back.png"
        if not stl_path.is_file():
            raise SystemExit(f"missing STL {stl_path}")
        row = render_stl(stl_path, png_path, back_path)
        row["target_faces"] = target
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    rows = render_media()
    missing_files = []
    uncovered = []
    for row in rows:
        if not row["front"]["exists"]:
            missing_files.append(row["front"]["png"])
        if row["back"] is not None and not row["back"]["exists"]:
            missing_files.append(row["back"]["png"])
        if any(row["uncovered"][kind] for kind in row["uncovered"]):
            uncovered.append({"target": row["target_faces"], "uncovered": row["uncovered"]})
    if missing_files:
        raise SystemExit(f"missing render files: {missing_files}")
    if uncovered:
        raise SystemExit(f"equilibria still hidden in both views: {uncovered}")
    summary = MEDIA / "closest-render-summary.json"
    summary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", summary)


if __name__ == "__main__":
    main()
