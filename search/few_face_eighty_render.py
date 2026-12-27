"""Solid render of 80-face trial-37 hull with equilibrium markers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation

from eval.mesh_io import load_triangles
from eval.validator import validate_stl
from search.few_face_eighty_work import (
    EIGHTY_SEED,
    EIGHTY_TRIAL,
    cluster_points,
    regenerate_eighty_face,
)
from search.few_face_polyhedron_search import counts

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def rotation_stable_down(report: dict, stable: np.ndarray | None) -> Rotation:
    """Rotate so stable contact sits on the bottom (COM above contact)."""
    com = np.asarray(report["com"], dtype=np.float64)
    if stable is None:
        return Rotation.identity()
    down = stable - com
    norm = np.linalg.norm(down)
    if norm < 1e-12:
        return Rotation.identity()
    down = down / norm
    target = np.array([0.0, 0.0, -1.0])
    return Rotation.align_vectors([target], [down])[0]


def draw_solid(ax, tris: np.ndarray, facecolor="#9ecae1", edgecolor="#2c3e50", alpha=0.92):
    polys = Poly3DCollection(tris, linewidths=0.35, edgecolors=edgecolor, alpha=alpha)
    polys.set_facecolor(facecolor)
    ax.add_collection3d(polys)


def mark_contacts(ax, contacts: dict[str, list[np.ndarray]], rot: Rotation, com: np.ndarray):
    styles = {
        "stable": dict(c="limegreen", s=280, marker="o", edgecolors="black", linewidths=1.8, label="stable"),
        "unstable": dict(c="red", s=280, marker="^", edgecolors="black", linewidths=1.8, label="unstable"),
        "saddle": dict(c="darkorange", s=260, marker="X", edgecolors="black", linewidths=1.8, label="saddle"),
    }
    com_r = rot.apply(com)
    for kind, pts in contacts.items():
        style = styles[kind]
        for i, p in enumerate(pts):
            q = rot.apply(p)
            outward = q - com_r
            outward = outward / max(np.linalg.norm(outward), 1e-12)
            q_vis = q + 0.04 * outward
            kw = {k: v for k, v in style.items() if k != "label"}
            ax.plot(
                [q[0], q_vis[0]],
                [q[1], q_vis[1]],
                [q[2], q_vis[2]],
                color=kw["c"],
                linewidth=2.0,
                zorder=9,
            )
            ax.scatter(
                q_vis[0], q_vis[1], q_vis[2],
                depthshade=False,
                zorder=10,
                label=style["label"] if i == 0 else None,
                **kw,
            )


def setup_axes(ax, points: np.ndarray):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.55 * np.max(maxs - mins)
    for setter, val in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(val - radius, val + radius)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def render_view(
    tris: np.ndarray,
    contacts: dict[str, list[np.ndarray]],
    report: dict,
    path: Path,
    *,
    elev: float,
    azim: float,
    title: str,
):
    stable = contacts["stable"][0] if contacts["stable"] else None
    rot = rotation_stable_down(report, stable)
    tris_r = rot.apply(tris.reshape(-1, 3)).reshape(tris.shape)
    contacts_r = {k: [rot.apply(p) for p in v] for k, v in contacts.items()}

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    draw_solid(ax, tris_r)
    mark_contacts(ax, contacts_r, Rotation.identity(), rot.apply(np.asarray(report["com"], dtype=np.float64)))
    setup_axes(ax, tris_r.reshape(-1, 3))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    stl_work, bundle = regenerate_eighty_face()
    report = bundle["report"]
    contacts = cluster_points(report)
    c = counts(report)

    stl_media = MEDIA / "eighty_face_trial37.stl"
    stl_media.write_bytes(stl_work.read_bytes())

    tris = load_triangles(str(stl_media))
    front = MEDIA / "eighty-face-saddle.png"
    back = MEDIA / "eighty-face-saddle-back.png"
    meta = (
        f"80-face hull (trial {EIGHTY_TRIAL}, seed {EIGHTY_SEED})\n"
        f"S={c['S']} U={c['U']} saddles={c['saddle']} — stable side down\n"
        "Green=stable, red=unstable, orange X=saddles"
    )
    # Front-ish: look from +x, slight elevation
    render_view(tris, contacts, report, front, elev=22, azim=-58, title=meta)
    # Back view so both saddles stay visible
    render_view(tris, contacts, report, back, elev=18, azim=138, title=meta + " (alternate view)")

    print("stl", stl_media)
    print("png", front, back)
    print("counts", c)


if __name__ == "__main__":
    main()