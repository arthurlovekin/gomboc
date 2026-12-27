"""Solid render of 80-face trial-37 hull with equilibrium markers."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation

from eval.mesh_io import load_triangles
from eval.validator import validate_stl
from search.few_face_eighty_work import EIGHTY_SEED, EIGHTY_TRIAL, cluster_points
from search.few_face_polyhedron_search import counts

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
OPT_STL = Path(__file__).resolve().parents[1] / "results/few_face_polyhedra/strict_powell_80f_vertices.stl"
ORIG_STL = MEDIA / "eighty_face_trial37.stl"


def rotation_stable_lowest(report: dict, contacts: dict[str, list[np.ndarray]]) -> Rotation:
    """Rotate so the stable representative is the lowest contact (stable side down)."""
    com = np.asarray(report["com"], dtype=np.float64)
    stable = contacts["stable"][0] if contacts["stable"] else None
    if stable is None:
        return Rotation.identity()
    down = stable - com
    down /= max(np.linalg.norm(down), 1e-12)
    rot = Rotation.align_vectors([np.array([0.0, 0.0, -1.0])], [down])[0]

    unstable = contacts["unstable"][0] if contacts["unstable"] else None
    if unstable is not None and float(rot.apply(stable)[2]) > float(rot.apply(unstable)[2]):
        rot = Rotation.from_euler("x", 180, degrees=True) * rot
    zs = [float(rot.apply(p)[2]) for pts in contacts.values() for p in pts]
    stable_z = float(rot.apply(stable)[2])
    if zs and stable_z > min(zs) + 1e-5:
        rot = Rotation.from_euler("x", 180, degrees=True) * rot
    return rot


def draw_solid(ax, tris: np.ndarray, facecolor="#8fbcd4", edgecolor="#1a1a2e", alpha=0.94):
    polys = Poly3DCollection(tris, linewidths=0.45, edgecolors=edgecolor, alpha=alpha)
    polys.set_facecolor(facecolor)
    ax.add_collection3d(polys)


def mark_contacts(ax, contacts: dict[str, list[np.ndarray]], labels: dict[str, list[str]]):
    styles = {
        "stable": dict(c="#00aa00", marker="o", s=650, z=30),
        "unstable": dict(c="#cc0000", marker="^", s=650, z=30),
        "saddle": dict(c="#ff8c00", marker="X", s=600, z=30),
    }
    for kind, pts in contacts.items():
        st = styles[kind]
        names = labels.get(kind, [])
        for i, q in enumerate(pts):
            ax.scatter(
                q[0], q[1], q[2],
                c=st["c"],
                marker=st["marker"],
                s=st["s"],
                edgecolors="black",
                linewidths=2.2,
                depthshade=False,
                zorder=st["z"],
            )
            name = names[i] if i < len(names) else kind
            ax.text(
                q[0], q[1], q[2] + 0.06,
                name,
                fontsize=11,
                fontweight="bold",
                color="black",
                ha="center",
                va="bottom",
                zorder=25,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=st["c"], alpha=0.92),
            )


def setup_axes(ax, points: np.ndarray):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.52 * np.max(maxs - mins)
    for setter, val in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(val - radius, val + radius)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def contact_labels(contacts: dict[str, list[np.ndarray]]) -> dict[str, list[str]]:
    labels: dict[str, list[str]] = {}
    labels["stable"] = ["stable"] if contacts.get("stable") else []
    labels["unstable"] = ["unstable"] if contacts.get("unstable") else []
    labels["saddle"] = [f"saddle {i + 1}" for i in range(len(contacts.get("saddle", [])))]
    return labels


def render_view(
    tris: np.ndarray,
    contacts: dict[str, list[np.ndarray]],
    rot: Rotation,
    path: Path,
    *,
    elev: float,
    azim: float,
    title: str,
):
    tris_r = rot.apply(tris.reshape(-1, 3)).reshape(tris.shape)
    contacts_r = {k: [rot.apply(p) for p in v] for k, v in contacts.items()}
    labels = contact_labels(contacts)

    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_subplot(111, projection="3d")
    draw_solid(ax, tris_r)
    mark_contacts(ax, contacts_r, labels)
    setup_axes(ax, tris_r.reshape(-1, 3))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_mesh(
    stl_path: Path,
    front_png: Path,
    back_png: Path,
    *,
    subtitle: str,
    front_azim: float = -62,
    back_azim: float = 42,
):
    report = validate_stl(str(stl_path))
    contacts = cluster_points(report)
    c = counts(report)
    rot = rotation_stable_lowest(report, contacts)
    tris = load_triangles(str(stl_path))
    meta = (
        f"80-face hull (trial {EIGHTY_TRIAL}, seed {EIGHTY_SEED}) — {subtitle}\n"
        f"eval.validator: S={c['S']} U={c['U']} saddles={c['saddle']} (stable lowest)"
    )
    render_view(tris, contacts, rot, front_png, elev=-84, azim=front_azim, title=meta)
    render_view(
        tris,
        contacts,
        rot,
        back_png,
        elev=16,
        azim=back_azim,
        title=meta + "\nalternate view (both saddles)",
    )
    return c, rot, contacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true", help="Original trial-37 mesh (2 saddles)")
    parser.add_argument("--optimized", action="store_true", help="Radii-optimized mesh (1 saddle)")
    args = parser.parse_args()
    if not args.original and not args.optimized:
        args.optimized = True
        args.original = True

    if args.original:
        if not ORIG_STL.is_file():
            from search.few_face_eighty_work import regenerate_eighty_face

            path, _ = regenerate_eighty_face()
            ORIG_STL.write_bytes(path.read_bytes())
        c, rot, contacts = render_mesh(
            ORIG_STL,
            MEDIA / "eighty-face-original.png",
            MEDIA / "eighty-face-original-back.png",
            subtitle="original search mesh",
            front_azim=-25,
            back_azim=155,
        )
        print("original", c, "saddle_pts", len(contacts.get("saddle", [])))

    if args.optimized:
        stl = OPT_STL if OPT_STL.is_file() else MEDIA / "eighty_face_trial37_optimized.stl"
        render_mesh(
            stl,
            MEDIA / "eighty-face-saddle.png",
            MEDIA / "eighty-face-saddle-back.png",
            subtitle="radii-optimized",
        )
        if OPT_STL.is_file():
            (MEDIA / "eighty_face_trial37_optimized.stl").write_bytes(OPT_STL.read_bytes())


if __name__ == "__main__":
    main()