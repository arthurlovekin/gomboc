"""Render certified alignclean sparse edge hull with checker contact markers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from analytic.coords import surface_derivatives
from analytic.unstable_edge_search import resting_rotation_from_stable, write_edge_stl
from eval.mesh_io import load_triangles
from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def build_report_grid(n_polar: int, n_azimuth: int):
    name = f"alignclean_sparse_L0.60_p0.007_{n_polar}x{n_azimuth}"
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    dense = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)
    report = check_edge_hull(
        body,
        anchors,
        samples,
        name,
        "aligned_clean",
        True,
        cloud=dense,
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    points = np.vstack((dense, np.asarray(anchors)))
    return report, body, points, name


def contact_points(report, body) -> tuple[np.ndarray, np.ndarray, dict]:
    stable_eq = report["exposed_smooth_equilibria"][0]
    frame = surface_derivatives(body, stable_eq["theta"], stable_eq["polar"])
    stable_pt = np.asarray(frame["x"], dtype=np.float64).reshape(3)
    unstable_pt = np.asarray(report["crease_contact"]["point"], dtype=np.float64).reshape(3)
    meta = {
        "stable_smooth": stable_pt.tolist(),
        "unstable_crease_contact": unstable_pt.tolist(),
        "com": report["com"],
        "checker": report["checker"],
        "accepted": report["accepted"],
        "finder_counts": report.get("finder_counts"),
        "radius_range": report["radius"]["range"],
    }
    return stable_pt, unstable_pt, meta


def rotate_contacts(stable_pt, unstable_pt, body, stable_eq):
    rot = resting_rotation_from_stable(body, stable_eq)
    return rot @ stable_pt, rot @ unstable_pt, rot


def draw_solid(ax, tris, alpha=0.93):
    polys = Poly3DCollection(tris, linewidths=0.3, edgecolors="#1a1a2e", alpha=alpha)
    polys.set_facecolor("#9ecae1")
    ax.add_collection3d(polys)


def render_view(tris, stable, unstable, path: Path, *, elev: float, azim: float, title: str, show_both: bool):
    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_subplot(111, projection="3d")
    draw_solid(ax, tris)
    pts = tris.reshape(-1, 3)
    center = 0.5 * (pts.min(0) + pts.max(0))
    radius = 0.52 * np.max(pts.max(0) - pts.min(0))
    for setter, val in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(val - radius, val + radius)
    ax.set_box_aspect([1, 1, 1])

    def pin(pt, label, color, marker):
        ax.scatter(pt[0], pt[1], pt[2], c=color, marker=marker, s=700, edgecolors="black", linewidths=2.2, zorder=20)
        ax.text(
            pt[0], pt[1], pt[2] + 0.04 * max(radius, 0.1),
            label,
            fontsize=11,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.92),
            zorder=25,
        )

    pin(stable, "stable", "#00aa00", "o")
    if show_both:
        pin(unstable, "unstable", "#cc0000", "^")
    else:
        pin(unstable, "unstable", "#cc0000", "^")

    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(n_polar: int = 28, n_azimuth: int = 56):
    report, body, points, name = build_report_grid(n_polar, n_azimuth)
    stable_eq = report["exposed_smooth_equilibria"][0]
    stable_raw, unstable_raw, meta = contact_points(report, body)
    stable_r, unstable_r, rot = rotate_contacts(stable_raw, unstable_raw, body, stable_eq)

    stl_meta = write_edge_stl(points, body, stable_eq, MEDIA / "_cert_tmp.stl")
    tris = load_triangles(str(MEDIA / "_cert_tmp.stl"))
    nf = len(tris)
    tag = str(nf)
    out_stl = MEDIA / f"certified-{tag}.stl"
    out_stl.write_bytes((MEDIA / "_cert_tmp.stl").read_bytes())

    title = (
        f"{name}\n"
        f"support_function_edge_hull accepted={report['accepted']} "
        f"faces={nf} range={report['radius']['range']:.5f}\n"
        f"finder: S={report['finder_counts']['stable']} U=1 (crease) saddle=0"
    )
    render_view(
        tris, stable_r, unstable_r,
        MEDIA / f"certified-{tag}.png",
        elev=22, azim=-48,
        title=title,
        show_both=True,
    )
    render_view(
        tris, stable_r, unstable_r,
        MEDIA / f"certified-{tag}-back.png",
        elev=16, azim=142,
        title=title + "\nalternate view",
        show_both=True,
    )
    # Keep legacy 3202 paths for the archived hull
    if nf == 3202:
        for suffix in ("", "-back"):
            src = MEDIA / f"certified-{tag}{suffix}.png"
            (MEDIA / f"certified-3202{suffix}.png").write_bytes(src.read_bytes())
        (MEDIA / "certified-3202.stl").write_bytes(out_stl.read_bytes())

    print("recheck", {"accepted": report["accepted"], "faces": nf, "stl_meta": stl_meta, **meta})
    print("rotated_stable_z", float(stable_r[2]), "rotated_unstable_z", float(unstable_r[2]))


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main(28, 56)