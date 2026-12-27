"""Re-run support_function_edge_hull and archive accepted sparse crease hull."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from analytic.unstable_edge_search import write_certificate, write_edge_stl
from search.few_face_certified_render import build_report_grid

CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"


def certify(n_polar: int, n_azimuth: int | None = None) -> dict:
    na = n_azimuth if n_azimuth is not None else 2 * n_polar
    report, body, points, name = build_report_grid(n_polar, na)
    out = {
        "name": name,
        "n_polar": n_polar,
        "n_azimuth": na,
        "accepted": bool(report["accepted"]),
        "checker": report["checker"],
        "reasons": report.get("reasons"),
        "finder_counts": report.get("finder_counts"),
        "range": report["radius"]["range"],
    }
    if not report["accepted"]:
        return out
    stable_eq = report["exposed_smooth_equilibria"][0]
    CERT.mkdir(parents=True, exist_ok=True)
    json_path = CERT / f"{name}.json"
    stl_path = CERT / f"{name}.stl"
    write_certificate(report, json_path)
    meta = write_edge_stl(points, body, stable_eq, stl_path)
    out["certificate"] = str(json_path)
    out["stl"] = str(stl_path)
    out["faces"] = meta["n_triangles"]
    return out


def main():
    n_polar = int(sys.argv[1]) if len(sys.argv) > 1 else 27
    n_az = int(sys.argv[2]) if len(sys.argv) > 2 else 2 * n_polar
    row = certify(n_polar, n_az)
    print(json.dumps(row, indent=2))
    if not row["accepted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())