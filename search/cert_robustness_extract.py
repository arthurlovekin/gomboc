"""Extract robustness fields from certificates for media STL stems."""
from __future__ import annotations

import json
from pathlib import Path

MEDIA_STEMS = [
    "alignclean_L0.60_p0.0066",
    "alignclean_L0.60_p0.007",
    "alignfade_L0.08_p0.105",
    "alignlong_L0.40_p0.03",
    "alignsharp_L0.08_p0.075_e0.35",
    "alignsplit_L0.12_p0.04",
    "fade_s1.15_L0.08_p0.12",
    "longfade_s1.15_L0.55_p0.055",
    "sharp_s1.15_L0.1_p0.075",
    "split_root0.10_L0.16_p0.06",
    "corrected_linear_b0.0540_d0.0040_p2",
    "corrected_linear_b0.068150_d0.01118_p3.9_d3p0.00172_tp5_p4m0.0079",
    "mixed_b0.0538_c20.023_p40.0195",
    "cross_helix_s0.99625_a0.0027_k1.15_t0.0005_p4m0.0079",
    "cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079",
    "cross_helix_vertex_poke0.129",
]

CERT_ROOT = Path(__file__).resolve().parents[1] / "analytic" / "certified"
FLOOR = 0.004947272880806503
HEIGHT_FLOOR = 2.4755698698197826e-05


def find_cert(stem: str) -> Path | None:
    exact = list(CERT_ROOT.rglob(stem + ".json"))
    if exact:
        return exact[0]
  # partial match for long names
    for path in CERT_ROOT.rglob("*.json"):
        if path.stem.startswith(stem[:40]) or stem.startswith(path.stem[:40]):
            if stem.split("_")[0] in path.stem:
                pass
    for path in CERT_ROOT.rglob("*.json"):
        if path.stem == stem or (stem in path.stem and len(path.stem) - len(stem) < 5):
            return path
    # manual aliases
    aliases = {
        "corrected_linear_b0.068150_d0.01118_p3.9_d3p0.00172_tp5_p4m0.0079": "corrected_linear_b0.068070_d0.01120_p3.9_d3p0.00172_tp5_p4m0.0079",
    }
    if stem in aliases:
        return find_cert(aliases[stem])
    for path in CERT_ROOT.rglob("*.json"):
        if aliases.get(stem, stem) in path.name:
            return path
    return None


def extract(meta: dict) -> dict:
    checker = meta.get("checker") or (
        "analytic.validator.certify" if meta.get("certified") else None
    )
    out = {
        "checker": checker,
        "certified": meta.get("certified"),
        "accepted": meta.get("accepted"),
    }
    if meta.get("certified"):
        rob = meta.get("robustness") or {}
        wells = rob.get("wells") or {}
        stable = wells.get("stable") or {}
        polished = rob.get("polished_radius") or {}
        out["range"] = polished.get("range")
        out["rho_min"] = polished.get("rho_min")
        out["rho_max"] = polished.get("rho_max")
        out["hessian"] = stable.get("smaller_abs_hessian")
        out["height_0_10"] = stable.get("height_change_distance_0_10")
        if out["range"] is None and meta.get("equilibria"):
            # fallback radius from certificate root
            pass
    elif meta.get("accepted"):
        well = meta.get("stable_well") or {}
        rad = meta.get("radius") or {}
        out["range"] = rad.get("range")
        out["rho_min"] = rad.get("rho_min")
        out["rho_max"] = rad.get("rho_max")
        out["hessian"] = well.get("smaller_abs_hessian")
        out["height_0_10"] = well.get("height_change_distance_0_10")
    return out


def main():
    rows = []
    for stem in MEDIA_STEMS:
        path = find_cert(stem)
        if path is None:
            for p in CERT_ROOT.rglob("*.json"):
                if p.stem in stem or stem in p.stem:
                    path = p
                    break
        if path is None:
            rows.append({"stem": stem, "error": "no cert"})
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        row = {"stem": stem, "cert_path": str(path.relative_to(CERT_ROOT.parent.parent))}
        row.update(extract(meta))
        if row.get("hessian") is not None:
            row["meets_hessian_floor"] = float(row["hessian"]) >= FLOOR
            row["meets_height_floor"] = float(row.get("height_0_10") or 0) >= HEIGHT_FLOOR
        rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()