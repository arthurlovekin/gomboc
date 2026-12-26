"""Emit height-Hessian wells for all media STL bodies (JSON to stdout)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.robust_range_search import corrected_linear_search_body, measure_equilibrium_well
from analytic.radial import mixed_helical_body

FLOOR = 0.004947272880806503
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified"

STEM_TO_CERT = {
    "alignclean_L0.60_p0.0066": CERT / "covering_wall/alignclean_L0.60_p0.0066.json",
    "alignclean_L0.60_p0.007": CERT / "whole_body/alignclean_L0.60_p0.007.json",
    "alignfade_L0.08_p0.105": CERT / "aligned_crease/alignfade_L0.08_p0.105.json",
    "alignlong_L0.40_p0.03": CERT / "aligned_crease/alignlong_L0.40_p0.03.json",
    "alignsharp_L0.08_p0.075_e0.35": CERT / "aligned_crease/alignsharp_L0.08_p0.075_e0.35.json",
    "alignsplit_L0.12_p0.04": CERT / "aligned_crease/alignsplit_L0.12_p0.04.json",
    "fade_s1.15_L0.08_p0.12": CERT / "unstable_edge/fade_s1.15_L0.08_p0.12.json",
    "longfade_s1.15_L0.55_p0.055": CERT / "unstable_edge/longfade_s1.15_L0.55_p0.055.json",
    "sharp_s1.15_L0.1_p0.075": CERT / "unstable_edge/sharp_s1.15_L0.1_p0.075.json",
    "split_root0.10_L0.16_p0.06": CERT / "unstable_edge/split_root0.10_L0.16_p0.06.json",
    "corrected_linear_b0.0540_d0.0040_p2": CERT / "corrected_linear_b0.0540_d0.0040_p2.json",
    "corrected_linear_b0.068150_d0.01118_p3.9_d3p0.00172_tp5_p4m0.0079": CERT
    / "robust_range/corrected_linear_b0.068070_d0.01120_p3.9_d3p0.00172_tp5_p4m0.0079.json",
    "mixed_b0.0538_c20.023_p40.0195": CERT / "radial_coefficients/mixed_b0.0538_c20.023_p40.0195.json",
    "cross_helix_s0.99625_a0.0027_k1.15_t0.0005_p4m0.0079": CERT
    / "whole_body/cross_helix_s0.99625_a0.0027_k1.15_t0.0005_p4m0.0079.json",
    "cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079": CERT
    / "covering_wall/cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079.json",
    "cross_helix_vertex_poke0.129": CERT / "split_helix/cross_helix_vertex_poke0.129.json",
}


def _body_for_recompute(stem: str, meta: dict):
    keys = ["beta", "delta", "correction_power", "delta3", "third_power", "p4", "coeffs"]
    if stem.startswith("corrected_linear"):
        params = meta["parameters"]
        return corrected_linear_search_body(**{k: params[k] for k in keys if k in params})
    if stem.startswith("mixed_"):
        par = meta["parameters"]
        return mixed_helical_body(**{k: par[k] for k in ("beta", "c2", "p4", "p6", "env2")})
    return None


def stable_well(meta: dict, stem: str):
    if meta.get("robustness", {}).get("wells", {}).get("stable"):
        w = meta["robustness"]["wells"]["stable"]
        return {
            "hessian": w["smaller_abs_hessian"],
            "height_0_10": w.get("height_change_distance_0_10"),
            "source": "certificate robustness.wells.stable",
        }
    if meta.get("stable_well"):
        w = meta["stable_well"]
        return {
            "hessian": w["smaller_abs_hessian"],
            "height_0_10": w.get("height_change_distance_0_10"),
            "source": "certificate stable_well",
        }
    body = _body_for_recompute(stem, meta)
    if body is None:
        return {"error": "no well field and no recompute body"}
    com = np.asarray(meta["com"], dtype=np.float64)
    stable = next(item for item in meta["equilibria"] if item["kind"] == "stable")
    equilibrium = {
        "kind": "stable",
        "theta": float(stable["theta"]),
        "polar": float(stable["polar"]),
        "height": float(stable["height"]),
    }
    w = measure_equilibrium_well(body, equilibrium, com)
    return {
        "hessian": w["smaller_abs_hessian"],
        "height_0_10": w["height_change_distance_0_10"],
        "source": "measure_equilibrium_well (recomputed)",
    }


def main():
    rows = []
    for stem, path in STEM_TO_CERT.items():
        meta = json.loads(path.read_text(encoding="utf-8"))
        well = stable_well(meta, stem)
        checker = meta.get("checker") or (
            "analytic.validator.certify" if meta.get("certified") else None
        )
        rng = (meta.get("robustness") or {}).get("polished_radius") or meta.get("radius")
        if isinstance(rng, dict) and "range" not in rng:
            rng = meta.get("radius", {})
        rows.append(
            {
                "stem": stem,
                "checker": checker,
                "range": rng.get("range") if isinstance(rng, dict) else None,
                **well,
                "reference_floor": FLOOR,
            }
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()