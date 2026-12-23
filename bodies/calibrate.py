import numpy as np
from bodies.mesh_radial import mesh_radial
from bodies.varkonyi_domokos import radius
from eval.geometry import is_convex, mass_properties
from eval.topology import weld_mesh


def mesh_com(c, d, n_polar, n_azimuth):
    def radius_fn(theta, phi):
        return radius(theta, phi, c, d)

    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    triangles = vertices[faces]
    _volume, com = mass_properties(triangles)
    return np.asarray(com, dtype=np.float64)


def _mesh_convex(c, d, n_polar, n_azimuth) -> bool:
    def radius_fn(theta, phi):
        return radius(theta, phi, c, d)

    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    welded = weld_mesh(vertices[faces], 1e-9 * 4.0)
    return is_convex(welded, 1e-8 * 4.0)


def _symmetry_failed(com) -> bool:
    return abs(float(com[0])) > 1e-8 or abs(float(com[1])) > 1e-8


def _search_c(d, n_polar, n_azimuth):
    history = []

    def eval_c(c):
        com = mesh_com(c, d, n_polar, n_azimuth)
        entry = {"c": float(c), "d": float(d), "com": com.tolist()}
        if _symmetry_failed(com):
            entry["symmetry_failed"] = True
            entry["reason"] = "symmetry failed"
        history.append(entry)
        return com

    c_lo, c_hi = 0.1, 1.0
    best_c = 0.275
    best_com = eval_c(best_c)
    com_lo = eval_c(c_lo)
    com_hi = eval_c(c_hi)
    if com_lo[2] == 0 or com_lo[2] * com_hi[2] < 0:
        lo, hi = c_lo, c_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            com_mid = eval_c(mid)
            if abs(com_mid[2]) < abs(best_com[2]):
                best_c, best_com = mid, com_mid
            if com_lo[2] * com_mid[2] <= 0:
                hi = mid
                com_hi = com_mid
            else:
                lo = mid
                com_lo = com_mid
    else:
        for c in np.linspace(0.1, 1.0, 17, dtype=np.float64):
            com = eval_c(c)
            if np.linalg.norm(com) < np.linalg.norm(best_com):
                best_c, best_com = float(c), com
    return best_c, best_com, history


def calibrate_parameters(n_polar=64, n_azimuth=128):
    d = 5e-5
    history = []
    last = None
    while d >= 1e-6:
        c, com, local = _search_c(d, n_polar, n_azimuth)
        history.extend(local)
        convex = _mesh_convex(c, d, n_polar, n_azimuth)
        last = {
            "c": float(c),
            "d": float(d),
            "com": np.asarray(com, dtype=np.float64).tolist(),
            "convex": bool(convex),
            "history": history,
        }
        if any(item.get("symmetry_failed") for item in local):
            last["symmetry_failed"] = True
            last["reason"] = "symmetry failed"
        if np.linalg.norm(com) <= 1e-8 and convex:
            return last
        if d <= 1e-6:
            break
        d = max(0.5 * d, 1e-6)
    last["failed"] = True
    last["reason"] = "COM centering or convexity did not converge down to d=1e-6"
    if last.get("symmetry_failed"):
        last["reason"] = (
            "symmetry failed; COM centering or convexity did not converge down to d=1e-6"
        )
    return last
