"""Search intersecting helices and a vertex at the unstable contact.

The smooth checker ``analytic.validator.certify`` assumes a smooth radial
graph. A body that keeps a vertex at the unstable contact is the convex hull
of a certified smooth body and one exterior apex. That hull is accepted only
by the support-function checker in this module. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.spatial import ConvexHull

from analytic.bodies import harmonic_phase
from analytic.coords import surface_derivatives
from analytic.equilibria import _classify, find_equilibria
from analytic.jets import RadialBody, _POLAR, _THETA, _lambdify_jet
from analytic.mass import converged_mass_properties
from analytic.radial import _legendre_zonal, rotation_mapping_to_z
from analytic.robust_range_search import measure_equilibrium_well, polished_com_radius_range
from analytic.search import LINEAR_PHASE_B
from analytic.validator import certify


BASE = {
    "beta": 0.06815,
    "delta": 0.01118,
    "correction_power": 3.9,
    "delta3": 0.00172,
    "third_power": 5.0,
    "p4": -0.0079,
}
INTERSECTION = {
    "scale": 0.996,
    "p4": -0.0079,
    "theta_u": 3.90126,
    "polar_u": 1.57080,
    "ridges": (
        (0.0027, 1.15, 1, 4),
        (0.0027, -1.15, 1, 4),
        (0.0005, 0.0, 1, 5),
    ),
}
VERTEX_POKE = 0.129
STABLE_HESSIAN_FLOOR = 0.004947272880806503
STABLE_HEIGHT_FLOOR = 2.4755698698197826e-05
RANGE_BAR = 0.12967887314287413
SMOOTH_NAME = "cross_helix_s0.996_a0.0027_k1.15_t0.0005_p4m0.0079"
VERTEX_NAME = "cross_helix_vertex_poke0.129"
FORMULA = (
    "r = 1 + scale * (beta sin(polar) cos(psi) + delta sin(polar)^p cos(2 psi)"
    " + delta3 sin(polar)^p3 cos(3 psi)) + p4 P4(cos polar)"
    " + sum amp sin(polar)^power cos(harmonic (theta - theta_u - slope (polar - polar_u)))"
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def intersection_radius(theta, polar, params=INTERSECTION, base=BASE, coeffs=LINEAR_PHASE_B):
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    psi = theta - harmonic_phase(polar, coeffs)
    sine = np.sin(polar)
    helical = (
        base["beta"] * sine * np.cos(psi)
        + base["delta"] * np.power(sine, base["correction_power"]) * np.cos(2.0 * psi)
        + base["delta3"] * np.power(sine, base["third_power"]) * np.cos(3.0 * psi)
    )
    radius = 1.0 + params["scale"] * helical + params["p4"] * _legendre_zonal(polar, 4)
    for amp, slope, harmonic, power in params["ridges"]:
        ridge = params["theta_u"] + slope * (polar - params["polar_u"])
        radius = radius + amp * np.power(sine, power) * np.cos(harmonic * (theta - ridge))
    return radius


def intersection_body(params=INTERSECTION, base=BASE, coeffs=LINEAR_PHASE_B):
    """Smooth body whose unstable contact is the crossing of three helical ridges."""
    phase = float(coeffs[0]) * _POLAR
    for index, coeff in enumerate(coeffs[1:], start=1):
        phase = phase + float(coeff) * sp.sin(2 * index * _POLAR)
    psi = _THETA - phase
    sine = sp.sin(_POLAR)
    helical = (
        float(base["beta"]) * sine * sp.cos(psi)
        + float(base["delta"]) * sine ** float(base["correction_power"]) * sp.cos(2 * psi)
        + float(base["delta3"]) * sine ** float(base["third_power"]) * sp.cos(3 * psi)
    )
    axis = sp.cos(_POLAR)
    radius_expr = (
        1
        + float(params["scale"]) * helical
        + float(params["p4"]) * (35 * axis ** 4 - 30 * axis ** 2 + 3) / 8
    )
    for amp, slope, harmonic, power in params["ridges"]:
        ridge = float(params["theta_u"]) + float(slope) * (_POLAR - float(params["polar_u"]))
        radius_expr = radius_expr + float(amp) * sine ** int(power) * sp.cos(
            int(harmonic) * (_THETA - ridge)
        )
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())

    def radius(theta, polar):
        return intersection_radius(theta, polar, params, base, coeffs)

    return RadialBody(radius, jet, "cross_helix_intersection")


def surface_cloud(body, n_polar=160, n_azimuth=320):
    polar = np.linspace(0.0, np.pi, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(body(theta_grid, polar_grid), dtype=np.float64)
    points = np.stack(
        (
            radius * np.sin(polar_grid) * np.cos(theta_grid),
            radius * np.sin(polar_grid) * np.sin(theta_grid),
            radius * np.cos(polar_grid),
        ),
        axis=-1,
    )
    return points.reshape(-1, 3)


def hull_mass(points):
    hull = ConvexHull(points)
    origin = points[hull.vertices[0]]
    volume = 0.0
    com = np.zeros(3)
    for simplex in hull.simplices:
        tri = points[simplex]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(normal, tri[0] - origin) < 0.0:
            tri = tri[[0, 2, 1]]
        tetra = float(np.dot(tri[0] - origin, np.cross(tri[1] - origin, tri[2] - origin)) / 6.0)
        volume += tetra
        com += tetra * (origin + tri[0] + tri[1] + tri[2]) / 4.0
    return float(volume), com / volume, hull


def _surface_point(body, theta, polar):
    radius = float(np.asarray(body(theta, polar)))
    return np.array(
        [
            radius * np.sin(polar) * np.cos(theta),
            radius * np.sin(polar) * np.sin(theta),
            radius * np.cos(polar),
        ],
        dtype=np.float64,
    )


class SmoothSupport:
    """Global support of a radial body, from a dense cloud and a local polish."""

    def __init__(self, body, n_polar=160, n_azimuth=320):
        self.body = body
        self.points = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)
        polar = np.linspace(0.0, np.pi, n_polar)
        theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
        theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
        self.theta = theta_grid.reshape(-1)
        self.polar = polar_grid.reshape(-1)
        self.step_t = 2.0 * np.pi / n_azimuth
        self.step_p = np.pi / max(n_polar - 1, 1)

    def support(self, direction):
        direction = np.asarray(direction, dtype=np.float64)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-15)
        index = int(np.argmax(self.points @ direction))
        theta = float(self.theta[index])
        polar = float(self.polar[index])
        best = float(np.dot(direction, self.points[index]))
        step_t = self.step_t
        step_p = self.step_p
        for _ in range(18):
            improved = False
            for dtheta, dpolar in (
                (step_t, 0.0),
                (-step_t, 0.0),
                (0.0, step_p),
                (0.0, -step_p),
                (step_t, step_p),
                (step_t, -step_p),
                (-step_t, step_p),
                (-step_t, -step_p),
            ):
                trial_theta = (theta + dtheta) % (2.0 * np.pi)
                trial_polar = min(max(polar + dpolar, 1e-8), np.pi - 1e-8)
                value = float(np.dot(direction, _surface_point(self.body, trial_theta, trial_polar)))
                if value > best:
                    best = value
                    theta = trial_theta
                    polar = trial_polar
                    improved = True
            if not improved:
                step_t *= 0.5
                step_p *= 0.5
        return best, theta, polar


def hull_height(support, direction, com, anchors):
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-15)
    value, _theta, _polar = support.support(direction)
    owner = "smooth"
    for anchor in anchors:
        trial = float(np.dot(direction, anchor))
        if trial > value + 1e-12:
            value = trial
            owner = "anchor"
    return value - float(np.dot(direction, com)), owner


def apex_from_unstable(body, poke):
    com = np.asarray(converged_mass_properties(body)["com"], dtype=np.float64)
    equilibria = find_equilibria(body, com)
    unstable = next(item for item in equilibria["equilibria"] if item["kind"] == "unstable")
    frame = surface_derivatives(body, unstable["theta"], unstable["polar"])
    point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
    normal = np.asarray(frame["normal"], dtype=np.float64).reshape(3)
    return point + float(poke) * normal, point, normal, unstable


def exposed_smooth_equilibria(body, com, anchors):
    found = find_equilibria(body, com)
    kept = []
    hidden = []
    for item in found["equilibria"]:
        frame = surface_derivatives(body, item["theta"], item["polar"])
        point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
        normal = np.asarray(frame["normal"], dtype=np.float64).reshape(3)
        support = float(np.dot(normal, point))
        covered = any(float(np.dot(normal, anchor)) > support + 1e-8 for anchor in anchors)
        if covered:
            hidden.append(item)
        else:
            kept.append(item)
    return found, kept, hidden


def apex_is_unstable(support, apex, com, anchors, angle=0.06):
    direction = np.asarray(apex, dtype=np.float64) - np.asarray(com, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    smooth, _theta, _polar = support.support(direction)
    exposed = float(np.dot(direction, apex)) > smooth + 1e-8
    height0 = float(np.dot(direction, np.asarray(apex) - com))
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    tangent_a = np.cross(direction, helper)
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(direction, tangent_a)
    changes = []
    for yaw in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        tilted = direction + angle * (np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b)
        tilted = tilted / np.linalg.norm(tilted)
        height, _owner = hull_height(support, tilted, com, anchors)
        changes.append(height - height0)
    return {
        "exposed": bool(exposed),
        "height": height0,
        "direction": direction,
        "neighbor_height_change_min": float(min(changes)),
        "neighbor_height_change_max": float(max(changes)),
        "all_neighbors_lower": bool(max(changes) < -1e-8),
    }


def cone_neighborhood(support, apex, com, anchors):
    """COM height must fall monotonically away from the apex until the smooth body."""
    direction = np.asarray(apex, dtype=np.float64) - np.asarray(com, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    tangent_a = np.cross(direction, helper)
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(direction, tangent_a)
    height0, owner0 = hull_height(support, direction, com, anchors)
    yaws = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    radius = 0.4
    height = None
    owners = None
    radii = None
    outer_smooth = False
    while radius <= 1.6:
        radii = np.linspace(0.02, radius, 28)
        height = np.zeros((len(radii), len(yaws)))
        owners = np.empty(height.shape, dtype=object)
        for i, rad in enumerate(radii):
            for j, yaw in enumerate(yaws):
                tilted = direction + rad * (np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b)
                tilted = tilted / np.linalg.norm(tilted)
                height[i, j], owners[i, j] = hull_height(support, tilted, com, anchors)
        if bool(np.all(owners[-1] == "smooth")):
            outer_smooth = True
            break
        radius += 0.2
    maxima = 0
    minima = 0
    mono = True
    for j in range(len(yaws)):
        sequence = [height0] + list(height[:, j])
        if any(sequence[k + 1] > sequence[k] + 2e-7 for k in range(len(sequence) - 1)):
            mono = False
    for i in range(1, len(radii) - 1):
        for j in range(len(yaws)):
            neighbors = [
                height[i - 1, j],
                height[i + 1, j],
                height[i, (j - 1) % len(yaws)],
                height[i, (j + 1) % len(yaws)],
            ]
            if height[i, j] > max(neighbors) + 1e-7:
                maxima += 1
            if height[i, j] < min(neighbors) - 1e-7:
                minima += 1
    return {
        "apex_owner": owner0,
        "apex_height": float(height0),
        "radius": float(radius),
        "outer_smooth": bool(outer_smooth),
        "monotonic_drop": bool(mono),
        "extra_maxima": int(maxima),
        "extra_minima": int(minima),
        "outer_min_height": float(height[-1].min()),
    }


def hull_radius_moments(points, hull, com):
    area = 0.0
    weighted = 0.0
    radii = []
    weights = []
    for simplex in hull.simplices:
        tri = points[simplex]
        tri_area = 0.5 * float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))
        rho = float(np.linalg.norm(tri.mean(axis=0) - com))
        area += tri_area
        weighted += tri_area * rho
        radii.append(rho)
        weights.append(tri_area)
    mean = weighted / area
    variance = float(np.sum(np.asarray(weights) * (np.asarray(radii) - mean) ** 2) / area)
    return {"area": area, "mean": mean, "variance": variance}


def check_vertex_hull(body, poke=VERTEX_POKE, n_polar=260, n_azimuth=520):
    """Accept a vertex hull only when the support-function checker finds one of each rest."""
    apex, smooth_point, smooth_normal, smooth_unstable = apex_from_unstable(body, poke)
    anchors = [apex]
    points = np.vstack((surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth), apex))
    volume, com, hull = hull_mass(points)
    support = SmoothSupport(body)
    found, kept, hidden = exposed_smooth_equilibria(body, com, anchors)
    apex_check = apex_is_unstable(support, apex, com, anchors)
    cone = cone_neighborhood(support, apex, com, anchors)
    stables = [item for item in kept if item["kind"] == "stable"]
    well = measure_equilibrium_well(body, stables[0], com) if len(stables) == 1 else None
    smooth_radii = polished_com_radius_range(body, com)
    rho_apex = float(np.linalg.norm(apex - com))
    rho_max = max(float(smooth_radii["rho_max"]), rho_apex)
    rho_min = min(float(smooth_radii["rho_min"]), rho_apex)
    radius_range = (rho_max - rho_min) / rho_max
    moments = hull_radius_moments(points, hull, com)
    neighborhood_gaps = []
    if stables:
        for dtheta, dpolar in ((0.10, 0.0), (-0.10, 0.0), (0.0, 0.10), (0.0, -0.10)):
            frame = surface_derivatives(
                body, stables[0]["theta"] + dtheta, stables[0]["polar"] + dpolar
            )
            point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
            normal = np.asarray(frame["normal"], dtype=np.float64).reshape(3)
            neighborhood_gaps.append(float(np.dot(normal, apex) - np.dot(normal, point)))
    reasons = []
    if len(stables) != 1 or any(item["kind"] != "stable" for item in kept):
        reasons.append("exposed smooth equilibria are not exactly one stable contact")
    if not hidden or any(item["kind"] != "unstable" for item in hidden):
        reasons.append("the smooth unstable contact is not hidden by the apex")
    if not apex_check["exposed"] or not apex_check["all_neighbors_lower"]:
        reasons.append("the apex is not a single unstable vertex contact")
    if (
        cone["apex_owner"] != "anchor"
        or not cone["monotonic_drop"]
        or cone["extra_maxima"]
        or cone["extra_minima"]
        or not cone["outer_smooth"]
    ):
        reasons.append("the cone around the apex has another height critical point")
    if neighborhood_gaps and min(neighborhood_gaps) > -1e-6:
        reasons.append("the stable neighborhood is cut by the apex")
    if well is None:
        reasons.append("stable well was not measured")
    else:
        if well["smaller_abs_hessian"] < STABLE_HESSIAN_FLOOR:
            reasons.append("stable height Hessian is below the current-best floor")
        if well["height_change_distance_0_10"] < STABLE_HEIGHT_FLOOR:
            reasons.append("stable height change at distance 0.10 is below the current-best floor")
    if radius_range <= RANGE_BAR:
        reasons.append("COM-radius range does not beat the archived best")
    return {
        "name": VERTEX_NAME,
        "accepted": len(reasons) == 0,
        "solved": False,
        "checker": "support_function_vertex_hull",
        "smooth_validator_used": False,
        "reasons": reasons,
        "poke": float(poke),
        "apex": apex.tolist(),
        "smooth_unstable_point": smooth_point.tolist(),
        "smooth_unstable_normal": smooth_normal.tolist(),
        "smooth_unstable_equilibrium": {
            "theta": float(smooth_unstable["theta"]),
            "polar": float(smooth_unstable["polar"]),
        },
        "volume": volume,
        "com": com.tolist(),
        "mass_grid": {"n_polar": n_polar, "n_azimuth": n_azimuth},
        "finder_counts": found["counts"],
        "exposed_smooth_equilibria": [
            {
                "kind": item["kind"],
                "theta": float(item["theta"]),
                "polar": float(item["polar"]),
                "height": float(item["height"]),
            }
            for item in kept
        ],
        "hidden_smooth_equilibria": [
            {
                "kind": item["kind"],
                "theta": float(item["theta"]),
                "polar": float(item["polar"]),
                "height": float(item["height"]),
            }
            for item in hidden
        ],
        "stable_well": well,
        "apex_check": apex_check,
        "cone": cone,
        "stable_neighborhood_support_gap": neighborhood_gaps,
        "radius": {
            "rho_min": rho_min,
            "rho_max": rho_max,
            "range": radius_range,
            "smooth": smooth_radii,
            "apex_rho": rho_apex,
        },
        "hull_mesh_radius": moments,
        "height_gap": None if well is None else float(apex_check["height"] - well["height"]),
        "why_one_unstable_contact": (
            "The smooth unstable Gauss-map point remains an equilibrium of the underlying "
            "surface, but the apex lies strictly outside its supporting plane, so that point "
            "is inside the hull. The apex is exposed, and COM height falls in every neighboring "
            "support direction. The conical patch between the apex and the silhouette has no "
            "further height critical point: height decreases monotonically until the contact "
            "returns to the smooth body. The only exposed smooth equilibrium is the stable contact."
        ),
    }


def certify_smooth_intersection(body=None):
    body = intersection_body() if body is None else body
    report = certify(
        body,
        SMOOTH_NAME,
        {
            "formula": FORMULA,
            "base": BASE,
            "intersection": {
                "scale": INTERSECTION["scale"],
                "p4": INTERSECTION["p4"],
                "theta_u": INTERSECTION["theta_u"],
                "polar_u": INTERSECTION["polar_u"],
                "ridges": [list(item) for item in INTERSECTION["ridges"]],
            },
            "coeffs": list(LINEAR_PHASE_B),
        },
        proof_notes=[
            "Three helical ridges cross at the unstable equilibrium.",
            "The smooth analytic validator certified this radial graph.",
        ],
    )
    if report.get("certified") and report.get("equilibria"):
        measurement = {
            "com": report["com"],
            "counts": report["counts"],
        }
        wells = {}
        com = np.asarray(report["com"], dtype=np.float64)
        for item in report["equilibria"]:
            if item["kind"] in ("stable", "unstable"):
                wells[item["kind"]] = measure_equilibrium_well(body, item, com)
        measurement["wells"] = wells
        if "stable" in wells and "unstable" in wells:
            measurement["height_gap"] = float(wells["unstable"]["height"] - wells["stable"]["height"])
        measurement["polished_radius"] = polished_com_radius_range(body, com)
        report["robustness"] = measurement
    report["solved"] = False
    return report


def resting_rotation_from_stable(body, stable):
    frame = surface_derivatives(body, stable["theta"], stable["polar"])
    normal = np.asarray(frame["normal"], dtype=np.float64).reshape(3)
    return rotation_mapping_to_z(-normal)


def write_vertex_stl(body, stable, apex, path, n_polar=160, n_azimuth=320):
    rotation = resting_rotation_from_stable(body, stable)
    points = np.vstack((surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth), apex))
    hull = ConvexHull(points)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("solid {}\n".format(path.stem))
        for simplex in hull.simplices:
            tri = np.stack([rotation @ points[index] for index in simplex])
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = float(np.linalg.norm(normal))
            if length > 0.0:
                normal = normal / length
            handle.write("  facet normal {:.16e} {:.16e} {:.16e}\n".format(*normal))
            handle.write("    outer loop\n")
            for vertex in tri:
                handle.write("      vertex {:.16e} {:.16e} {:.16e}\n".format(*vertex))
            handle.write("    endloop\n")
            handle.write("  endfacet\n")
        handle.write("endsolid {}\n".format(path.stem))
    rotated = points @ rotation.T
    return {
        "path": str(path),
        "n_triangles": int(len(hull.simplices)),
        "z_min": float(rotated[:, 2].min()),
        "z_max": float(rotated[:, 2].max()),
    }


def write_vertex_png(body, com, stable, apex, path, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    com = np.asarray(com, dtype=np.float64)
    points = surface_cloud(body, n_polar=72, n_azimuth=144)
    stable_point = _surface_point(body, stable["theta"], stable["polar"])
    apex = np.asarray(apex, dtype=np.float64)
    # Draw the apex and a few cone generators so the vertex contact is visible.
    nearest = points[np.argsort(np.linalg.norm(points - apex, axis=1))[:48]]
    generators = []
    for sample in nearest:
        for fraction in np.linspace(0.15, 1.0, 6):
            generators.append((1.0 - fraction) * sample + fraction * apex)
    points = np.vstack((points, apex, np.asarray(generators)))
    rho = np.linalg.norm(points - com, axis=1)
    fig = plt.figure(figsize=(10.5, 4.8))
    views = (
        (stable_point - com, "view toward the stable contact", "stable"),
        (apex - com, "view toward the unstable contact", "unstable"),
    )
    for index, (direction, title, shown_kind) in enumerate(views, start=1):
        axis = fig.add_subplot(1, 2, index, projection="3d")
        axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=rho,
            cmap="viridis",
            s=4,
            linewidths=0,
        )
        view = direction / max(float(np.linalg.norm(direction)), 1e-15)
        contacts = (
            ("stable", stable_point, "o"),
            ("unstable", apex, "x"),
        )
        for kind, contact, marker in contacts:
            if kind != shown_kind:
                continue
            outward = contact - com
            if float(np.dot(outward, view)) <= 0.0:
                continue
            shown = contact + 0.04 * outward / max(float(np.linalg.norm(outward)), 1e-15)
            marker_kwargs = {
                "c": "white" if kind == "stable" else "black",
                "marker": marker,
                "s": 90,
                "label": kind,
                "depthshade": False,
            }
            if kind == "stable":
                marker_kwargs["edgecolors"] = "black"
                marker_kwargs["linewidths"] = 1.4
            axis.scatter([shown[0]], [shown[1]], [shown[2]], **marker_kwargs)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        elev = float(np.degrees(np.arcsin(np.clip(view[2], -1.0, 1.0))))
        azim = float(np.degrees(np.arctan2(view[1], view[0])))
        axis.view_init(elev=elev, azim=azim)
        axis.legend(loc="upper left")
    mapped = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(vmin=float(min(rho.min(), np.linalg.norm(apex - com))), vmax=float(max(rho.max(), np.linalg.norm(apex - com)))),
    )
    mapped.set_array([])
    fig.colorbar(mapped, ax=fig.axes, shrink=0.72, label="COM radius")
    fig.suptitle("{}  COM radius".format(name))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def write_certificate(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(report)
    payload["solved"] = False
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return str(path)
