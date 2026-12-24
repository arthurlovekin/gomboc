"""Search convex hulls with a crease at the unstable equilibrium.

The smooth checker ``analytic.validator.certify`` assumes a smooth radial
graph. A body with an edge is the convex hull of the smooth intersecting-helix
body and one or more exterior crease curves. That hull is accepted only by the
support-function checker in this module. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.coords import surface_derivatives
from analytic.equilibria import find_equilibria
from analytic.radial import rotation_mapping_to_z
from analytic.robust_range_search import measure_equilibrium_well
from analytic.split_helix_search import (
    INTERSECTION,
    STABLE_HEIGHT_FLOOR,
    STABLE_HESSIAN_FLOOR,
    SmoothSupport,
    exposed_smooth_equilibria,
    hull_mass,
    hull_radius_moments,
    intersection_body,
    surface_cloud,
    _jsonable,
    _surface_point,
)


CHECKER = "support_function_edge_hull"
VERTEX_RANGE = 0.22065808444323043


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    return vector / max(float(np.linalg.norm(vector)), 1e-15)


def _tangent_frame(direction):
    direction = _unit(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    tangent_a = _unit(np.cross(direction, helper))
    tangent_b = np.cross(direction, tangent_a)
    return tangent_a, tangent_b


def ridge_frame(body, polar, slope, theta_u=None, polar_u=None):
    theta_u = INTERSECTION["theta_u"] if theta_u is None else theta_u
    polar_u = INTERSECTION["polar_u"] if polar_u is None else polar_u
    polar = float(np.clip(polar, 1e-3, np.pi - 1e-3))
    theta = float((theta_u + slope * (polar - polar_u)) % (2.0 * np.pi))
    frame = surface_derivatives(body, theta, polar)
    point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
    normal = _unit(frame["normal"])
    tangent = _unit(np.asarray(frame["xp"], dtype=np.float64).reshape(3) + slope * np.asarray(frame["xt"], dtype=np.float64).reshape(3))
    binormal = _unit(np.cross(normal, tangent))
    return {
        "theta": theta,
        "polar": polar,
        "point": point,
        "normal": normal,
        "tangent": tangent,
        "binormal": binormal,
    }


def fade_weight(offset, half_length, fade, power):
    if half_length <= 0.0:
        return 0.0
    t = abs(float(offset)) / float(half_length)
    if not fade:
        return 1.0 if t <= 1.0 + 1e-12 else 0.0
    if t >= 1.0:
        return 0.0
    return float(max(0.0, 1.0 - t ** float(power)))


def crease_curve(body, slope, half_length, poke, fade=True, power=2.0, count=81, shift=0.0):
    """Exterior samples along one helical ridge, offset along the surface normal."""
    samples = []
    center = INTERSECTION["polar_u"] + float(shift)
    for polar in center + np.linspace(-half_length, half_length, int(count)):
        weight = fade_weight(polar - center, half_length, fade, power)
        frame = ridge_frame(body, polar, slope)
        point = frame["point"] + float(poke) * weight * frame["normal"]
        samples.append(
            {
                "point": point,
                "base": frame["point"],
                "normal": frame["normal"],
                "tangent": frame["tangent"],
                "binormal": frame["binormal"],
                "theta": frame["theta"],
                "polar": frame["polar"],
                "poke": float(poke) * weight,
                "weight": weight,
            }
        )
    return samples


def branch_curve(body, polar, slope, side, length, poke, fade=True, power=2.0, count=25):
    """A branch leaving the main ridge along the ridge binormal."""
    root = ridge_frame(body, polar, slope)
    samples = []
    for step in np.linspace(0.0, length, int(count)):
        weight = fade_weight(step, length, fade, power) if fade else 1.0
        probe = root["point"] + step * side * root["binormal"]
        theta = float(np.arctan2(probe[1], probe[0]) % (2.0 * np.pi))
        polar_p = float(
            np.clip(
                np.arccos(np.clip(probe[2] / max(float(np.linalg.norm(probe)), 1e-15), -1.0, 1.0)),
                1e-3,
                np.pi - 1e-3,
            )
        )
        frame = surface_derivatives(body, theta, polar_p)
        base = np.asarray(frame["x"], dtype=np.float64).reshape(3)
        normal = _unit(frame["normal"])
        samples.append(base + float(poke) * weight * normal)
    return np.asarray(samples, dtype=np.float64)


class HullSupport:
    """Support height of a smooth body plus exterior anchors."""

    def __init__(self, body, anchors, cloud):
        self.body = body
        self.anchors = np.asarray(anchors, dtype=np.float64).reshape(-1, 3)
        self.cloud = np.asarray(cloud, dtype=np.float64)
        self.points = self.cloud if len(self.anchors) == 0 else np.vstack((self.cloud, self.anchors))
        self.smooth = SmoothSupport(body, n_polar=120, n_azimuth=240)

    def support(self, direction):
        direction = _unit(direction)
        smooth, theta, polar = self.smooth.support(direction)
        owner = "smooth"
        value = smooth
        if len(self.anchors):
            dots = self.anchors @ direction
            index = int(np.argmax(dots))
            if float(dots[index]) > value + 1e-12:
                value = float(dots[index])
                owner = "anchor"
        return value, owner, theta, polar

    def height(self, direction, com):
        value, owner, _theta, _polar = self.support(direction)
        direction = _unit(direction)
        return value - float(np.dot(direction, com)), owner


def neighbor_height_changes(support, point, com, angle=0.06, count=16):
    direction = _unit(np.asarray(point, dtype=np.float64) - com)
    height0, owner0 = support.height(direction, com)
    tangent_a, tangent_b = _tangent_frame(direction)
    changes = []
    for yaw in np.linspace(0.0, 2.0 * np.pi, count, endpoint=False):
        tilted = direction + angle * (np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b)
        height, _owner = support.height(tilted, com)
        changes.append(height - height0)
    return {
        "height": float(height0),
        "owner": owner0,
        "direction": direction,
        "neighbor_height_change_min": float(min(changes)),
        "neighbor_height_change_max": float(max(changes)),
        "all_neighbors_lower": bool(max(changes) < -1e-8),
        "all_neighbors_higher": bool(min(changes) > 1e-8),
    }


def crease_height_profile(support, samples, com):
    heights = []
    owners = []
    exposed = []
    for sample in samples:
        point = sample["point"] if isinstance(sample, dict) else sample
        direction = _unit(np.asarray(point, dtype=np.float64) - com)
        height, owner = support.height(direction, com)
        smooth, _theta, _polar = support.smooth.support(direction)
        heights.append(height)
        owners.append(owner)
        exposed.append(float(np.dot(direction, point)) > smooth + 1e-8)
    return {
        "heights": heights,
        "owners": owners,
        "exposed": exposed,
        "exposed_count": int(sum(exposed)),
    }


def separated_unstable_samples(support, samples, com, drop=2e-4):
    """Crease samples that are local height maxima and separated by a drop."""
    profile = crease_height_profile(support, samples, com)
    heights = profile["heights"]
    peaks = []
    for index, height in enumerate(heights):
        left = heights[index - 1] if index else height - 1.0
        right = heights[index + 1] if index + 1 < len(heights) else height - 1.0
        if height + 1e-12 >= left and height + 1e-12 >= right and profile["exposed"][index]:
            point = samples[index]["point"] if isinstance(samples[index], dict) else samples[index]
            check = neighbor_height_changes(support, point, com, angle=0.05, count=12)
            if check["all_neighbors_lower"]:
                peaks.append({"index": index, "height": height, "point": np.asarray(point).tolist()})
    separated = []
    for peak in peaks:
        if not separated:
            separated.append(peak)
            continue
        previous = separated[-1]
        lo = min(previous["index"], peak["index"])
        hi = max(previous["index"], peak["index"])
        valley = min(heights[lo : hi + 1])
        if min(previous["height"], peak["height"]) - valley > drop:
            separated.append(peak)
        elif peak["height"] > previous["height"]:
            separated[-1] = peak
    return profile, separated


def tent_scan(support, samples, com, contact_point):
    """Height must fall away from the crease contact across the tent."""
    direction = _unit(np.asarray(contact_point, dtype=np.float64) - com)
    height0, owner0 = support.height(direction, com)
    # Use the contact frame from the nearest crease sample.
    nearest = min(
        samples,
        key=lambda sample: float(np.linalg.norm((sample["point"] if isinstance(sample, dict) else sample) - contact_point)),
    )
    if isinstance(nearest, dict):
        tangent = nearest["tangent"]
        binormal = nearest["binormal"]
    else:
        tangent, binormal = _tangent_frame(direction)
    maxima = 0
    rises = 0
    transverse_drop = []
    radius = 0.55
    steps = 16
    yaws = (("tangent+", tangent), ("tangent-", -tangent), ("side+", binormal), ("side-", -binormal))
    for name, axis in yaws:
        previous = height0
        axis = _unit(axis - direction * np.dot(axis, direction))
        for step in range(1, steps + 1):
            tilted = _unit(direction + (radius * step / steps) * axis)
            height, owner = support.height(tilted, com)
            if height > previous + 2e-7:
                rises += 1
            previous = height
            if name.startswith("side"):
                transverse_drop.append(height0 - height)
    # Coarse polar neighborhood around the contact direction.
    tangent_a, tangent_b = _tangent_frame(direction)
    grid = []
    for rad in np.linspace(0.04, 0.45, 10):
        row = []
        for yaw in np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False):
            tilted = _unit(direction + rad * (np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b))
            height, _owner = support.height(tilted, com)
            row.append(height)
        grid.append(row)
    grid = np.asarray(grid)
    for i in range(1, grid.shape[0] - 1):
        for j in range(grid.shape[1]):
            neighbors = (
                grid[i - 1, j],
                grid[i + 1, j],
                grid[i, (j - 1) % grid.shape[1]],
                grid[i, (j + 1) % grid.shape[1]],
            )
            if grid[i, j] > max(neighbors) + 1e-7:
                maxima += 1
    return {
        "contact_owner": owner0,
        "contact_height": float(height0),
        "radial_rises": int(rises),
        "extra_maxima": int(maxima),
        "min_transverse_drop": float(min(transverse_drop) if transverse_drop else 0.0),
    }


def sphere_height_extrema(points, com, n_polar=48, n_azimuth=96, angle=0.28):
    """Cluster prominent support-height maxima and minima on a direction grid."""
    polar = np.linspace(0.08, np.pi - 0.08, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    directions = np.stack(
        (
            np.sin(polar_grid) * np.cos(theta_grid),
            np.sin(polar_grid) * np.sin(theta_grid),
            np.cos(polar_grid),
        ),
        axis=-1,
    )
    flat = directions.reshape(-1, 3)
    height = (flat @ points.T).max(axis=1) - flat @ com
    height = height.reshape(n_polar, n_azimuth)

    def _clusters(kind):
        hits = []
        for i in range(1, n_polar - 1):
            for j in range(n_azimuth):
                window = height[i - 1 : i + 2, [ (j - 1) % n_azimuth, j, (j + 1) % n_azimuth ]]
                value = height[i, j]
                if kind == "max" and value + 1e-12 >= float(np.max(window)):
                    drop = value - float(np.min(window))
                    if drop >= 5e-5:
                        hits.append((directions[i, j], value))
                if kind == "min" and value - 1e-12 <= float(np.min(window)):
                    rise = float(np.max(window)) - value
                    if rise >= 5e-5:
                        hits.append((directions[i, j], value))
        clusters = []
        for direction, value in hits:
            placed = False
            for cluster in clusters:
                if float(np.arccos(np.clip(np.dot(direction, cluster["direction"]), -1.0, 1.0))) < angle:
                    better = value > cluster["value"] if kind == "max" else value < cluster["value"]
                    if better:
                        cluster["direction"] = direction
                        cluster["value"] = float(value)
                    cluster["count"] += 1
                    placed = True
                    break
            if not placed:
                clusters.append({"direction": direction, "value": float(value), "count": 1})
        return clusters

    return {"maxima": _clusters("max"), "minima": _clusters("min")}


def neighborhood_height_rise(support, direction, com, distance_angle=0.10):
    direction = _unit(direction)
    height0, _owner = support.height(direction, com)
    tangent_a, tangent_b = _tangent_frame(direction)
    rises = []
    for yaw in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        tilted = _unit(direction + distance_angle * (np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b))
        height, _owner = support.height(tilted, com)
        rises.append(height - height0)
    return {
        "height": float(height0),
        "min_rise": float(min(rises)),
        "rises": [float(item) for item in rises],
    }


def stable_neighborhood_gaps(body, stable, anchors):
    gaps = []
    for dtheta, dpolar in ((0.10, 0.0), (-0.10, 0.0), (0.0, 0.10), (0.0, -0.10)):
        frame = surface_derivatives(body, stable["theta"] + dtheta, stable["polar"] + dpolar)
        point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
        normal = _unit(frame["normal"])
        support = float(np.dot(normal, point))
        cover = max(float(np.dot(normal, anchor)) - support for anchor in anchors) if len(anchors) else -1.0
        gaps.append(cover)
    return gaps


def split_closeness(body, support, com, branches, main_poke):
    """A branch counts only when its samples beat the smooth-body support."""
    records = []
    exposed_branches = 0
    for branch in branches:
        excess = []
        for point in branch:
            direction = _unit(np.asarray(point, dtype=np.float64) - com)
            smooth, _theta, _polar = support.smooth.support(direction)
            excess.append(float(np.dot(direction, point)) - smooth)
        exposed_fraction = float(np.mean(np.asarray(excess) > 1e-4))
        tip = branch[-1]
        tip_check = neighbor_height_changes(support, tip, com, angle=0.05, count=12)
        records.append(
            {
                "exposed_fraction": exposed_fraction,
                "max_support_excess": float(max(excess)),
                "tip_support_excess": float(excess[-1]),
                "tip_all_neighbors_lower": bool(tip_check["all_neighbors_lower"]),
                "tip_height": float(tip_check["height"]),
                "length_samples": int(len(branch)),
            }
        )
        if exposed_fraction >= 0.5 and max(excess) > 1e-4:
            exposed_branches += 1
    return {
        "branches": records,
        "exposed_branch_count": int(exposed_branches),
        "target_branch_count": 4,
        "complete": bool(exposed_branches == 4 and all(not item["tip_all_neighbors_lower"] for item in records)),
        "main_poke": float(main_poke),
        "score": float(exposed_branches / 4.0),
    }


def check_edge_hull(
    body,
    anchors,
    crease_samples,
    name,
    pattern,
    fade,
    branches=None,
    cloud=None,
    n_polar=180,
    n_azimuth=360,
):
    """Accept an edge hull only when the support-function checker finds one rest of each kind."""
    anchors = [np.asarray(point, dtype=np.float64).reshape(3) for point in anchors]
    cloud = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth) if cloud is None else cloud
    points = np.vstack((cloud, np.asarray(anchors, dtype=np.float64)))
    volume, com, hull = hull_mass(points)
    support = HullSupport(body, anchors, cloud)
    found, kept, hidden = exposed_smooth_equilibria(body, com, anchors)
    stables = [item for item in kept if item["kind"] == "stable"]
    exposed_unstable = [item for item in kept if item["kind"] == "unstable"]
    exposed_other = [item for item in kept if item["kind"] not in ("stable", "unstable")]
    profile, separated = separated_unstable_samples(support, crease_samples, com)
    heights = profile["heights"]
    contact_index = int(np.argmax(heights)) if heights else 0
    contact = crease_samples[contact_index]
    contact_point = contact["point"] if isinstance(contact, dict) else contact
    contact_check = neighbor_height_changes(support, contact_point, com, angle=0.06, count=16)
    tent = tent_scan(support, crease_samples, com, contact_point)
    unstable_anchors = []
    for index, anchor in enumerate(anchors):
        check = neighbor_height_changes(support, anchor, com, angle=0.06, count=12)
        if check["all_neighbors_lower"] and check["owner"] == "anchor":
            unstable_anchors.append(
                {
                    "index": index,
                    "height": check["height"],
                    "direction": check["direction"].tolist(),
                }
            )
    contact_direction = contact_check["direction"]
    foreign_unstable = []
    for item in unstable_anchors:
        direction = np.asarray(item["direction"], dtype=np.float64)
        angle = float(np.arccos(np.clip(np.dot(direction, contact_direction), -1.0, 1.0)))
        if angle > 0.30:
            foreign_unstable.append(item)
    gaps = stable_neighborhood_gaps(body, stables[0], anchors) if stables else []
    stable_on_crease = bool(gaps) and min(gaps) > -1e-6
    well = None
    stable_rise = None
    if len(stables) == 1 and not stable_on_crease:
        well = measure_equilibrium_well(body, stables[0], com)
    if stables:
        frame = surface_derivatives(body, stables[0]["theta"], stables[0]["polar"])
        stable_direction = _unit(frame["normal"])
        stable_rise = neighborhood_height_rise(support, stable_direction, com)
    hull_points = points[hull.vertices]
    rho = np.linalg.norm(hull_points - com, axis=1)
    rho_min = float(rho.min())
    rho_max = float(rho.max())
    radius_range = (rho_max - rho_min) / rho_max
    moments = hull_radius_moments(points, hull, com)
    end_checks = []
    for sample in (crease_samples[0], crease_samples[-1]):
        point = sample["point"] if isinstance(sample, dict) else sample
        end_checks.append(neighbor_height_changes(support, point, com, angle=0.06, count=12))
    split = None if not branches else split_closeness(body, support, com, branches, contact.get("poke", 0.0) if isinstance(contact, dict) else 0.0)
    reasons = []
    if len(stables) != 1 or exposed_unstable or exposed_other:
        reasons.append("exposed smooth equilibria are not exactly one stable contact")
    if not contact_check["all_neighbors_lower"] or contact_check["owner"] != "anchor":
        reasons.append("the crease contact is not a single unstable maximum")
    if len(separated) != 1:
        reasons.append("the crease has separated unstable contacts")
    if foreign_unstable:
        reasons.append("an anchor away from the crease contact is a separate unstable vertex")
    if any(item["all_neighbors_lower"] for item in end_checks):
        reasons.append("a crease endpoint is a separate unstable vertex")
    if tent["contact_owner"] != "anchor" or tent["radial_rises"] or tent["extra_maxima"]:
        reasons.append("the tent around the crease has another height critical point")
    if tent["min_transverse_drop"] <= 1e-6:
        reasons.append("COM height does not fall transversely off the crease")
    if stable_on_crease:
        if stable_rise is None or stable_rise["min_rise"] < STABLE_HEIGHT_FLOOR:
            reasons.append("stable neighborhood height rise is below the current-best floor")
    else:
        if gaps and min(gaps) > -1e-6:
            reasons.append("the stable neighborhood is cut by the crease")
        if well is None:
            reasons.append("stable well was not measured")
        else:
            if well["smaller_abs_hessian"] < STABLE_HESSIAN_FLOOR:
                reasons.append("stable height Hessian is below the current-best floor")
            if well["height_change_distance_0_10"] < STABLE_HEIGHT_FLOOR:
                reasons.append("stable height change at distance 0.10 is below the current-best floor")
    return {
        "name": name,
        "pattern": pattern,
        "accepted": len(reasons) == 0,
        "solved": False,
        "checker": CHECKER,
        "smooth_validator_used": False,
        "reasons": reasons,
        "fade": bool(fade),
        "crease_stays_sharp": not bool(fade),
        "volume": float(volume),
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
        "stable_contact_smooth": not stable_on_crease,
        "stable_well": well,
        "stable_neighborhood_height_rise": stable_rise,
        "stable_neighborhood_support_gap": gaps,
        "crease_contact": {
            "index": contact_index,
            "point": np.asarray(contact_point, dtype=np.float64).tolist(),
            "height": float(contact_check["height"]),
            "all_neighbors_lower": bool(contact_check["all_neighbors_lower"]),
            "neighbor_height_change_min": contact_check["neighbor_height_change_min"],
            "neighbor_height_change_max": contact_check["neighbor_height_change_max"],
            "exposed_samples": profile["exposed_count"],
            "sample_count": len(crease_samples),
        },
        "separated_unstable_samples": separated,
        "unstable_anchors": unstable_anchors,
        "foreign_unstable_anchors": foreign_unstable,
        "endpoint_checks": [
            {
                "all_neighbors_lower": item["all_neighbors_lower"],
                "neighbor_height_change_max": item["neighbor_height_change_max"],
                "height": item["height"],
            }
            for item in end_checks
        ],
        "tent": tent,
        "split": split,
        "radius": {"rho_min": rho_min, "rho_max": rho_max, "range": float(radius_range)},
        "hull_mesh_radius": moments,
        "height_gap": None
        if well is None
        else float(contact_check["height"] - well["height"]),
        "anchor_count": len(anchors),
        "why_one_unstable_contact": (
            "The hull is convex by construction. Smooth Gauss-map equilibria that remain "
            "exposed are counted from the underlying surface. The crease is one contact "
            "region when support height along the crease has a single maximum, that maximum "
            "falls in every neighboring support direction, and no endpoint is itself an "
            "unstable vertex. A second crease maximum separated by a height drop is two "
            "unstable contacts and is rejected."
        ),
    }


def resting_rotation_from_stable(body, stable):
    frame = surface_derivatives(body, stable["theta"], stable["polar"])
    normal = _unit(frame["normal"])
    return rotation_mapping_to_z(-normal)


def write_edge_stl(points, stable_body, stable, path):
    rotation = resting_rotation_from_stable(stable_body, stable)
    hull = ConvexHull(points)
    interior = points[hull.vertices].mean(axis=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("solid {}\n".format(path.stem))
        for simplex in hull.simplices:
            order = list(simplex)
            tri = np.stack([rotation @ points[index] for index in order])
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if float(np.dot(normal, tri.mean(axis=0) - rotation @ interior)) < 0.0:
                order = [order[0], order[2], order[1]]
                tri = np.stack([rotation @ points[index] for index in order])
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


def write_edge_png(cloud, anchors, com, stable_point, unstable_point, path, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    com = np.asarray(com, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64).reshape(-1, 3)
    points = np.vstack((cloud, anchors)) if len(anchors) else cloud
    rho = np.linalg.norm(points - com, axis=1)
    fig = plt.figure(figsize=(10.5, 4.8))
    views = (
        (stable_point - com, "view toward the stable contact", "stable"),
        (unstable_point - com, "view toward the unstable contact", "unstable"),
    )
    for index, (direction, title, shown_kind) in enumerate(views, start=1):
        axis = fig.add_subplot(1, 2, index, projection="3d")
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=rho, cmap="viridis", s=4, linewidths=0)
        view = _unit(direction)
        contacts = (("stable", stable_point, "o"), ("unstable", unstable_point, "x"))
        for kind, contact, marker in contacts:
            if kind != shown_kind:
                continue
            outward = contact - com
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
        norm=plt.Normalize(vmin=float(rho.min()), vmax=float(rho.max())),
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


def anchors_from_samples(samples):
    points = []
    for sample in samples:
        point = sample["point"] if isinstance(sample, dict) else sample
        points.append(np.asarray(point, dtype=np.float64).reshape(3))
    return points
