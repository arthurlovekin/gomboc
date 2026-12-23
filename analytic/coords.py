"""Spherical radial-graph geometry.

Internal angles:
- theta: azimuth in [0, 2*pi)
- polar: colatitude in (0, pi), measured from +z
"""

from __future__ import annotations

import numpy as np


def cartesian(radius, theta, polar):
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    sp = np.sin(polar)
    return np.stack(
        (
            radius * sp * np.cos(theta),
            radius * sp * np.sin(theta),
            radius * np.cos(polar),
        ),
        axis=-1,
    )


def _as_points(theta, polar):
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    return np.broadcast_arrays(theta, polar)


def finite_difference_jet(radius_fn, theta, polar, h=1e-5):
    r = np.asarray(radius_fn(theta, polar), dtype=np.float64)
    rp = (
        np.asarray(radius_fn(theta, polar + h), dtype=np.float64)
        - np.asarray(radius_fn(theta, polar - h), dtype=np.float64)
    ) / (2.0 * h)
    rt = (
        np.asarray(radius_fn(theta + h, polar), dtype=np.float64)
        - np.asarray(radius_fn(theta - h, polar), dtype=np.float64)
    ) / (2.0 * h)
    rpp = (
        np.asarray(radius_fn(theta, polar + h), dtype=np.float64)
        - 2.0 * r
        + np.asarray(radius_fn(theta, polar - h), dtype=np.float64)
    ) / (h * h)
    rtt = (
        np.asarray(radius_fn(theta + h, polar), dtype=np.float64)
        - 2.0 * r
        + np.asarray(radius_fn(theta - h, polar), dtype=np.float64)
    ) / (h * h)
    rtp = (
        np.asarray(radius_fn(theta + h, polar + h), dtype=np.float64)
        - np.asarray(radius_fn(theta + h, polar - h), dtype=np.float64)
        - np.asarray(radius_fn(theta - h, polar + h), dtype=np.float64)
        + np.asarray(radius_fn(theta - h, polar - h), dtype=np.float64)
    ) / (4.0 * h * h)
    return r, rt, rp, rtt, rpp, rtp


def surface_derivatives(radius_fn, theta, polar, h=1e-5):
    """Return r, X, first and second partials, outward normal, and metric."""
    theta, polar = _as_points(theta, polar)
    jet_fn = getattr(radius_fn, "jet", None)
    if callable(jet_fn):
        r, rt, rp, rtt, rpp, rtp = jet_fn(theta, polar)
        r = np.asarray(r, dtype=np.float64)
        rt = np.asarray(rt, dtype=np.float64)
        rp = np.asarray(rp, dtype=np.float64)
        rtt = np.asarray(rtt, dtype=np.float64)
        rpp = np.asarray(rpp, dtype=np.float64)
        rtp = np.asarray(rtp, dtype=np.float64)
    else:
        r, rt, rp, rtt, rpp, rtp = finite_difference_jet(radius_fn, theta, polar, h=h)

    sp = np.sin(polar)
    cp = np.cos(polar)
    st = np.sin(theta)
    ct = np.cos(theta)
    er = np.stack((sp * ct, sp * st, cp), axis=-1)
    ep = np.stack((cp * ct, cp * st, -sp), axis=-1)
    et = np.stack((-sp * st, sp * ct, np.zeros_like(theta)), axis=-1)
    x = r[..., None] * er
    xp = rp[..., None] * er + r[..., None] * ep
    xt = rt[..., None] * er + r[..., None] * et
    xpp = rpp[..., None] * er + 2.0 * rp[..., None] * ep - r[..., None] * er
    xtt = rtt[..., None] * er + 2.0 * rt[..., None] * et + r[..., None] * np.stack(
        (-sp * ct, -sp * st, np.zeros_like(theta)), axis=-1
    )
    xtp = (
        rtp[..., None] * er
        + rt[..., None] * ep
        + rp[..., None] * et
        + r[..., None] * np.stack((-cp * st, cp * ct, np.zeros_like(theta)), axis=-1)
    )
    normal = np.cross(xp, xt)
    nlen = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.maximum(nlen, 1e-30)
    outward = np.sum(normal * er, axis=-1, keepdims=True)
    sign = np.where(outward >= 0.0, 1.0, -1.0)
    normal = normal * sign
    metric_e = np.sum(xp * xp, axis=-1)
    metric_f = np.sum(xp * xt, axis=-1)
    metric_g = np.sum(xt * xt, axis=-1)
    return {
        "r": r,
        "x": x,
        "xp": xp,
        "xt": xt,
        "xpp": xpp,
        "xtt": xtt,
        "xtp": xtp,
        "normal": normal,
        "E": metric_e,
        "F": metric_f,
        "G": metric_g,
        "er": er,
    }


def gaussian_curvature(radius_fn, theta, polar, h=1e-4):
    frame = surface_derivatives(radius_fn, theta, polar, h=h)
    n = frame["normal"]
    ell = np.sum(frame["xpp"] * n, axis=-1)
    emm = np.sum(frame["xtp"] * n, axis=-1)
    enn = np.sum(frame["xtt"] * n, axis=-1)
    denom = frame["E"] * frame["G"] - frame["F"] * frame["F"]
    return (ell * enn - emm * emm) / np.maximum(denom, 1e-30)


def height_and_normal(radius_fn, theta, polar, com, h=1e-5):
    frame = surface_derivatives(radius_fn, theta, polar, h=h)
    rel = frame["x"] - np.asarray(com, dtype=np.float64)
    height = np.sum(rel * frame["normal"], axis=-1)
    return height, frame["normal"], frame["x"]
