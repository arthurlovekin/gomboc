import numpy as np


def f_map(phi, c):
    phi = np.asarray(phi, dtype=np.float64)
    expo = np.exp(phi / (np.pi * c) + 1.0 / (2.0 * c))
    return np.pi * ((expo - 1.0) / (np.exp(1.0 / c) - 1.0) - 0.5)


def delta_r(theta, phi, c):
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    out = np.empty(np.broadcast(theta, phi).shape, dtype=np.float64)
    theta_b, phi_b = np.broadcast_arrays(theta, phi)
    pole_n = np.isclose(phi_b, 0.5 * np.pi)
    pole_s = np.isclose(phi_b, -0.5 * np.pi)
    mid = ~(pole_n | pole_s)
    out[pole_n] = 1.0
    out[pole_s] = -1.0
    if np.any(mid):
        fp = f_map(phi_b[mid], c)
        fm = f_map(-phi_b[mid], c)
        f1 = np.sin(fp)
        f2 = -np.sin(fm)
        tan2 = np.tan(theta_b[mid]) ** 2
        a = 1.0 / (1.0 + tan2 * (np.cos(fp) ** 2) / (np.cos(fm) ** 2))
        out[mid] = a * f1 + (1.0 - a) * f2
    return out


def radius(theta, phi, c, d):
    return 1.0 + d * delta_r(theta, phi, c)


def singular_points_are_poles_only(c, d, n_polar=64, n_azimuth=128) -> bool:
    phi = np.linspace(-0.5 * np.pi + 1e-3, 0.5 * np.pi - 1e-3, n_polar, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False, dtype=np.float64)
    tt, pp = np.meshgrid(theta, phi)
    dphi = 1e-5
    dth = 1e-5
    r = radius(tt, pp, c, d)
    r_p = radius(tt, pp + dphi, c, d)
    r_m = radius(tt, pp - dphi, c, d)
    r_tp = radius(tt + dth, pp, c, d)
    r_tm = radius(tt - dth, pp, c, d)
    grad = np.hypot((r_p - r_m) / (2 * dphi), (r_tp - r_tm) / (2 * dth))
    return bool(np.all(grad > 1e-8 * d))
