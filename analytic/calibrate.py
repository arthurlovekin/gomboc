"""Center-of-mass calibration for the 2006 two-parameter family."""

from __future__ import annotations

import numpy as np

from analytic.bodies import varkonyi_domokos_radius
from analytic.mass import mass_properties


def vd_com_z(c, d, n_polar=64, n_azimuth=128):
    props = mass_properties(
        lambda theta, polar: varkonyi_domokos_radius(theta, polar, c, d),
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    return float(props["com"][2]), props


def calibrate_vd_c(d, c_lo=0.18, c_hi=0.40, tol=1e-12, max_iter=40):
    z_lo, _ = vd_com_z(c_lo, d)
    z_hi, _ = vd_com_z(c_hi, d)
    if z_lo == 0.0:
        return c_lo
    if z_hi == 0.0:
        return c_hi
    if z_lo * z_hi > 0.0:
        raise RuntimeError(f"COM_z does not change sign on [{c_lo}, {c_hi}] at d={d}: {z_lo}, {z_hi}")
    for _ in range(max_iter):
        mid = 0.5 * (c_lo + c_hi)
        z_mid, _ = vd_com_z(mid, d)
        if abs(z_mid) <= tol or abs(c_hi - c_lo) <= 1e-12:
            return mid
        if z_lo * z_mid <= 0.0:
            c_hi = mid
            z_hi = z_mid
        else:
            c_lo = mid
            z_lo = z_mid
    return 0.5 * (c_lo + c_hi)
