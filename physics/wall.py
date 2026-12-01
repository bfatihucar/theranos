"""
Vessel wall: ECM composition -> nonlinear wall mechanics -> geometry and stiffness at mean pressure.

Constitutive model (circumferential Cauchy stress vs stretch lam = R / R_unloaded):
    sigma(lam) = r_el k_el (lam-1) + r_bm-type k_i (lam-1) + r_col k_c (lam - lam_r)^2   [lam > lam_r]
    (collagen fibers are crimped and only carry load once stretched past the recruitment stretch lam_r)
Equilibrium (Laplace, incompressible thin wall, h = h0/lam, R = lam R0):
    sigma(lam) = P R / h = P lam^2 R0 / h0
Incremental modulus at the operating point:
    E_inc = lam * d sigma / d lam

The constants k_* are calibrated so that a cohort-average wall at the target mean pressure
has the target radius, thickness, stretch, incremental modulus, and load shares.
Why nonlinear: losing elastin makes the wall stretch further and recruit stiff collagen,
so the artery gets STIFFER (as in ageing) — a linear mixing rule would wrongly predict softer.
Why recruitment rather than exponential collagen: with an exponential law the tangent stiffness
depends only on stress, so adding collagen would not stiffen the wall at a fixed pressure.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .params import LOAD_SHARE, ECM_COMPONENTS, VESSEL, BLOOD, HEMO, MMHG, v

LINEAR = ["elastin", "collagen_IV", "laminin", "collagen_VI"]


def ecm_ratios(scores: dict, cohort_mean: dict) -> dict:
    """Convert raw ssGSEA-type scores to enrichment ratios vs the cohort average."""
    return {k: scores[k] / cohort_mean[k] for k in ECM_COMPONENTS}


@lru_cache(maxsize=1)
def calibrate():
    """Derive constitutive constants from the healthy-wall targets in params.py."""
    R, h = v(VESSEL, "radius"), v(VESSEL, "thickness")
    E0, lam0 = v(VESSEL, "E0"), v(VESSEL, "stretch0")
    P = v(HEMO, "P_mean_target") * MMHG
    sigma = P * R / h
    s = {k: LOAD_SHARE[k]["value"] for k in LOAD_SHARE}
    x = lam0 - 1

    k_lin = {k: s[k] * sigma / x for k in LINEAR}
    # collagen: k_c (lam0-lam_r)^2 = s_col sigma ;  lam0 * [sum k_lin + 2 k_c (lam0-lam_r)] = E0
    target_slope = E0 / lam0 - sum(k_lin.values())
    sc = s["fibrillar_collagen"] * sigma
    d = 2 * sc / target_slope          # lam0 - lam_r
    if not (0 < d < x):
        raise ValueError("Calibration targets give a recruitment stretch outside (1, stretch0)")
    return {"k_lin": k_lin, "k_c": sc / d**2, "lam_r": lam0 - d, "R0": R / lam0, "h0": h * lam0}


def stress_parts(lam, r: dict):
    c = calibrate()
    parts = {k: r.get(k, 1.0) * c["k_lin"][k] * (lam - 1) for k in LINEAR}
    parts["fibrillar_collagen"] = r.get("fibrillar_collagen", 1.0) * c["k_c"] * max(lam - c["lam_r"], 0.0) ** 2
    return parts


def stress_slope(lam, r: dict):
    c = calibrate()
    lin = sum(r.get(k, 1.0) * c["k_lin"][k] for k in LINEAR)
    col = r.get("fibrillar_collagen", 1.0) * c["k_c"] * 2 * max(lam - c["lam_r"], 0.0)
    return lin + col


def wall_state(ratios: dict, elastin_ratio: float = 1.0, P_mean=None) -> dict:
    """Solve equilibrium at mean pressure; return stretch, geometry, E_inc, load shares."""
    c = calibrate()
    P = v(HEMO, "P_mean_target") * MMHG if P_mean is None else P_mean
    r = dict(ratios)
    r["elastin"] = elastin_ratio

    g = lambda lam: sum(stress_parts(lam, r).values()) - P * lam**2 * c["R0"] / c["h0"]
    lam = brentq(g, 1.0 + 1e-9, 4.0)
    parts = stress_parts(lam, r)
    total = sum(parts.values())
    return {
        "stretch": lam,
        "radius": lam * c["R0"],
        "thickness": c["h0"] / lam,
        "E": lam * stress_slope(lam, r),
        "load_share": {k: p / total for k, p in parts.items()},
    }


def area_compliance(E, R, h):
    """Thin-walled tube: dA/dP = 2*pi*R^3 / (E h)   [m^2/Pa]"""
    return 2 * np.pi * R**3 / (E * h)


def wave_speed(E, R, h, rho=None):
    """Moens-Korteweg pulse wave velocity c = sqrt(E h / (rho D))   [m/s]"""
    rho = v(BLOOD, "rho") if rho is None else rho
    return np.sqrt(E * h / (rho * 2 * R))


def characteristic_impedance(E, R, h, rho=None):
    """Zc = rho c / A   [Pa*s/m^3]"""
    rho = v(BLOOD, "rho") if rho is None else rho
    return rho * wave_speed(E, R, h, rho) / (np.pi * R**2)


def radius_waveform(P, P_mean, E, R, h):
    """Linearised Laplace law about the operating point: R(t) = R_m + (P - P_mean) R_m^2 / (E h)."""
    return R + (P - P_mean) * R**2 / (E * h)
