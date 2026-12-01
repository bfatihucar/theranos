"""Full chain: ECM ratios -> wall -> Windkessel pressure -> distension -> Womersley flow/WSS."""
import numpy as np

from . import wall, windkessel, womersley
from .params import VESSEL, BLOOD, HEMO, MMHG, DYN_CM2, ECM_COMPONENTS, v

BASELINE = {k: 1.0 for k in ECM_COMPONENTS}


def run(ratios: dict, elastin_ratio=1.0, heart_rate=None, Q_mean=None):
    rho, mu = v(BLOOD, "rho"), v(BLOOD, "mu")
    Qm = v(HEMO, "Q_mean") if Q_mean is None else Q_mean

    ws = wall.wall_state(ratios, elastin_ratio)
    E, R, h = ws["E"], ws["radius"], ws["thickness"]
    c = wall.wave_speed(E, R, h, rho)
    Zc = wall.characteristic_impedance(E, R, h, rho)

    # Downstream bed: resistance fixed by the healthy artery; compliance scales with the
    # same stiffening (assumption: the ECM change is shared across the arterial tree).
    E0, R0, h0 = v(VESSEL, "E0"), v(VESSEL, "radius"), v(VESSEL, "thickness")
    Zc0 = wall.characteristic_impedance(E0, R0, h0, rho)
    Rb, Cb = windkessel.bed_parameters(Zc0, E, E0, Qm)

    t, Q, T = windkessel.inflow_waveform(heart_rate=heart_rate, Q_mean=Qm)
    P = windkessel.rcr_pressure(Q, T, Zc, Rb, Cb)
    Rt = wall.radius_waveform(P, P.mean(), E, R, h)
    flow = womersley.solve(Q, T, R, rho, mu)

    return {
        "E": E, "E0": E0, "stretch": ws["stretch"], "radius": R, "thickness": h,
        "load_share": ws["load_share"],
        "pwv": c, "Zc": Zc, "R_bed": Rb, "C_bed": Cb,
        "t": t, "T": T, "Q": Q, "P": P, "radius_t": Rt,
        "r": flow["r"], "u": flow["u"], "tau": flow["tau"], "alpha": flow["alpha1"],
        # summary metrics in display units
        "P_sys": P.max() / MMHG, "P_dia": P.min() / MMHG, "P_mean": P.mean() / MMHG,
        "pulse_pressure": (P.max() - P.min()) / MMHG,
        "cyclic_strain_pct": 100 * (Rt.max() - Rt.min()) / Rt.min(),
        "wss_mean_dyn": flow["tau"].mean() / DYN_CM2,
        "wss_peak_dyn": flow["tau"].max() / DYN_CM2,
        "osi": 0.5 * (1 - abs(flow["tau"].mean()) / np.abs(flow["tau"]).mean()),
    }
