"""
Independent checks of the analytic solvers.

1. Poiseuille limit: steady flow -> parabolic profile, tau = 4 mu Q / (pi R^3).
2. Womersley vs a finite-difference solution of the unsteady Stokes equation
   rho u_t = G0 cos(w t) + mu (u_rr + u_r / r), u(R)=0, u_r(0)=0  (Crank-Nicolson).
3. Windkessel: cycle-mean pressure = Q_mean * (Zc + R).
4. Moens-Korteweg consistency: c^2 = A / (rho dA/dP).
"""
import numpy as np

from . import womersley, windkessel, wall


def fd_oscillatory(G0, w, R, rho, mu, n_r=201, steps_per_period=2000, periods=8):
    """Crank-Nicolson FD solution; returns r, t (last period), u[t, r]."""
    r = np.linspace(0, R, n_r)
    dr = r[1] - r[0]
    T = 2 * np.pi / w
    dt = T / steps_per_period
    nu = mu / rho

    # Laplacian operator in cylindrical coords (L'Hopital at r=0: u_rr + u_r/r -> 2 u_rr)
    n = n_r
    A = np.zeros((n, n))
    A[0, 0], A[0, 1] = -4 / dr**2, 4 / dr**2
    for i in range(1, n - 1):
        A[i, i - 1] = 1 / dr**2 - 1 / (2 * r[i] * dr)
        A[i, i] = -2 / dr**2
        A[i, i + 1] = 1 / dr**2 + 1 / (2 * r[i] * dr)
    A *= nu
    I = np.eye(n)
    M_lhs = I - 0.5 * dt * A
    M_rhs = I + 0.5 * dt * A
    M_lhs[-1, :], M_lhs[-1, -1] = 0, 1  # no-slip
    M_rhs[-1, :] = 0
    lhs_inv = np.linalg.inv(M_lhs)

    u = np.zeros(n)
    out_t, out_u = [], []
    total = steps_per_period * periods
    for s in range(total):
        tn = s * dt
        g = 0.5 * dt * (G0 * np.cos(w * tn) + G0 * np.cos(w * (tn + dt))) / rho
        b = M_rhs @ u + g
        b[-1] = 0
        u = lhs_inv @ b
        if s >= total - steps_per_period:
            out_t.append(tn + dt)
            out_u.append(u.copy())
    return r, np.array(out_t), np.array(out_u)


def check_womersley(R=2e-3, rho=1060, mu=3.5e-3, hr=72, harmonic=1, G0=1000.0):
    w = 2 * np.pi * harmonic * hr / 60
    r, t, u_fd = fd_oscillatory(G0, w, R, rho, mu)
    u_an = np.array([womersley.oscillatory_profile(G0, w, R, rho, mu, r, ti) for ti in t])
    err = np.abs(u_fd - u_an).max() / np.abs(u_an).max()
    alpha = womersley.womersley_number(R, w, rho, mu)
    return {"alpha": alpha, "max_rel_error": err, "r": r, "t": t, "u_fd": u_fd, "u_an": u_an}


def check_poiseuille(R=2e-3, rho=1060, mu=3.5e-3, Q=2e-6):
    T = 1.0
    sol = womersley.solve(np.full(64, Q), T, R, rho, mu)
    u_exact = 2 * Q / (np.pi * R**2) * (1 - (sol["r"] / R) ** 2)
    tau_exact = 4 * mu * Q / (np.pi * R**3)
    return {
        "profile_rel_error": np.abs(sol["u"][0] - u_exact).max() / u_exact.max(),
        "tau_rel_error": abs(sol["tau"][0] - tau_exact) / tau_exact,
    }


def check_windkessel(Zc=1e7, R=1e10, C=1e-10):
    t, Q, T = windkessel.inflow_waveform()
    P = windkessel.rcr_pressure(Q, T, Zc, R, C)
    expected = Q.mean() * (Zc + R)
    return {"mean_rel_error": abs(P.mean() - expected) / expected}


def check_moens_korteweg(E=0.8e6, R=2e-3, h=0.3e-3, rho=1060):
    c = wall.wave_speed(E, R, h, rho)
    c_from_compliance = np.sqrt(np.pi * R**2 / (rho * wall.area_compliance(E, R, h)))
    return {"rel_error": abs(c - c_from_compliance) / c}
