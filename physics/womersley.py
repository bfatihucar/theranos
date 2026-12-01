"""
Womersley pulsatile flow in a straight rigid tube of the mean radius.

Convention: each harmonic varies as exp(+i w t). For a pressure gradient
G = -dp/dz, the momentum equation  rho du/dt = G + mu (u_rr + u_r / r)
gives, with Lambda = i^(3/2) alpha,
    u(r)  = G/(i w rho) * [1 - J0(Lambda r/R) / J0(Lambda)]
    Q     = G pi R^2/(i w rho) * [1 - 2 J1(Lambda) / (Lambda J0(Lambda))]
    tau_w = -mu du/dr|_R = -mu G/(i w rho) * (Lambda/R) J1(Lambda)/J0(Lambda)
"""
import numpy as np
from scipy.special import jv

I32 = np.exp(1j * 3 * np.pi / 4)  # i^(3/2)


def womersley_number(R, w, rho, mu):
    return R * np.sqrt(w * rho / mu)


def solve(Q, T, R, rho, mu, n_r=41, n_harm=25):
    """
    Velocity profile u(r, t) and wall shear stress tau_w(t) from a periodic flow Q(t).
    Returns dict with r [m], u [n_t, n_r] (m/s), tau [n_t] (Pa), alpha1 (fundamental Womersley number).
    """
    n_t = len(Q)
    t = np.linspace(0, T, n_t, endpoint=False)
    r = np.linspace(0, R, n_r)
    c = np.fft.rfft(Q) / n_t                      # Q(t) = c0 + 2 Re sum c_k e^{i w_k t}
    n_harm = min(n_harm, len(c) - 1)

    # steady (Poiseuille) part
    Q0 = c[0].real
    u = np.tile(2 * Q0 / (np.pi * R**2) * (1 - (r / R) ** 2), (n_t, 1))
    tau = np.full(n_t, 4 * mu * Q0 / (np.pi * R**3))

    for k in range(1, n_harm + 1):
        w = 2 * np.pi * k / T
        a = womersley_number(R, w, rho, mu)
        L = I32 * a
        J0L, J1L = jv(0, L), jv(1, L)
        F = 1 - 2 * J1L / (L * J0L)
        G = c[k] * 1j * w * rho / (np.pi * R**2 * F)
        pref = G / (1j * w * rho)
        u_k = pref * (1 - jv(0, L * r / R) / J0L)
        tau_k = -mu * pref * (L / R) * J1L / J0L
        phase = np.exp(1j * w * t)
        u += 2 * np.real(np.outer(phase, u_k))
        tau += 2 * np.real(tau_k * phase)

    alpha1 = womersley_number(R, 2 * np.pi / T, rho, mu)
    return {"t": t, "r": r, "u": u, "tau": tau, "alpha1": alpha1}


def oscillatory_profile(G0, w, R, rho, mu, r, t):
    """Analytic u(r,t) for G(t) = G0 cos(w t) — used for verification."""
    L = I32 * womersley_number(R, w, rho, mu)
    u_hat = G0 / (1j * w * rho) * (1 - jv(0, L * r / R) / jv(0, L))
    return np.real(u_hat * np.exp(1j * w * t))
