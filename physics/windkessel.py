"""Inflow waveform and 3-element (RCR) Windkessel pressure, solved exactly in frequency space."""
import numpy as np

from .params import HEMO, MMHG, v


def inflow_waveform(n=512, heart_rate=None, Q_mean=None, peak_to_mean=None, systole_frac=None):
    """
    Periodic flow into the artery: half-sine systole on a constant diastolic floor.
    Scaled so the cycle mean is Q_mean and the peak is peak_to_mean * Q_mean.
    Returns (t [s], Q [m^3/s], T [s]).
    """
    hr = v(HEMO, "heart_rate") if heart_rate is None else heart_rate
    Qm = v(HEMO, "Q_mean") if Q_mean is None else Q_mean
    k = v(HEMO, "peak_to_mean") if peak_to_mean is None else peak_to_mean
    fs = v(HEMO, "systole_frac") if systole_frac is None else systole_frac

    T = 60.0 / hr
    t = np.linspace(0, T, n, endpoint=False)
    shape = np.where(t < fs * T, np.sin(np.pi * t / (fs * T)), 0.0)  # mean of shape = 2 fs / pi
    # Q = a + b*shape;  mean: a + b*2fs/pi = Qm ;  peak: a + b = k Qm
    m = 2 * fs / np.pi
    b = Qm * (k - 1) / (1 - m)
    a = k * Qm - b
    return t, a + b * shape, T


def rcr_pressure(Q, T, Zc, R, C):
    """
    Periodic steady-state pressure of an RCR Windkessel driven by flow Q(t).
    Z(w) = Zc + R / (1 + i w R C).  Exact for each Fourier harmonic.
    """
    n = len(Q)
    Qh = np.fft.rfft(Q)
    w = 2 * np.pi * np.arange(len(Qh)) / T
    Z = Zc + R / (1 + 1j * w * R * C)
    return np.fft.irfft(Qh * Z, n)


def bed_parameters(Zc, E, E0, Q_mean=None):
    """
    Downstream bed: R set so mean pressure hits the target at baseline;
    compliance scales as 1/E (the same ECM change is assumed throughout the tree).
    """
    Qm = v(HEMO, "Q_mean") if Q_mean is None else Q_mean
    P_mean = v(HEMO, "P_mean_target") * MMHG
    R = P_mean / Qm - Zc
    C0 = v(HEMO, "tau_RC") / R
    return R, C0 * E0 / E
