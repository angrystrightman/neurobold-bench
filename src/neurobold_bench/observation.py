"""Shared paired observations. All public arrays use (time,node)."""
import numpy as np


def standardize(signal):
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] < 2 or not np.isfinite(y).all():
        raise ValueError("finite (time,node) signal required")
    anchor = y[0].copy()
    shifted = y - anchor
    delta = shifted.mean(axis=0)
    centered = shifted - delta
    std = np.sqrt(np.mean(centered ** 2, axis=0))
    if np.any(std <= 0):
        raise ValueError("constant node: cannot standardize")
    z = centered / std
    if np.max(abs(z.mean(0))) >= 1e-12 or np.max(abs(z.std(0) - 1)) >= 1e-12:
        raise ValueError("standardization contract failed")
    return {"standardized": z, "mean": anchor + delta, "std": std,
            "centering_anchor": anchor, "centering_delta": delta}


def observe(clean, base, noise):
    clean, base = np.asarray(clean), np.asarray(base)
    if clean.shape != base.shape or not np.isfinite(base).all():
        raise ValueError("finite paired noise with identical shape required")
    pre = standardize(clean)
    snr = {"clean": None, "20db": 20, "10db": 10, "5db": 5}[noise]
    power = pre["std"] ** 2
    gamma = np.zeros_like(power) if snr is None else power / 10 ** (snr / 10)
    eta = base * np.sqrt(gamma)
    y = clean + eta
    empirical = np.full_like(power, np.nan) if snr is None else 10 * np.log10(power / np.mean(eta ** 2, axis=0))
    return {"signal": y, "observation_noise": eta, "Gamma_diagonal": gamma,
            "empirical_snr_db": empirical, **standardize(y)}
