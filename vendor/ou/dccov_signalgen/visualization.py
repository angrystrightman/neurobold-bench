"""Deterministic headless visual summaries for generated runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from .artifact import load_generation


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def visualize_generation(run_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Create waveforms, FC, model-flow and node-irreversibility PNGs."""
    result = load_generation(run_dir)
    truth = result["ground_truth"]
    observed = np.asarray(result["observed_signal"])
    noiseless = np.asarray(truth["bold_noiseless"])
    latent = np.asarray(truth["latent_state"])
    time_bold = np.asarray(truth["time_bold_s"])
    time_internal = np.asarray(truth["time_internal_s"])
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    shown = min(6, observed.shape[2])

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False)
    axes[0].plot(time_internal, latent[0, :, :shown])
    axes[0].set(title="Latent neural state", ylabel="a.u.")
    axes[1].plot(time_bold, noiseless[0, :, :shown])
    axes[1].set(title="Noiseless region-specific FIR BOLD", ylabel="% BOLD")
    axes[2].plot(time_bold, observed[0, :, :shown])
    axes[2].set(title="Observed BOLD", xlabel="Time (s)", ylabel="% BOLD")
    paths.append(_save(fig, directory / "timeseries.png"))

    bold_flat = observed.reshape(-1, observed.shape[-1])
    fc = np.nan_to_num(np.atleast_2d(np.corrcoef(bold_flat, rowvar=False)))
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(fc, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(title="Observed BOLD functional connectivity", xlabel="Region", ylabel="Region")
    fig.colorbar(image, ax=ax, label="Pearson r")
    paths.append(_save(fig, directory / "bold_fc.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, matrix, title in zip(
        axes, [truth["A"], truth["dccov"]], ["A (s⁻¹)", "dC-Cov S"]
    ):
        bound = max(float(np.max(np.abs(matrix))), 1e-15)
        image = ax.imshow(matrix, vmin=-bound, vmax=bound, cmap="coolwarm")
        ax.set(title=title, xlabel="Source", ylabel="Target")
        fig.colorbar(image, ax=ax)
    paths.append(_save(fig, directory / "dynamics_matrices.png"))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(np.arange(observed.shape[2]), truth["node_irreversibility"])
    ax.set(title="Model-level node irreversibility", xlabel="Region", ylabel="Σⱼ |Sᵢⱼ|")
    paths.append(_save(fig, directory / "node_irreversibility.png"))
    return paths


def visualize_comparison(
    general_run_dir: str | Path,
    reversible_run_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Compare observed PSD and ACF for general and reversible model runs."""
    general = load_generation(general_run_dir)
    reversible = load_generation(reversible_run_dir)
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for result, label in ((general, "general"), (reversible, "reversible")):
        signal = np.asarray(result["observed_signal"], dtype=np.float64)
        tr_s = float(result["generation_config"]["simulation"]["tr_s"])
        frequency, power = welch(
            signal,
            fs=1.0 / tr_s,
            axis=1,
            nperseg=min(256, signal.shape[1]),
        )
        axes[0].plot(frequency, np.mean(power, axis=(0, 2)), label=label)
        max_lag = min(100, signal.shape[1] - 1)
        acf = []
        for trial in signal:
            centered = trial - np.mean(trial, axis=0)
            denominator = np.sum(centered**2, axis=0)
            acf.append(
                [
                    np.mean(
                        np.divide(
                            np.sum(centered[: signal.shape[1] - lag] * centered[lag:], axis=0),
                            denominator,
                            out=np.zeros_like(denominator),
                            where=denominator > 0,
                        )
                    )
                    for lag in range(max_lag + 1)
                ]
            )
        axes[1].plot(np.arange(max_lag + 1) * tr_s, np.mean(acf, axis=0), label=label)
    axes[0].set(title="Mean observed BOLD PSD", xlabel="Frequency (Hz)", ylabel="Power")
    axes[1].set(title="Mean observed BOLD ACF", xlabel="Lag (s)", ylabel="Correlation")
    for ax in axes:
        ax.legend()
    return _save(fig, directory / "original_vs_reversible_psd_acf.png")
