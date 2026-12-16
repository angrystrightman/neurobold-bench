"""Command-line interface for validation, generation, replay and inspection."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .artifact import replay_generation, save_generation, verify_generation
from .author_fit import load_author_fit
from .config import AuthorFitRef, load_config
from .diagnostics import diagnose_generation
from .generator import generate_rsfmri, validate_config
from .hrf import build_hrf_prior
from .visualization import visualize_generation


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _print(value) -> None:
    print(json.dumps(_jsonable(value), sort_keys=True, allow_nan=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dccov-signalgen")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("config")
    inspect = commands.add_parser("inspect-fit")
    inspect.add_argument("--dataset", required=True, choices=["mouse", "mpi_lmbb", "hcp"])
    inspect.add_argument("--subject", required=True, type=int)
    inspect.add_argument(
        "--variant",
        default="original_fit",
        choices=["original_fit", "time_reversed_data_fit", "symmetric_fit"],
    )
    inspect.add_argument("--mat")
    generate = commands.add_parser("generate")
    generate.add_argument("config")
    generate.add_argument("--out", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("run_dir")
    replay = commands.add_parser("replay")
    replay.add_argument("run_dir")
    diagnose = commands.add_parser("diagnose")
    diagnose.add_argument("run_dir")
    diagnose.add_argument("--reference")
    visualize = commands.add_parser("visualize")
    visualize.add_argument("run_dir")
    visualize.add_argument("--out", required=True)
    prior = commands.add_parser("build-hrf-prior")
    prior.add_argument("config")
    prior.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate":
        report = validate_config(load_config(args.config))
        _print(asdict(report))
        return 0 if report.valid else 2
    if args.command == "inspect-fit":
        fit = load_author_fit(
            AuthorFitRef(dataset=args.dataset, subject_index=args.subject, variant=args.variant),
            args.mat,
        )
        _print(
            {
                "regions": fit.A.shape[0],
                "sigma2": fit.sigma2,
                "max_eigenvalue_real": float(np.max(np.linalg.eigvals(fit.A).real)),
                "stationary_covariance_residual": fit.stationary_covariance_residual,
                "dccov_residual": fit.dccov_residual,
                "entropy_residual": fit.entropy_residual,
                "source": fit.source,
                "source_sha256": fit.source_sha256,
            }
        )
        return 0
    if args.command == "generate":
        config = load_config(args.config)
        artifact = save_generation(generate_rsfmri(config), config, args.out)
        _print(asdict(artifact))
        return 0
    if args.command == "verify":
        report = verify_generation(args.run_dir)
        _print(asdict(report))
        return 0 if report.valid else 2
    if args.command == "replay":
        report = replay_generation(args.run_dir)
        _print(asdict(report))
        return 0 if report.exact else 2
    if args.command == "diagnose":
        report = diagnose_generation(args.run_dir, args.reference)
        _print(
            {
                "analysis_source": report.analysis_source,
                "region_count": report.region_count,
                "covariance_relative_error": report.covariance_relative_error,
            }
        )
        return 0
    if args.command == "visualize":
        paths = visualize_generation(args.run_dir, args.out)
        _print({"figures": paths})
        return 0
    if args.command == "build-hrf-prior":
        config = load_config(args.config)
        output = Path(args.out).resolve()
        output.mkdir(parents=True, exist_ok=False)
        prior = build_hrf_prior(sample_dt_s=config.observation.kernel_dt_s)
        np.savez_compressed(
            output / "hrf_prior.npz",
            mean=prior.mean,
            covariance=prior.covariance,
            pca_basis=prior.pca_basis,
            pca_variance=prior.pca_variance,
            sample_dt_s=np.array(prior.sample_dt_s),
            integration_dt_s=np.array(prior.integration_dt_s),
            seed=np.array(prior.seed),
            sample_count=np.array(prior.samples.shape[0]),
        )
        prior_hash = sha256((output / "hrf_prior.npz").read_bytes()).hexdigest()
        provenance = {**prior.provenance, "sha256": prior_hash}
        (output / "manifest.json").write_text(
            json.dumps(_jsonable(provenance), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        _print({"output_dir": output, "sample_count": prior.samples.shape[0]})
        return 0
    raise AssertionError("unreachable command")


if __name__ == "__main__":
    sys.exit(main())
