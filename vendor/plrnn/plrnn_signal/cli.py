"""Command-line interface for validation, generation, replay, and diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .artifacts import replay_run, save_run
from .config import load_config, validate_config
from .diagnostics import diagnose_run
from .simulation import simulate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plrnn-signal")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate a YAML config")
    validate.add_argument("config", type=Path, metavar="CONFIG")

    generate = subparsers.add_parser("generate", help="generate a signal artifact")
    generate.add_argument("config", type=Path, metavar="CONFIG")
    generate.add_argument("--out", required=True, type=Path, metavar="RUN_DIR")
    generate.add_argument("--export-mat", action="store_true")

    replay = subparsers.add_parser("replay", help="replay a saved run")
    replay.add_argument("run_dir", type=Path, metavar="RUN_DIR")

    diagnose = subparsers.add_parser("diagnose", help="diagnose a saved run")
    diagnose.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    diagnose.add_argument("--reference", type=Path, metavar="DATA")
    return parser


def _print_json(payload: object, *, stream=sys.stdout) -> None:
    print(json.dumps(payload, sort_keys=True, allow_nan=False), file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "validate":
            report = validate_config(load_config(arguments.config))
            _print_json(report.model_dump(mode="json"))
            return 0 if report.is_valid else 2
        if arguments.command == "generate":
            config = load_config(arguments.config)
            result = simulate(config)
            artifact = save_run(
                result,
                config,
                arguments.out,
                export_mat=arguments.export_mat,
            )
            _print_json(
                {
                    "run_dir": str(artifact.path),
                    "status": result.status,
                    "stop_reason": result.stop_reason,
                    "failed_step": result.failed_step,
                }
            )
            return 0 if result.status == "completed" else 1
        if arguments.command == "replay":
            report = replay_run(arguments.run_dir)
            _print_json(asdict(report))
            return 0 if report.exact else 1
        if arguments.command == "diagnose":
            report = diagnose_run(arguments.run_dir, reference=arguments.reference)
            _print_json(report.model_dump(mode="json"))
            return 0
    except FileExistsError as error:
        _print_json({"error": f"output directory already exists: {error.filename}"}, stream=sys.stderr)
        return 2
    except (FileNotFoundError, OSError, ValueError, ValidationError) as error:
        _print_json({"error": str(error)}, stream=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command {arguments.command}")


if __name__ == "__main__":
    raise SystemExit(main())
