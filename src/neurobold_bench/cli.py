import argparse
import json
from pathlib import Path
import subprocess
from .config import ROOT, MODELS, METHODS, model_config, build_grid, timing
from .environment import setup, doctor, python_for, child_env
from .io import write_json
from .workflow import run, verify


def main():
    parser = argparse.ArgumentParser(description='Six BOLD generators, five strict causal methods')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('setup')
    sub.add_parser('doctor')
    for action in ['plan', 'run']:
        p = sub.add_parser(action)
        p.add_argument('--profile', choices=['smoke', 'grid'], default='smoke')
        p.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
        if action == 'run':
            p.add_argument('--out', type=Path, required=True)
            p.add_argument('--workers', type=int, choices=[1, 2], default=2)
            p.add_argument('--budget-hours', type=float, required=True, help='explicit wall budget; on resume ADDITIONAL hours')
            p.add_argument('--storage', choices=['light', 'full'], default='light')
            p.add_argument('--resume', action='store_true')
        else:
            p.add_argument('--out', type=Path)
    v = sub.add_parser('verify')
    v.add_argument('run', type=Path)
    r = sub.add_parser('report')
    r.add_argument('run', type=Path)
    r.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('read')
    r.add_argument('run', type=Path)
    r.add_argument('--condition')
    args = parser.parse_args()
    if args.command == 'setup':
        result = setup()
    elif args.command == 'doctor':
        result = doctor()
    elif args.command == 'plan':
        grid = build_grid(args.profile, args.models)
        result = {'profile': args.profile, 'parent_count': len(grid), 'observation_count': 4 * len(grid),
                  'maximum_method_fits': 4 * len(grid) * len(METHODS), 'methods': METHODS,
                  'timing': {m: timing(model_config(m)) for m in args.models}, 'parents': grid}
        if args.out:
            if args.out.exists():
                raise FileExistsError(args.out)
            write_json(args.out, result)
    elif args.command == 'run':
        result = run(args.out, profile=args.profile, models=args.models, workers=args.workers,
                     budget_hours=args.budget_hours, resume=args.resume, storage=args.storage)
        result = {k: result[k] for k in ['status', 'finalized', 'science_wall_seconds', 'termination_reason']}
    elif args.command == 'verify':
        subprocess.run([python_for('methods'), '-m', 'neurobold_bench.verification', str(args.run.resolve())],
                       cwd=ROOT, env=child_env(), check=True)
        return
    else:
        command = [python_for('methods'), '-m', 'neurobold_bench.reporting', args.command, str(args.run.resolve())]
        if args.command == 'report':
            command += ['--out', str(args.out.resolve())]
        elif args.condition:
            command += ['--condition', args.condition]
        subprocess.run(command, cwd=ROOT, env=child_env(), check=True)
        return
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get('passed') is False:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
