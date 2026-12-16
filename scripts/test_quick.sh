#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for test in test_config.py test_sources.py test_observation_io.py test_workflow.py test_reporting.py test_verification.py; do
  environments/methods/.venv/bin/python -m unittest discover -s tests -p "$test"
done
environments/methods/.venv/bin/python -m unittest discover -s tests -p test_methods.py
environments/plrnn/.venv/bin/python -m unittest discover -s tests -p test_plrnn_config.py
environments/tvb/.venv/bin/python -m unittest discover -s tests -p test_adapters.py
environments/tvb/.venv/bin/python -m unittest discover -s tests -p test_storage.py
