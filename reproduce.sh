#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src
python -B src/fetch_assets.py
python -B src/experiment.py
python -B src/learning.py --final
python -B src/evaluate.py
python -B src/fact_eval.py
python -B src/novelty.py
python -B report/make_tables.py
