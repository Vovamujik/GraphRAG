#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12
    uv pip install -r requirements.txt
fi
.venv/bin/python src/fetch_assets.py
.venv/bin/python src/benchmark_bonsai.py
if ! .venv/bin/python -c 'import reportlab, pypdf, matplotlib' 2>/dev/null; then
    uv pip install -r requirements-report.txt
fi
.venv/bin/python report/combined.py
echo "Готово. Откройте multihop-search-full.pdf."
