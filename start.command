#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
port=8765
if [[ "${1:-}" == "--gateway" ]]; then
    port=8766
fi
url="http://127.0.0.1:$port"
if curl --noproxy '*' -fsS --max-time 2 "$url/api/info" 2>/dev/null | grep -q '"articles":609'; then
    open "$url"
    exit 0
fi
if [[ -x .venv/bin/python ]]; then
    py=.venv/bin/python
else
    echo 'Устанавливаю пакеты в .venv. Первый запуск требует интернета.'
    if command -v uv >/dev/null; then
        uv venv --python 3.11 .venv
        uv pip install --python .venv/bin/python -r requirements.txt
    elif command -v python3.11 >/dev/null; then
        python3.11 -m venv .venv
        .venv/bin/python -m pip install -r requirements.txt
    else
        echo 'Установите uv или Python 3.11 и запустите ещё раз.'
        exit 1
    fi
    py=.venv/bin/python
fi
"$py" -B src/fetch_assets.py
echo "Загружаю граф. Адрес $url. Для остановки нажмите Ctrl+C."
(
    for attempt in {1..50}; do
        if curl --noproxy '*' -fsS --max-time 1 "$url/api/info" 2>/dev/null | grep -q '"articles":609'; then
            open "$url"
            break
        fi
        sleep 1
    done
) &
exec "$py" -B src/demo.py --port "$port" "$@"
