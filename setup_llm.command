#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --only-binary llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal llama-cpp-python==0.3.38
mkdir -p .cache
hash=74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db
if ! echo "$hash  .cache/qwen.gguf" | shasum -a 256 -c - 2>/dev/null; then
    curl -fL --retry 3 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf -o .cache/qwen.part
    echo "$hash  .cache/qwen.part" | shasum -a 256 -c -
    mv .cache/qwen.part .cache/qwen.gguf
fi
.venv/bin/python src/fetch_assets.py
echo "Готово. Запустите start.command."
