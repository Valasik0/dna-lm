#!/usr/bin/env bash
# Vytvoří (znovu) virtuální prostředí .venv pro lokální běh na Macu a ověří ho.
# Spuštění z kořene repa:  bash scripts/setup_mac.sh
# Potřeba znovu např. po přesunu složky s repem (venv má natvrdo zapsanou cestu).
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || { echo "Chybí uv: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

echo "== Maži staré .venv a vytvářím nové (Python 3.12)"
rm -rf .venv
uv venv --python 3.12 .venv

echo "== Instaluji dnalm a závislosti"
uv pip install --python .venv/bin/python -e ".[dev]" || uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python pytest ipykernel

echo "== Kontrola"
.venv/bin/python - <<'PY'
import torch, dnalm
print("torch", torch.__version__, "| MPS (GPU Macu):", torch.backends.mps.is_available())
from dnalm.utils.colab import setup
setup(genome=False)
PY
echo
echo "Hotovo. Aktivace v novém terminálu:  source .venv/bin/activate"
echo "Ve VS Code vyber u notebooku kernel .venv."
