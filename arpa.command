#!/bin/zsh
# Doble clic para abrir el arpa de aire en Terminal. La primera vez instala lo necesario.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.12) || { echo "Falta Python 3.12. Instálalo con:  brew install python@3.12"; exit 1; }
  echo "Primera vez: instalando lo necesario (un par de minutos)..."
  "$PY" -m venv .venv || exit 1
  .venv/bin/pip install -r requirements.txt || { rm -rf .venv; echo "La instalación ha fallado."; exit 1; }
fi
exec .venv/bin/python air_harp.py "$@"
