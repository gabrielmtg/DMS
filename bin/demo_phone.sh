#!/usr/bin/env bash
# Teste ao vivo do classificador de celular no notebook, com webcam ou vídeo.
# Uso: bin/demo_phone.sh [índice da câmera ou vídeo, padrão 0] [opções do demo_phone.py]
# Ex.: bin/demo_phone.sh 5 --duration 20
#
# Roda no .venv-train porque é ele que tem o LiteRT em Python; na Pi o modelo roda no
# runtime em C++.
set -euo pipefail
cd "$(dirname "$0")/.."

py=.venv-train/bin/python
[[ -x $py ]] || { echo "erro: rode bin/setup_train.sh antes" >&2; exit 1; }
[[ -f models/phone_classifier.tflite ]] \
    || { echo "erro: falta models/phone_classifier.tflite; treine e exporte o modelo antes" >&2; exit 1; }
exec "$py" scripts/demo_phone.py --source "${1:-0}" "${@:2}"
