#!/usr/bin/env bash
# One command for everything.
#   bash run_all.sh            → install, tests, accuracy-improvement study, then start the app
#   bash run_all.sh fast       → same, smaller evaluation (~15 min)
#   bash run_all.sh app        → just start the app
#   bash run_all.sh train      → (optional) also fine-tune our own QA model first
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-evaluate}"

PY=python3
for v in python3.12 python3.11 python3.10; do command -v $v >/dev/null && { PY=$v; break; }; done
[ -d .venv ] || { echo "==> Creating virtual environment with $PY"; $PY -m venv .venv; }
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false

if [ "$MODE" != "app" ]; then
  echo "==> Unit tests"; python -m pytest -q tests
  if [ "$MODE" = "train" ]; then
    echo "==> Fine-tuning our own QA model"; python train_qa.py --preset quick 2>&1 | tee logs_train_qa.txt
  fi
  EXTRA=""; [ "$MODE" = "fast" ] && EXTRA="--fast"
  echo "==> Measuring accuracy: baseline → each improvement"
  python evaluate.py $EXTRA 2>&1 | tee logs_evaluate.txt
fi
echo "==> Starting the app at http://127.0.0.1:7860"
python app.py
