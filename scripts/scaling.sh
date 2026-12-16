#!/usr/bin/env bash
# Three sizes, one token budget. Same data, same schedule, same seed, so the
# only thing that changes is the model.
set -e
BUDGET=${1:-10000000}
python3 scripts/train.py --out runs/medium --n-layer 6 --n-head 6 --n-embd 192 \
  --max-tokens "$BUDGET" --batch-size 32 --threads 2 --eval-every 150 --log-every 50
python3 scripts/train.py --out runs/small --n-layer 4 --n-head 4 --n-embd 128 \
  --max-tokens "$BUDGET" --batch-size 32 --threads 2 --eval-every 150 --log-every 50
python3 scripts/train.py --out runs/large --n-layer 8 --n-head 8 --n-embd 256 \
  --max-tokens "$BUDGET" --batch-size 32 --threads 2 --eval-every 150 --log-every 50
