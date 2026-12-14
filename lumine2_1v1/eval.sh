#!/usr/bin/env bash
# Scores the base model (LumineResearch/Lumine2) and the Halo-trained model on the held-out split.
#   bash lumine2_1v1/eval.sh [SEED] [MODEL] [ROW_STRIDE]
# Decoding, the same for both models and fixed in eval.py: teacher-forced greedy argmax over the action tokens.
# Nothing is sampled, so temperature and top_p do not apply (equivalent to temperature 0), and no thinking is
# generated (Lumine2's Instant mode: thinking budget 0). The full split therefore gives the same numbers for every seed.
# ROW_STRIDE K (default 1 = the full split) scores every K-th row, picked by SEED, to cut the time by K.
# Public models and data only, no token. One GPU with 48 GB or more (both models are loaded).
set -euo pipefail
cd "$(dirname "$0")/.."
python lumine2_1v1/eval.py --data Avaterd/lumine2-1v1-halo-rows --split heldout --base LumineResearch/Lumine2 \
  --model "${2:-Avaterd/lumine2-1v1-halo}" --seed "${1:-0}" --row-stride "${3:-1}" --out "lumine2-eval-seed${1:-0}.json"
