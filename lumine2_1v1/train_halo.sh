#!/usr/bin/env bash
# The Halo stage: 800 LoRA SFT steps on trainAQ on top of Avaterd/lumine2-1v1-runT-merged, then the merge.
# Run from the root of the checkout on an x86_64 host with whitehalo 1.3.0 and one GPU:
#   bash lumine2_1v1/train_halo.sh
# Public models and data only, no token, no logging service. The last step needs huggingface_hub in `python`
# (it is in the Halo image: run this script inside `whitehalo shell`, where whitehalo calls Halo directly).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=checkpoints/lumine2-1v1-halo; MERGED=checkpoints/lumine2-1v1-halo-merged
whitehalo launch sft lumine2_1v1/halo/stage.yaml -n 1 -- --report_to=none
LAST=$(ls -d "$OUT"/checkpoint-* | sort -V | tail -1)
whitehalo run merge-peft-adapters -- --adapter_dir "$LAST" --output_dir "$MERGED"
# Lumine2 keeps its multi-token-prediction head (15 mtp.* tensors, untouched by training) in a file of its own,
# model-extra-lumine.safetensors, which the merge does not carry over: copy it from the base and list it in the index.
python - "$MERGED" <<'PY'
import json, shutil, sys
from huggingface_hub import hf_hub_download
out, base, extra = sys.argv[1], "Avaterd/lumine2-1v1-runT-merged", "model-extra-lumine.safetensors"
shutil.copy(hf_hub_download(base, extra), f"{out}/{extra}")
b = json.load(open(hf_hub_download(base, "model.safetensors.index.json"))); p = f"{out}/model.safetensors.index.json"
m = json.load(open(p)); m["weight_map"].update({k: v for k, v in b["weight_map"].items() if v == extra})
json.dump(m, open(p, "w"), indent=2)
PY
echo "adapter: $LAST   merged model: $MERGED"
