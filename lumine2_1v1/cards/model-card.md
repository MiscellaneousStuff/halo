---
license: apache-2.0
base_model: Avaterd/lumine2-1v1-runT-merged
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- halo
- white-circle-halo-competition
- game-agent
- league-of-legends
datasets:
- Avaterd/lumine2-1v1-halo-rows
---

# Lumine2 1v1 mid lane (Halo)

Made for the **White Circle Halo Competition** (track ft-hf). Trained with [Halo](https://github.com/whitecircle/halo)
(whitehalo 1.3.0) on top of [Avaterd/lumine2-1v1-runT-merged](https://huggingface.co/Avaterd/lumine2-1v1-runT-merged), which we
trained with our own trainer from [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) (Apache-2.0).
Writeup: https://huggingface.co/spaces/Avaterd/lumine2-1v1-halo-writeup

[LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) (Qwen3.5-9B VL) post-trained to play Ezreal in
a 1v1 mid lane against an enemy Ezreal in League of Legends. Each 200 ms it reads a 1280x720 frame and writes
Lumine2's action text: a relative mouse move, mouse buttons and keys.

## What is in this repo now

Training is still running. For now the repo holds an interim LoRA adapter, saved at step 400 of 800, in
`interim-adapter-step400/` (PEFT format, 321 MB). It applies to Avaterd/lumine2-1v1-runT-merged. The final model
(step 800, merged into the base as a full model) replaces it when the run ends. Its result numbers are pending.

## Training

Two parts:

1. [Avaterd/lumine2-1v1-runT-merged](https://huggingface.co/Avaterd/lumine2-1v1-runT-merged): Lumine2 with two LoRA stages
   merged in, trained with our own trainer and not with Halo: 4,000 steps on 4,282 rows of 16 steps from 20 recorded
   sessions, then 1,000 steps that add short written thoughts.
2. The Halo stage: Halo 1.3.0 VLM SFT on that model, a new LoRA (r 64, alpha 64) on every language-model linear,
   vision tower and merger frozen, loss on the action turns only. AdamW, lr 1e-4 constant, no weight decay, grad clip
   1.0, batch 1 row, 800 steps, seed 0, on split `trainAQ` of
   [Avaterd/lumine2-1v1-halo-rows](https://huggingface.co/datasets/Avaterd/lumine2-1v1-halo-rows) (the action rows
   with corrected Q-skillshot labels). Merged with Halo's `merge-peft-adapters`.

Config and scripts: `lumine2_1v1/halo/stage.yaml`, `train_halo.sh` in https://github.com/MiscellaneousStuff/halo (branch `work`).
Hardware: one Lambda GH200 (one H100-class 96 GB GPU, arm64). The Halo image is x86_64, so Halo's
`scripts/training/sft.py` ran directly on the host.

## Evaluation

Teacher-forced on held-out sessions s030 and s031 (517 rows, 8,272 steps), never trained on.

| model | token acc | Q aim median px | Q within 50 px | exact steps | exact, still steps | exact, moving steps |
|---|---|---|---|---|---|---|
| LumineResearch/Lumine2 (base) | 69.53% | 179 | 20% | 0.9% | 4.9% | 0.0% |
| Avaterd/lumine2-1v1-runT-merged (start of the Halo stage, trained without Halo) | 82.28% | 90 | 36% | 11.4% | 58.7% | 0.6% |
| this model (final, step 800) | pending | pending | pending | pending | pending | pending |

Reproduce: `bash lumine2_1v1/eval.sh 0`

## Use

Load it as Lumine2 is loaded and prompt it the same way: its Instant-mode system prompt, then one user turn per
frame. The dataset rows show the exact format.

The final model, with transformers: `AutoModelForImageTextToText.from_pretrained("Avaterd/lumine2-1v1-halo",
dtype=torch.bfloat16)` and `AutoProcessor` from the same repo. The interim adapter: load
Avaterd/lumine2-1v1-runT-merged the same way, then
`PeftModel.from_pretrained(model, "Avaterd/lumine2-1v1-halo", subfolder="interim-adapter-step400")`. Lumine2's multi-token-prediction head (`mtp.*`, not trained here) is in
`model-extra-lumine.safetensors`, copied unchanged from the base. Serving with vLLM is not tested.

## Limits

It imitates one scripted policy in one matchup at a fixed level 6. It was scored on next-action accuracy, not on live
games. League of Legends is a trademark of Riot Games; this model is not endorsed by Riot Games.

## License

Apache-2.0, as its base model Lumine2.
