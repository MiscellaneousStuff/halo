# Submission

## Track

- Track: ft-hf
- Model: LumineResearch/Lumine2
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @MiscellaneousStuff
- Branch of the public fork that holds the final code: work

## What changed and why

Lumine2 is an open game-playing VLM (Qwen3.5-9B) that reads the screen at 5 Hz and writes mouse and keyboard actions.
Out of the box it barely plays League of Legends 1v1 mid lane. We recorded 1v1 Ezreal vs Ezreal mid-lane play through
the real game client, labelled each 200 ms step with the actions of a scripted lane policy in Lumine2's own action
format, and post-trained Lumine2 on it. The submitted model was trained in two parts. First, before this branch and
without Halo, two LoRA stages with our own trainer, merged into Lumine2 (Avaterd/lumine2-1v1-runT-merged): 4,000 steps on
action rows from 20 sessions, then 1,000 steps that add short written thoughts. Second, the Halo stage: Halo 1.3.0 VLM
SFT, a new rank-64 LoRA on the language model (vision frozen, loss on the action turns), 800 steps on the action rows
with corrected Q-skillshot labels (`lumine2_1v1/halo/stage.yaml`), merged with Halo's merge tool. No Halo code changed;
the project adds the dataset converter, the config and an offline eval under `lumine2_1v1/`.

## Result

Teacher-forced greedy argmax, 1x GH200 (one H100-class 96 GB GPU), bf16, seed 0, on held-out sessions s030 and s031
(517 rows, 8,272 steps), never trained on. Headline: action-token accuracy. Q aim is the median distance between the
predicted and the labelled skillshot target. The full split is deterministic, so every seed gives the same numbers.

| model | trained with | token accuracy [95% CI] | Q aim median [95% CI] |
|---|---|---|---|
| LumineResearch/Lumine2 (baseline) | - | 69.53% [69.17, 69.67] | 179 px [133, 223] |
| Avaterd/lumine2-1v1-runT-merged (start of the Halo stage) | our own trainer | 82.28% [82.02, 82.53] | 90 px [73, 112] |
| Avaterd/lumine2-1v1-halo (ours) | + Halo 1.3.0, 800 steps | 83.10% [82.84, 83.37] | 73 px [59, 92] |

The baseline in the manifest is the original Lumine2. The second row is not a Halo result: it shows what the Halo
stage started from, so the Halo stage's own gain is the third row against the second.

Uncertainty: the eval is deterministic, so the intervals are 95% row-bootstrap intervals (2,000 resamples of the 517
rows, `lumine2_1v1/boot_ci.py`). Two caveats. The Q aim intervals of the last two rows overlap, so the Q aim gain
from the Halo stage is not certain. The held-out split is only 2 game sessions, so these intervals are narrower than
the real uncertainty.

How often measured: our model 3 full runs (seeds 0, 1, 2), bit-identical; seeds 1 and 2 used the public model and data
from the Hub. The baseline gave the same number in every run. Run T merged: 3 full runs, identical.

Independent rerun: `bash lumine2_1v1/eval.sh 0` from a clean clone of the public fork with no token, on one x86_64 H100
(torch 2.11, transformers 5.24.1), gave 83.12% and 71 px for our model and 69.56% and 178 px for the baseline, in 20
minutes. That is a small cross-hardware difference from the GH200 numbers above (83.10%, 73 px; 69.53%, 179 px).

Live play, for illustration only: one 5-minute game each against the same scripted opponent bot, on our game server.
One game per model is an anecdote, not a measurement, and judges cannot rerun it.

| one 5-minute game | LumineResearch/Lumine2 | runT-merged | ours (Halo, step 800) |
|---|---|---|---|
| kills / deaths | 0 / 25 | 8 / 12 | 16 / 6 |
| last hits on minions | 4 | 30 | 26 |
| Q casts / Q hits on the enemy champion | 13 / 5 | 56 / 4 | 63 / 14 |

## How to reproduce

```bash
bash lumine2_1v1/eval.sh 0
```

Both commands run from this commit: they use `lumine2_1v1/eval.sh` and `eval.py`, which the base commit does not have.
One GPU with 48 GB or more (base and trained model are both loaded). It downloads the public models and the held-out
split and scores both in one run. The argument is the seed.

Decoding, the same for base and ours and fixed in `eval.py`: teacher-forced greedy argmax over the action tokens.
Nothing is sampled, so temperature and top_p do not apply (equivalent to temperature 0), and no thinking is generated
(Lumine2's Instant-mode prompt, thinking budget 0). The full split gives the same numbers for every seed.

Time: about 17 minutes per run (base + ours, full held-out split, one seed) on one GH200 (one H100-class 96 GB GPU),
so about 51 minutes for 3 seeds, under the 2-hour limit. The final run took 34.5 minutes because a second eval shared the GPU. If time is short,
`bash lumine2_1v1/eval.sh SEED MODEL K` scores every K-th row (picked by the seed) and takes 1/K of the time. The eval
runs on transformers, not on vLLM.

Loading and serving the model: `AutoModelForImageTextToText.from_pretrained("Avaterd/lumine2-1v1-halo",
dtype=torch.bfloat16)` with `AutoProcessor` from the same repo (architecture Qwen3_5ForConditionalGeneration), prompted
as `eval.py` does: Lumine2's system prompt, then one user turn per frame. Lumine2 keeps its multi-token-prediction head
(15 `mtp.*` tensors, not trained here) in a separate file, `model-extra-lumine.safetensors`; Halo's merge does not
carry it over, so we copy it from the base into the merged model and list it in the weight index (`train_halo.sh` does
this). We have not tested serving the model with vLLM and do not claim it works there.

Training: `whitehalo launch sft lumine2_1v1/halo/stage.yaml -n 1 -- --report_to=none` (about 35 minutes on one GPU),
then the merge; `bash lumine2_1v1/train_halo.sh` runs both. Our run was stopped after step 600 and resumed from the
step-600 adapter to step 800 with an optimizer warm restart (only the adapter had been saved).

How we actually ran it: our GPU host is a Lambda GH200 (arm64) and the Halo 1.3.0 image is x86_64, so we could not use
the image. The submitted run called Halo's `scripts/training/sft.py` from this checkout directly on the host with the
same config keys and `--report_to=none`, on torch 2.12, with a ten-line shim that restores one private torch name
Halo 1.3.0 imports. The `whitehalo launch` line above is the equivalent for the image; we have not been able to test
it on our hardware.

## Reproducibility

What a judge can rerun:

- The eval: `bash lumine2_1v1/eval.sh 0` from a clean clone with no token. It uses public models and the public
  held-out split (517 rows from 2 sessions) and needs no game server. It is teacher-forced greedy argmax, so it is
  deterministic: every seed gives the same numbers. We report seed 0 with row-bootstrap intervals
  (`python lumine2_1v1/boot_ci.py DUMP base model` on the eval's `--dump` file).
- The training: `bash lumine2_1v1/train_halo.sh` with `lumine2_1v1/halo/stage.yaml` (Halo 1.3.0 SFT, 800 steps, LoRA
  r 64, lr 1e-4, seed 0), from the public base Avaterd/lumine2-1v1-runT-merged and the public `trainAQ` rows.

Limits we know of:

- Only the last stage is Halo. The base of that stage was trained outside Halo; its weights are public, its training
  code and its thought rows are not in this repo.
- We ran Halo 1.3.0 from source on an arm64 GH200 with a small torch shim, not through the official image and
  launcher. The path on the public x86_64 image is untested by us.
- The run was stopped at step 600 and resumed to 800 with the optimizer state reset.
- Train / held-out overlap: 0 shared sessions, 0 identical frames (SHA-1). 132 of 8,272 held-out frames (1.60%, in 73
  of 517 rows) are within RMS < 3 grey levels of a training frame at 64x36 (a pixel difference, not a hash); they are
  similar scenes from different recorded games, kept in the eval and disclosed here (`lumine2_1v1/overlap.py`).
- Live-game results need the game client and a server and cannot be rerun by judges. Any game clip is illustrative only.

Writeup: https://huggingface.co/spaces/Avaterd/lumine2-1v1-halo-writeup

Post on X: https://x.com/makepeace_joe/status/2132351465167475191

## What it builds on

- [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) (Apache-2.0): base model, action format,
  chat template, system prompt.
- [Halo](https://github.com/whitecircle/halo) 1.3.0: training and adapter merge.

Licences: our code in `lumine2_1v1/` and our dataset (labels and row format) are Apache-2.0; the model follows Lumine2's
Apache-2.0; the game imagery in the frames is Riot Games' League of Legends and is not ours.

No model generated the data: the frames are screenshots from the game client, the labels are the recorded actions of
a rule-based lane policy, and `lumine2_1v1/convert.py` packs them into rows.

## Limits

The score is next-action accuracy against recorded play, not live win rate: live play needs the game client and a
server, which the rerun does not have. One matchup (Ezreal vs Ezreal, mid lane, fixed level 6) and one labelling
policy, so the model learns to imitate that scripted bot and no more. Offline results only, and the held-out
split is 2 sessions. Only the last 800 steps were trained with
Halo; the gain over base Lumine2 includes the earlier stages from our own trainer.

## Acknowledgment

- Rules read and accepted by: @MiscellaneousStuff, 2026-12-14
