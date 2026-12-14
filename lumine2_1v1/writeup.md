# Teaching Lumine2 to lane: Halo SFT on 1v1 League of Legends

Team lead: @MiscellaneousStuff

White Circle Halo Competition, track ft-hf (post-training).
Model: [Avaterd/lumine2-1v1-halo](https://huggingface.co/Avaterd/lumine2-1v1-halo) ·
Data: [Avaterd/lumine2-1v1-halo-rows](https://huggingface.co/datasets/Avaterd/lumine2-1v1-halo-rows) ·
Code: [MiscellaneousStuff/halo, branch work](https://github.com/MiscellaneousStuff/halo/tree/work/lumine2_1v1) ·
[Post on X](https://x.com/makepeace_joe/status/2132351465167475191)

## What and why

In short: we post-trained Lumine2 to play a 1v1 mid lane in League of Legends from the screen. Only the last stage of
the submitted model was trained with Halo: Halo 1.3.0 SFT for 800 steps, on top of a model we had first trained with
our own trainer. On held-out games, action-token accuracy goes from 69.53% (original Lumine2) to 83.10% (ours); the
model the Halo stage started from scores 82.28%.

[Lumine2](https://huggingface.co/LumineResearch/Lumine2) is an open game agent: a Qwen3.5-9B vision-language model
that reads the screen 5 times a second and writes mouse and keyboard actions. It was not trained on League of Legends,
and out of the box it barely plays the lane: in one 5-minute game against a scripted opponent it got 0 kills, died 25
times and took 4 last hits.

The task is one fixed matchup, Ezreal vs Ezreal in the mid lane, both at level 6. We recorded games through the real
game client, labelled every 200 ms step with the actions of a scripted lane policy written in Lumine2's own action
format, and trained Lumine2 to produce those actions from the frames. It matters as a test of post-training a
screen-reading agent on a new game with a small dataset (20 sessions, 68,512 frames) and LoRA only, vision frozen.
A game clip is linked from the post on X; it is illustrative only.

## Method

```
game client --5 Hz frames--> recorder + scripted lane policy --> rows: 16 x (frame, action text)
Lumine2 --own trainer, 4,000 + 1,000 LoRA steps--> runT-merged --Halo 1.3.0 SFT, 800 LoRA steps--> merge --> ours
```

- Data: 20 recorded sessions, 4,282 rows of 16 steps (68,512 frames). 2 other sessions held out (517 rows, 8,272 steps).
- Earlier stages (not Halo): two rank-64 LoRAs with our own trainer, merged: Avaterd/lumine2-1v1-runT-merged. 4,000 steps on
  action rows, then 1,000 steps that add short written thoughts.
- Halo stage: Halo 1.3.0 VLM SFT, `lumine2_1v1/halo/stage.yaml`. New LoRA r 64 / alpha 64 on the language model, vision
  frozen, loss on action turns only, lr 1e-4 constant, batch 1, 800 steps, seed 0, bf16, max length 16,384. Trained
  on the action rows with corrected Q-skillshot labels. Merged with Halo's `merge-peft-adapters`.
- No Halo code changed.

## Results

Held-out sessions (never trained on), teacher-forced greedy argmax, same settings for every model, seed 0.

{{CHART}}

| model | token acc [95% CI] | Q aim median px [95% CI] | Q within 50 px | exact steps | exact, still steps | exact, moving steps |
|---|---|---|---|---|---|---|
| LumineResearch/Lumine2 (base) | 69.53% [69.17, 69.67] | 179 [133, 223] | 20% | 0.9% | 4.9% | 0.0% |
| Avaterd/lumine2-1v1-runT-merged (start of the Halo stage, trained without Halo) | 82.28% [82.02, 82.53] | 90 [73, 112] | 36% | 11.4% | 58.7% | 0.6% |
| Halo-trained (ours) | 83.10% [82.84, 83.37] | 73 [59, 92] | 40% | 13.6% | 70.7% | 0.7% |
| Halo only, from the original Lumine2 (comparison, not the entry) | 82.75% | 80 | 37% | 13.8% | - | 0.6% |

Uncertainty: the eval is deterministic, so the intervals are 95% row-bootstrap intervals (2,000 resamples of the 517
rows, `lumine2_1v1/boot_ci.py`). Two caveats. The Q aim intervals of the last two rows overlap, so the Q aim gain
from the Halo stage is not certain. The held-out split is only 2 game sessions, so these intervals are narrower than
the real uncertainty.

Token accuracy: share of action tokens predicted right. Q aim: distance between the predicted and the labelled
skillshot target. Exact steps: every action token of a step right.

Train / held-out overlap (`lumine2_1v1/overlap.py`): 0 shared sessions and 0 identical frames (SHA-1 of the JPEG bytes,
68,512 training frames against 8,272 held-out frames). 132 of the 8,272 held-out frames (1.60%, in 73 of the 517 rows)
are within an RMS difference of 3 grey levels of some training frame, compared as 64x36 grey thumbnails: a pixel
difference, not a hash. They come from different recorded games and are similar scenes, such as the reset after a
kill. We count them as similar scenes, not as overlap, and did not remove them.

Three full runs of the eval on our model (seeds 0, 1, 2) gave identical numbers; two of them loaded the public model
and data from the Hub. An independent rerun on an x86_64 H100 gave 83.12% and 71 px (base 69.56%).

General check, away from the game: 69 text-only prompts (no image, greedy answers) on the original Lumine2 and on
our model, scored by simple automatic checks. Our model is not worse in any of the four areas.

| area | prompts | original Lumine2 correct | ours correct |
|---|---|---|---|
| instruction following | 16 | 13 | 15 |
| general knowledge | 20 | 19 | 20 |
| maths | 18 | 12 | 14 |
| tool use (JSON output) | 15 | 11 | 15 |
| all | 69 | 55 (80%) | 64 (93%) |

The sets are small (15 to 20 prompts per area), and the prompt set is our own and is not in the repo, so this check
cannot be rerun by judges. The original Lumine2 sometimes answers these prompts with game-action tokens or repeats
itself, which is part of why it scores lower.

Fresh items: on 6 recorded sessions that were used neither for training nor as the held-out split (every 6th row:
284 rows, 4,544 steps), our model scores 80.80% token accuracy and 80 px Q aim against 68.35% and 118 px for the
original Lumine2. The gain holds: +12.5 points there, +13.6 on the held-out split.

Row 4 of the table is a comparison run, not the entry: Halo 1.3.0 SFT alone from the original Lumine2, 800 steps,
47 minutes on 7 H100s. It was measured on H100s as 8 shards on the adapter, merged by counts, so it has no interval
and no still-step figure. Its weights are not published.

Live play, for illustration only: every 5-minute game we played with these checkpoints against the same scripted
opponent bot, on our game server. The held-out score above remains the result of this submission; judges cannot rerun
live games.

| model | held-out token accuracy / Q aim | game | kills / deaths | last hits | Q casts / Q hits on the enemy champion |
|---|---|---|---|---|---|
| original Lumine2 | 69.53% / 179 px | 1 | 0 / 25 | 4 | 13 / 5 |
| runT-merged (trained without Halo) | 82.28% / 90 px | 1 | 8 / 12 | 30 | 56 / 4 |
| ours, the entry (runT-merged + Halo, step 800) | 83.10% / 73 px | 1 | 16 / 6 | 26 | 63 / 14 |
| Halo only, from the original Lumine2, step 800 | 82.75% / 80 px | 1 | 0 / 23 | 26 | 62 / 13 |
| same checkpoint | | 2 | 4 / 16 | 41 | 99 / 15 |
| same checkpoint | | 3 | 12 / 10 | 36 | 97 / 15 |
| Halo only, from the original Lumine2, step 700 | not measured on the full split | 1 | 0 / 23 | 25 | 61 / 13 |

What the games show. Halo SFT alone, from the original Lumine2 (47 minutes on 7 H100), reaches nearly the entry's
held-out score (82.75% and 80 px against 83.10% and 73 px) and can win fights in the real game: its best game was 12
kills to 10 deaths, where the original Lumine2 got 0 kills and 25 deaths. But three 5-minute games on that one
checkpoint ranged from 0 / 23 to 12 / 10. At this sample size live games cannot rank the two trained models, and the
entry has a single game (16 / 6), which could move as much on a repeat. The Halo-only model is a comparison, not the
entry, and its weights are not published.

What the numbers say. Before and after: the original Lumine2 gets 69.53% of action tokens right and aims its Q
skillshot a median 179 px from the labelled target; our model gets 83.10% and 73 px. Most of that gain comes from the
stages trained without Halo (82.28%, 90 px). The Halo stage adds 0.82 points of token accuracy, with intervals that do
not overlap, and moves Q aim from 90 to 73 px, with intervals that do overlap, so the aim gain is not certain. Steps
where the champion should stand still are where the models differ most (4.9%, 58.7%, 70.7% exact); steps with
movement are almost never reproduced exactly by any model (0.0% to 0.7%), because an exact match needs the exact pixel
offset.

Why this benchmark: a live game cannot be rerun by a judge, since it needs the game client and a game server. Scoring
the next action against recorded play of held-out sessions needs only the public model and data, runs with one
command and is deterministic. Its limit is that it measures agreement with the scripted policy, not winning.

All trained models farm and land Qs where the original Lumine2 does not (25 to 41 last hits against 4), which is
the one live difference large enough to read from so few games.

## How to reproduce

- Eval: `bash lumine2_1v1/eval.sh 0` (one GPU, 48 GB or more, about 17 minutes per seed, no token).
- Training: `whitehalo launch sft lumine2_1v1/halo/stage.yaml -n 1 -- --report_to=none`, then the merge
  (`bash lumine2_1v1/train_halo.sh` runs both).
- Loading: transformers `AutoModelForImageTextToText` + `AutoProcessor`. Serving with vLLM is not tested.

We ran Halo's `scripts/training/sft.py` directly on an arm64 host, because the Halo image is x86_64. We could not
test the `whitehalo launch` line on our hardware.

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

## Limits

Next-action accuracy against recorded play, not live win rate. One matchup, one scripted labelling policy. Only the
last 800 steps were trained with Halo; the gain over base Lumine2 includes the earlier stages.

## Third-party materials

- LumineResearch/Lumine2, revision 64536d0 (Apache-2.0): base model, action format, chat template, system prompt.
- Halo 1.3.0, whitecircle/halo competition branch at d182836: training and merge.
- PyTorch 2.12.0, Transformers 5.24.1, PEFT 0.22.0, Datasets 5.2.0.
- League of Legends (Riot Games): the game imagery in the frames is Riot Games' League of Legends and is not ours. Not endorsed by Riot Games.
- Our own code and dataset (labels and row format): Apache-2.0.
- Coding agent: Claude Code.

## Platforms used

Every platform the project ran on, for the whole project. Hours are approximate.

| platform | what ran there | how much |
|---|---|---|
| Lambda, GH200 (1 GPU, arm64) | recording the games (game client + scripted lane policy, 37 sessions) | about 13 h |
| Lambda, GH200 (1 GPU, arm64) | training outside Halo: the two stages behind runT-merged (about 4.4 h) and other runs with our own trainer that the entry does not use (about 6.7 h) | about 11 h |
| Lambda, GH200 (1 GPU, arm64) | Halo 1.3.0: the entry's 800-step run (about 0.75 h), a stopped run on another base (about 0.6 h), smoke tests (about 0.1 h) | about 1.5 h |
| Lambda, GH200 (1 GPU, arm64) | offline evals: 16 runs of `eval.py` (about 5 h) and about 15 evals inside our own trainer (about 3 h, estimate) | about 8 h |
| Lambda, GH200 (1 GPU, arm64) | live games against the scripted opponent (35 games) | about 14 h |
| Runpod, one pod with 8x H100 (x86_64) | a tokenless rerun of this eval on 1 GPU (20 min); a second Halo 1.3.0 run from the original Lumine2 on 7 GPUs (47 min, 800 steps, not the entry: 82.75% and 80 px), its failed first launch (10 min, no step ran), checkpoint checks and final evals | the whole pod from 05:48 UTC on 14 Dec, about 1.3 h by 07:05, still running then |
| Hugging Face | hosting: models (about 19 GB each), dataset (about 17 GB), this writeup | - |

Lambda total: about 48 hours on one GPU (wall-clock; overlapping jobs counted twice).

No partner platform of the competition was used (no Modal, Baseten, Nebius, OpenRouter, Firecrawl, Lovable or White
Circle services).
