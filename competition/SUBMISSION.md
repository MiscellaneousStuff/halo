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

Lumine2 is an open game-playing VLM (Qwen3.5-9B) that reads the screen at 5 Hz and writes mouse and keyboard actions;
out of the box it barely plays League of Legends 1v1 mid lane. We recorded Ezreal vs Ezreal mid-lane play through the
real game client, labelled each 200 ms step with the actions of a scripted lane policy in Lumine2's action format, and
post-trained Lumine2 on it. Only the last stage is Halo: first, without Halo, two LoRA stages with our own trainer
(4,000 + 1,000 steps), merged into Avaterd/lumine2-1v1-runT-merged; then Halo 1.3.0 VLM SFT, a rank-64 LoRA on the
language model, 800 steps on rows with corrected Q-skillshot labels (`lumine2_1v1/halo/stage.yaml`), merged with
Halo's merge tool. No Halo code changed; the converter, config and offline eval are in `lumine2_1v1/`.

## Result

Held-out action-token accuracy, teacher-forced greedy argmax, 1 GPU (GH200, H100-class), bf16, batch 1, seed 0, on
sessions s030 and s031 (517 rows, 8,272 steps), never trained on. Q aim: median distance from the labelled target.

| model | trained with | token accuracy [95% CI] | Q aim median [95% CI] |
|---|---|---|---|
| LumineResearch/Lumine2 (baseline) | - | 69.53% [69.17, 69.67] | 179 px [133, 223] |
| Avaterd/lumine2-1v1-runT-merged (start of the Halo stage) | our own trainer | 82.28% [82.02, 82.53] | 90 px [73, 112] |
| Avaterd/lumine2-1v1-halo (ours) | + Halo 1.3.0, 800 steps | 83.10% [82.84, 83.37] | 73 px [59, 92] |
| Halo only, from the original Lumine2 (comparison, not the entry) | Halo 1.3.0, 800 steps, 47 min on 7 H100 | 82.75% | 80 px |

- The Halo stage's own gain is row 3 against row 2; the gain over the baseline includes the non-Halo stages.
- 3 full runs of our model (seeds 0, 1, 2) are bit-identical: the eval is deterministic. Intervals are row-bootstrap
  (2,000 resamples); the split is 2 sessions, so they understate the real uncertainty, and the Q aim intervals of
  rows 2 and 3 overlap.
- Row 4 is a second run made for comparison, not the entry: Halo SFT alone from the original Lumine2 (47 minutes on
  7 H100, lr 2e-4, effective batch 7), measured on H100s with a sharded eval on the adapter, so no interval; its
  weights are not published. It reaches nearly the entry's held-out score.
- Live 5-minute games, illustration only: original Lumine2 0 kills / 25 deaths; ours 16 / 6 (one game each); the
  Halo-only model 0 / 23, 4 / 16 and 12 / 10 in three games. Games on one checkpoint vary that much, so they cannot
  rank the two trained models. The held-out score is the result.
- Independent rerun from a clean clone with no token on one x86_64 H100: 83.12% and 71 px (baseline 69.56%, 178 px).

## How to reproduce

```bash
bash lumine2_1v1/eval.sh 0
```

One GPU with 48 GB or more; about 17 minutes on a GH200, 20 on an H100, per seed. It downloads the public models and
the held-out split, needs no token, and runs on transformers (vLLM is untested). Training:
`whitehalo launch sft lumine2_1v1/halo/stage.yaml -n 1 -- --report_to=none`, then the merge
(`bash lumine2_1v1/train_halo.sh`, about 35 minutes). Details: `lumine2_1v1/README.md`.

Writeup: https://huggingface.co/spaces/Avaterd/lumine2-1v1-halo-writeup

Post on X: https://x.com/makepeace_joe/status/2132351465167475191

## What it builds on

- [LumineResearch/Lumine2](https://huggingface.co/LumineResearch/Lumine2) (Apache-2.0): base model, action format, prompt.
- [Halo](https://github.com/whitecircle/halo) 1.3.0: training and adapter merge.

Our code and dataset are Apache-2.0; the game imagery in the frames is Riot Games' League of Legends and is not ours.
No model generated the data: screenshots from the game client, labels from a rule-based lane policy.

## Limits

- Only the last stage is Halo. The earlier stages' weights are public; their training code and thought rows are not here.
- Not run on the official Halo image: our GPU host is arm64, so Halo 1.3.0 ran from source with a small torch shim; the
  `whitehalo` line is untested by us. The run was stopped at step 600 and resumed to 800 with the optimizer reset.
- Train / held-out overlap: 0 shared sessions, 0 identical frames. 132 of 8,272 held-out frames (1.60%, in 73 of 517
  rows) are within RMS < 3 grey levels of a training frame at 64x36 (a pixel difference, not a hash): similar scenes
  from different games, kept and disclosed (`lumine2_1v1/overlap.py`).
- Next-action accuracy against recorded play, not live win rate; one matchup and one scripted labelling policy. Live
  games need the game client and cannot be rerun by judges.

## Acknowledgment

- Rules read and accepted by: @MiscellaneousStuff, 2026-12-14
