---
license: other
license_name: research-only
task_categories:
- image-text-to-text
tags:
- halo
- white-circle-halo-competition
- game-agent
- league-of-legends
configs:
- config_name: default
  data_files:
  - split: trainAQ
    path: trainAQ/*.parquet
  - split: trainAQ_500
    path: trainAQ-500/*.parquet
  - split: heldout
    path: heldout/*.parquet
---

# Lumine2 1v1 mid-lane rows

Made for the **White Circle Halo Competition** (track ft-hf): the full training data and the eval data of
[Avaterd/lumine2-1v1-halo](https://huggingface.co/Avaterd/lumine2-1v1-halo), a model trained with Halo (whitehalo 1.3.0).
Writeup: https://huggingface.co/spaces/Avaterd/lumine2-1v1-halo-writeup

## What it is

Frames of 1v1 League of Legends (Ezreal vs Ezreal, mid lane, both level 6), recorded at 5 Hz through the real game
client with the camera locked on our champion. Each frame is labelled with the actions of a scripted lane policy that
played the game, written in Lumine2's action format: a relative mouse move and scroll, then six slots of mouse buttons
and keys, e.g. `<|action_start|>-265 -235 0<|action_sep|><|action_sep|> Q<|action_sep|>...<|action_end|>`.

| split | rows | steps (frames) | sessions | size |
|---|---|---|---|---|
| trainAQ | 4,282 | 68,512 | 20 (s010-s029) | 12 GB |
| heldout | 517 | 8,272 | 2 (s030, s031) | 1.5 GB |

`trainAQ_500` (folder `trainAQ-500`) is a 500-row sample of `trainAQ`, not extra data.

Train and held-out come from different recorded games: no session in both, no shared frame (SHA-1 of the JPEG bytes),
and 1.60% of held-out frames (132 of 8,272) have a near-identical training frame (RMS difference under 3 grey levels
at 64x36): screens that recur in every game, such as the reset after a kill with our champion alone on an empty lane.

## Columns

- `id`: `<session>/<episode>/w<first step>`
- `messages`: JSON. Lumine2's Instant-mode system prompt with the task, then 16 x (user: one image; assistant: the
  action text).
- `images`: the 16 frames, 1280x720 JPEG.
- `steps`: JSON, per step: frame index, cursor position, keys, mouse dx/dy, and the enemy champion's screen position
  (`foe`, null when off screen) for the aim metric.

Made by `lumine2_1v1/convert.py` from the recorded episodes: windows of 16 steps at stride 16 from each episode's
start (a shorter tail is dropped). The Q labels are corrected so that a Q press aims where the policy aimed.

## Licence and source

The labels and the row format are ours and free to use for research. The frames show League of Legends, whose content
belongs to Riot Games; they are shared for research only. This dataset is not endorsed by Riot Games.
