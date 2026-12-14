---
license: apache-2.0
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

Train / held-out overlap (`lumine2_1v1/overlap.py` in the code repo): 0 shared sessions and 0 identical frames (SHA-1 of the JPEG bytes,
68,512 training frames against 8,272 held-out frames). 132 of the 8,272 held-out frames (1.60%, in 73 of the 517 rows)
are within an RMS difference of 3 grey levels of some training frame, compared as 64x36 grey thumbnails: a pixel
difference, not a hash. They come from different recorded games and are similar scenes, such as the reset after a
kill. We count them as similar scenes, not as overlap, and did not remove them.

## Columns

- `id`: `<recording batch>/<session>/<episode>/w<first step>`, e.g. `bulk1/s010/s010-k0/w976`
- `messages`: JSON. Lumine2's Instant-mode system prompt with the task, then 16 x (user: one image; assistant: the
  action text).
- `images`: the 16 frames, 1280x720 JPEG.
- `steps`: JSON, per step: `i` (the recorder's frame index: increasing, not always consecutive), cursor position
  (1920x1080 screen space), keys, mouse dx/dy, and the enemy champion's screen position (`foe`) for the aim metric.
  `foe` is filled only where the game state was recorded with the frames: in `heldout`. It is null in `trainAQ`.

Made by `lumine2_1v1/convert.py` from the recorded episodes: windows of 16 steps at stride 16 from each episode's
start (a shorter tail is dropped). The Q labels are corrected so that a Q press aims where the policy aimed.

## Licence and source

Apache-2.0 for what is ours: the labels, the row format and the selection. The game imagery in the frames is Riot
Games' League of Legends and is not ours. This dataset is not endorsed by Riot Games.
