# Lumine2 1v1 mid lane, post-trained with Halo (track ft-hf)

LumineResearch/Lumine2 (Qwen3.5-9B VL game agent) LoRA-trained to play Ezreal vs Ezreal in a 1v1 mid lane of League of
Legends from 5 Hz screen frames. The submitted model is Halo 1.3.0 SFT (800 steps) on top of
Avaterd/lumine2-1v1-runT-merged, two earlier stages trained with our own trainer.

The submission:

| file | what |
|---|---|
| `halo/stage.yaml` | the Halo config of the submitted run: LoRA r 64 / alpha 64 on the language model, 800 steps on trainAQ |
| `train_halo.sh` | the Halo stage and the merge: `bash lumine2_1v1/train_halo.sh` |
| `eval.sh`, `eval.py` | the one eval command: base Lumine2 vs the trained model, teacher-forced, held-out split: `bash lumine2_1v1/eval.sh 0` |
| `boot_ci.py` | 95% row-bootstrap intervals from the eval's `--dump` file |
| `convert.py` | recorded episodes -> Halo VLM rows (16 frames + Lumine2 action text per row, aim metadata) |
| `overlap.py` | train / eval overlap: sessions, exact frame duplicates, nearest-frame pixel distance |
| `prompts/` | Lumine2's system prompt (Chinese) and its mode endings, as used in every row |
| `cards/`, `writeup.md`, `writeup-space/` | Hugging Face model and dataset cards; the writeup and its static Space folder (`python lumine2_1v1/writeup-space/build.py [eval JSONs]` builds the page and chart) |

Data (Hugging Face, linked not committed): Avaterd/lumine2-1v1-halo-rows, splits `trainAQ` and `heldout`.

Licence: the code in this folder is ours and under Apache-2.0 (`APACHE-2.0.txt` at the repo root); it changes no Halo
file. The trained model follows its base model's licence, Apache-2.0 (LumineResearch/Lumine2). The prompt files copied
from Lumine2 are Apache-2.0 (`prompts/README.md`). Our dataset (labels and row format) is Apache-2.0;
the game imagery in the frames is Riot Games' League of Legends and is not ours.

## Submission details

Detail moved here from `competition/SUBMISSION.md`, which is kept to one page.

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

### Reproducibility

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

### One live game per model

Live play, for illustration only: one 5-minute game each against the same scripted opponent bot, on our game server.
One game per model is an anecdote, not a measurement, and judges cannot rerun it.

| one 5-minute game | LumineResearch/Lumine2 | runT-merged | ours (Halo, step 800) |
|---|---|---|---|
| kills / deaths | 0 / 25 | 8 / 12 | 16 / 6 |
| last hits on minions | 4 | 30 | 26 |
| Q casts / Q hits on the enemy champion | 13 / 5 | 56 / 4 | 63 / 14 |

### General check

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

### Fresh items and the Halo-only comparison run

Fresh items: on 6 recorded sessions that were used neither for training nor as the held-out split (every 6th row:
284 rows, 4,544 steps), our model scores 80.80% token accuracy and 80 px Q aim against 68.35% and 118 px for the
original Lumine2. The gain holds: +12.5 points there, +13.6 on the held-out split.

Row 4 of the table is a comparison run, not the entry: Halo 1.3.0 SFT alone from the original Lumine2, 800 steps,
47 minutes on 7 H100s. It was measured on H100s as 8 shards on the adapter, merged by counts, so it has no interval
and no still-step figure. Its weights are not published.
Its live game and what it shows are in the writeup.
