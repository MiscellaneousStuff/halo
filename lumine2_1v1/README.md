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
