"""Lumine2 1v1 episodes -> Halo VLM SFT rows (parquet, Hugging Face `datasets` layout).

One row = WINDOW (16) consecutive 5 Hz steps of one episode, taken at stride WINDOW from the episode's start (a tail
shorter than WINDOW is dropped):
  messages  JSON text: [system (Lumine2's Instant-mode prompt + our instruction),
                        16 x (user: [{"type": "image"}], assistant: "<|action_start|>... <|im_end|>" action text)]
            Lumine2's own chat template renders this byte-for-byte as our earlier trainer built its windows (checked).
  images    the 16 frames (1280x720 JPEG bytes, as recorded; the model's processor makes 880 tokens of each)
  id        "<session>/<episode>/w<start>" (session = the recording, e.g. bulk1/s030), for train / eval overlap checks
  steps     JSON text, one entry per step: frame index i, label cursor, keys, dx, dy, and the enemy champion's screen
            position "foe" ([x, y] in 1920x1080 screen space, or null when off screen or unknown); used by eval.py's
            aim metric. foe is read from EPISODE/state.jsonl (or --state-dir/EPISODE_NAME/state.jsonl) when present,
            else null ("foe_src" says which).
  convert.py OUT_DIR SPLIT EPISODE... [--shard-rows 200] [--state-dir DIR]
writes OUT_DIR/SPLIT/part-NNNNN.parquet."""
import argparse, json, os, re
from pathlib import Path

PROMPT = Path(__file__).parent / "prompts" / "league_of_legends_cn.txt"
INSTRUCTION = "操控伊泽瑞尔：在中路与敌方伊泽瑞尔对线和交战。用鼠标右键移动和攻击，用技能命中敌方英雄，补刀，低血量时后撤，避免死亡。"
WINDOW = 16


def system_prompt(mode="instant"):
    """The system prompt: the prompt, the mode ending, 15 history rounds, the instruction."""
    ending = (PROMPT.parent / f"mode_{mode}.cn.txt").read_text(encoding="utf-8").strip()
    return (PROMPT.read_text(encoding="utf-8").rstrip() + "\n\n" + ending).replace("<history_rounds>", "15").replace("<instruction>", INSTRUCTION)


def rows_of(ep, sysmsg, state_dir=None):
    labels = [json.loads(l) for l in open(ep / "labels.jsonl")]
    frames = Path(os.path.realpath(ep / "frames")); session = frames.parent.parent
    sid = f"{session.parent.name}/{session.name}"
    stf = (Path(state_dir) / ep.name / "state.jsonl") if state_dir else ep / "state.jsonl"
    if stf.exists():
        st = {}
        for s in map(json.loads, open(stf, encoding="utf-8")):
            m = re.search(r"敌方伊泽瑞尔\((\d+),(\d+)\)", s["state"]); st[s["i"]] = [int(m[1]), int(m[2])] if m else None
        foe, src = (lambda i: st.get(i)), "state.jsonl"
    else:
        foe, src = (lambda i: None), None
    for s in range(0, len(labels) - WINDOW + 1, WINDOW):
        win = labels[s:s + WINDOW]
        msgs = [{"role": "system", "content": sysmsg}]
        for r in win:
            msgs += [{"role": "user", "content": [{"type": "image"}]}, {"role": "assistant", "content": r["action"]}]
        steps = [dict(i=r["i"], cursor=r["cursor"], keys=r["keys"], dx=r["dx"], dy=r["dy"], foe=foe(r["i"]), foe_src=src) for r in win]
        yield {"id": f"{sid}/{ep.name}/w{s}", "messages": json.dumps(msgs, ensure_ascii=False),
               "images": [{"bytes": (frames / f"{r['i']:06d}.jpg").read_bytes(), "path": None} for r in win],
               "steps": json.dumps(steps, ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("split"); ap.add_argument("episodes", nargs="+")
    ap.add_argument("--shard-rows", type=int, default=200)
    ap.add_argument("--state-dir", help="take EPISODE_NAME/state.jsonl from here (the held-out set's existing state text)")
    a = ap.parse_args()
    from datasets import Dataset, Features, Image, Sequence, Value
    feats = Features({"id": Value("string"), "messages": Value("string"), "images": Sequence(Image()), "steps": Value("string")})
    out = Path(a.out) / a.split; out.mkdir(parents=True, exist_ok=False)
    sysmsg, buf, n, k = system_prompt(), [], 0, 0

    def flush():
        nonlocal buf, k
        if buf:
            Dataset.from_list(buf, features=feats).to_parquet(str(out / f"part-{k:05d}.parquet")); k += 1; buf = []
    for ep in map(Path, a.episodes):
        for row in rows_of(ep, sysmsg, a.state_dir):
            buf.append(row); n += 1
            if len(buf) >= a.shard_rows: flush()
    flush()
    print(f"{a.split}: {n} rows of {WINDOW} steps in {k} shards -> {out}", flush=True)


if __name__ == "__main__":
    main()
