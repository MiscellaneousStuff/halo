"""One-command offline eval: base Lumine2 vs Lumine2 + LoRA adapter on 1v1 League of Legends steps (no game, no server).

  python eval.py --data DATA --split heldout [--adapter ADAPTER | --model CHECKPOINT] [--base LumineResearch/Lumine2]
                 [--row-stride 1] [--seed 0]

DATA: a local folder holding SPLIT/*.parquet (convert.py's rows) or a Hugging Face dataset id with the same layout.
ADAPTER: a PEFT LoRA folder / Hub id (adapter_config.json + adapter_model.safetensors, as Halo saves), or a lora.pt
from our earlier trainer. Without it only the base is scored.

Teacher-forced, as Lumine2 is trained: each row is 16 consecutive 5 Hz steps (frame -> action text); the model reads
the whole window and every action token is predicted from the true context before it. Per model:
  exact steps   share of steps whose action tokens (<|action_start|> .. <|im_end|>) are ALL predicted right
  active exact  the same over steps with any mouse motion or key press
  still / moving exact   exact steps split by whether the label moves the mouse (dx = dy = 0 vs not): a model that
                only learns when to stay still scores well on exact steps alone, so both are reported
  token acc     share of action tokens predicted right
  Q aim         on steps where the label presses Q with a mouse move: the predicted mouse target (cursor + predicted
                dx, dy) vs the label's, median pixel error and share within 50 px, median angle about our champion's
                screen position vs the label's, and vs the enemy champion's position (when on screen)
The vision tower is frozen by the LoRA (it adapts the language model only), so each row's 16 frames are encoded once
and the language model is run with the adapter on and off."""
import argparse, json, math, re, statistics, sys, time
from pathlib import Path

import torch
from torch import nn

ACTION_START, THOUGHT_START, IM_END, IMAGE_PAD = "<|action_start|>", "<|thought_start|>", "<|im_end|>", "<|image_pad|>"
CU, CV = 959.1853136019938, 497.04129447945763       # our champion's screen position (camera locked), 1920x1080 space


class LoRA(nn.Module):
    def __init__(self, base, A, B, scale):
        super().__init__()
        self.base, self.scale, self.on = base, scale, True
        self.A = nn.Parameter(A.to(base.weight.device, torch.float32), requires_grad=False)
        self.B = nn.Parameter(B.to(base.weight.device, torch.float32), requires_grad=False)

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype) if self.on else y


def load_adapter(model, path):
    """PEFT folder / Hub id (lora_A / lora_B weights, scale lora_alpha / r) or our earlier trainer's lora.pt (A / B per
    language-model linear, scale 1: rank 64, alpha 64). Returns the wrapped layers."""
    lm = model.model.language_model; pairs = {}
    if str(path).endswith(".pt"):
        sd = torch.load(path, map_location="cpu")
        for k, v in sd.items():
            if k.startswith("visual:"): raise ValueError("vision LoRA not supported here")
            mod, ab = k.rsplit(".", 1); pairs.setdefault(mod, {})[ab] = v
        scale = {m: 1.0 for m in pairs}; root = lm
    else:
        from safetensors.torch import load_file
        p = Path(path)
        if not p.exists():
            from huggingface_hub import snapshot_download
            p = Path(snapshot_download(str(path)))
        cfg = json.loads((p / "adapter_config.json").read_text())
        sd = load_file(str(p / "adapter_model.safetensors"))
        for k, v in sd.items():
            m = re.match(r"(?:base_model\.model\.)?(.*)\.lora_([AB])(?:\.default)?\.weight$", k)
            if not m: raise ValueError(f"unexpected adapter key {k}")
            pairs.setdefault(m[1], {})[m[2]] = v
        s = cfg["lora_alpha"] / cfg["r"]; scale = {m: s for m in pairs}; root = model
    wrapped = []
    for name, ab in pairs.items():
        parent_name, child = name.rsplit(".", 1)
        parent = root.get_submodule(parent_name); base = getattr(parent, child)
        if not isinstance(base, nn.Linear): raise ValueError(f"{name} is not a Linear")
        l = LoRA(base, ab["A"], ab["B"], scale[name]); setattr(parent, child, l); wrapped.append(l)
    return wrapped


def fast_patch_embed(model):
    """The vision patch embedding is a Conv3d with kernel == stride, i.e. a linear map of each patch (identical result;
    much faster where cuDNN is missing)."""
    pe = model.model.visual.patch_embed; w, b = pe.proj.weight, pe.proj.bias
    pe.forward = lambda h: nn.functional.linear(h.to(w.dtype).reshape(-1, w[0].numel()), w.reshape(w.shape[0], -1), b)


def rows_of(data, split, row_stride, limit, offset=0, exclude=frozenset()):
    import pyarrow.parquet as pq
    d = Path(data)
    if not d.exists():
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(data, repo_type="dataset", allow_patterns=[f"{split}/*"]))
    files = sorted((d / split).glob("*.parquet"))
    if not files: raise FileNotFoundError(f"no {split}/*.parquet in {d}")
    n = 0
    for f in files:
        for r in pq.read_table(f).to_pylist():
            if r["id"] in exclude: continue
            if n % row_stride == offset % row_stride and (not limit or n // row_stride < limit): yield r
            n += 1


def xy(t):
    m = re.search(r"(-?\d+) (-?\d+) (-?\d+)", t); return (int(m[1]), int(m[2])) if m else None


def ang(p, q):
    a = math.degrees(math.atan2(p[1] - CV, p[0] - CU) - math.atan2(q[1] - CV, q[0] - CU)); return abs((a + 180) % 360 - 180)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--split", default="heldout", help="one split or several, comma-separated")
    ap.add_argument("--base", default="LumineResearch/Lumine2"); ap.add_argument("--adapter")
    ap.add_argument("--model", help="a full checkpoint (folder or Hub id) to score against the base, e.g. a merged model")
    ap.add_argument("--row-stride", type=int, default=1, help="score every k-th row (time budget)")
    ap.add_argument("--seed", type=int, default=0, help="with --row-stride K, scores rows n with n %% K == seed %% K; "
                    "the full split (K = 1) gives the same numbers for every seed: teacher-forced argmax has no sampling")
    ap.add_argument("--device", default="cuda", help="cuda (default, as measured) or cpu (slow; for a smoke test without a GPU)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", help="write the results as JSON here")
    ap.add_argument("--exclude", help="a file of row ids to leave out (e.g. overlap.py --list: rows with a near-duplicate train frame)")
    ap.add_argument("--dump", help="write every step's label and predictions as JSON lines here")
    a = ap.parse_args(); t_start = time.time(); torch.manual_seed(a.seed)
    exclude = frozenset(Path(a.exclude).read_text().split()) if a.exclude else frozenset()
    from io import BytesIO
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.base); tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16).to(a.device).eval()
    model.requires_grad_(False); fast_patch_embed(model)
    if a.adapter and a.model: raise SystemExit("give --adapter or --model, not both")
    lora = load_adapter(model, a.adapter) if a.adapter else []
    models = {"base": model}
    if lora: models["adapter"] = model                      # the same weights with the LoRA switched on
    if a.model:                                             # a full checkpoint (e.g. stages merged): its own vision tower too
        m2 = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
        m2.requires_grad_(False); fast_patch_embed(m2); models["model"] = m2
    names = list(models)
    act, ths, end, pad = (tok.convert_tokens_to_ids(x) for x in (ACTION_START, THOUGHT_START, IM_END, IMAGE_PAD))
    t_loaded = time.time()
    print(f"loaded {a.base}" + (f" + {len(lora)} LoRA layers from {a.adapter}" if lora else "") + (f" and {a.model}" if a.model else "")
          + f" in {t_loaded - t_start:.0f} s", flush=True)
    all_res = {}
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None   # one file for every split (rows carry their id)
    for split in a.split.split(","):
        t_split = time.time()
        tot = {m: dict(steps=0, exact=0, active=0, active_exact=0, still=0, still_exact=0, tokens=0, tok_ok=0) for m in names}
        aim = {m: dict(px=[], deg=[], foe=[]) for m in names}; label_foe = []; ids_seen = []
        with torch.no_grad():
            for n, row in enumerate(rows_of(a.data, split, a.row_stride, a.limit, a.seed, exclude)):
                ids_seen.append(row["id"])
                msgs = json.loads(row["messages"]); steps = json.loads(row["steps"])
                imgs = [Image.open(BytesIO(im["bytes"])).convert("RGB") for im in row["images"]]
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                enc = proc(text=[text], images=imgs, return_tensors="pt")
                ids = enc["input_ids"].to(a.device); grid = enc["image_grid_thw"].to(a.device)
                attn = torch.ones_like(ids); inputs = {}
                for mm in {id(x): x for x in models.values()}.values():   # one vision pass per distinct model
                    c = mm.model
                    f = c.get_image_features(enc["pixel_values"].to(a.device), grid, return_dict=True).pooler_output
                    f = torch.cat(list(f)) if isinstance(f, (tuple, list)) else f.reshape(-1, f.shape[-1])
                    emb = c.get_input_embeddings()(ids)
                    emb = emb.masked_scatter((ids == pad).unsqueeze(-1), f.to(emb.dtype))
                    pos = c.compute_3d_position_ids(input_ids=ids, inputs_embeds=emb, image_grid_thw=grid, attention_mask=attn,
                                                    mm_token_type_ids=(ids == pad).long())
                    inputs[id(mm)] = (emb, pos)
                # label positions: from each <|action_start|> (or <|thought_start|>) through its <|im_end|>, after the system prompt
                seq = ids[0].tolist(); first = seq.index(pad); lab, step_of, on, k = [], [], False, -1
                for i, t in enumerate(seq):
                    if i < first: continue
                    if not on and t in (act, ths): on = True; k += 1
                    if on: lab.append(i); step_of.append(k)
                    if on and t == end: on = False
                assert k + 1 == len(steps), (k + 1, len(steps))
                lab_t = torch.tensor(lab, device=a.device); step_t = torch.tensor(step_of, device=a.device); target = ids[0, lab_t]
                preds = {}
                for m in names:
                    for l in lora: l.on = (m == "adapter")
                    mm = models[m]; emb, pos = inputs[id(mm)]
                    h = mm.model.language_model(input_ids=None, position_ids=pos, attention_mask=attn, inputs_embeds=emb).last_hidden_state
                    pred = mm.lm_head(h[0, lab_t - 1]).argmax(-1); ok = pred == target; preds[m] = pred
                    T = tot[m]; T["tokens"] += ok.numel(); T["tok_ok"] += int(ok.sum())
                    for j, s in enumerate(steps):
                        good = bool(ok[step_t == j].all()); active = bool(s["dx"] or s["dy"] or any(s["keys"]))
                        T["steps"] += 1; T["exact"] += good; T["active"] += active; T["active_exact"] += good and active
                        still = not (s["dx"] or s["dy"]); T["still"] += still; T["still_exact"] += good and still
                        label_txt = tok.decode(target[step_t == j]); pred_txt = tok.decode(pred[step_t == j])
                        lp, pp = xy(label_txt), xy(pred_txt)
                        if m == "base" and lp and lp != (0, 0) and any("Q" in sl for sl in s["keys"]) and s.get("foe"):
                            cx, cy = s["cursor"]; label_foe.append(ang((cx + lp[0], cy + lp[1]), s["foe"]))
                        if lp and pp and lp != (0, 0) and any("Q" in sl for sl in s["keys"]):
                            cx, cy = s["cursor"]; lt, pt = (cx + lp[0], cy + lp[1]), (cx + pp[0], cy + pp[1])
                            aim[m]["px"].append(math.dist(lt, pt)); aim[m]["deg"].append(ang(pt, lt))
                            if s.get("foe"):
                                aim[m]["foe"].append(ang(pt, s["foe"]))
                if dump:
                    for j, s in enumerate(steps):
                        dump.write(json.dumps({"id": row["id"], "i": s["i"], "label": tok.decode(target[step_t == j]),
                                               **{m: tok.decode(preds[m][step_t == j]) for m in names}}, ensure_ascii=False) + "\n")
                if (n + 1) % 50 == 0:
                    print(f"{n + 1} rows, {time.time() - t_loaded:.0f} s: " + "; ".join(f"{m} exact {tot[m]['exact'] / tot[m]['steps']:.1%}" for m in names), flush=True)
        res = {"split": split, "rows": len(ids_seen), "row_stride": a.row_stride, "seed": a.seed, "excluded": len(exclude), "base": a.base, "adapter": a.adapter, "model": a.model,
               "seconds": round(time.time() - t_split), "models": {}}
        print(f"\n{split}: {len(ids_seen)} rows ({tot[names[0]]['steps']} steps, {tot[names[0]]['still'] / max(1, tot[names[0]]['steps']):.1%} with no mouse move in the label), {res['seconds']} s")
        print("%-8s %12s %13s %13s %13s %10s | %7s %10s %7s %12s %12s" % ("model", "exact steps", "active exact", "still exact", "moving exact", "token acc", "Q steps", "px err med", "<=50px", "deg vs label", "deg vs foe"))
        for m in names:
            T, Q = tot[m], aim[m]; med = lambda x: statistics.median(x) if x else float("nan")
            r = dict(exact_steps=T["exact"] / T["steps"], active_exact=T["active_exact"] / max(1, T["active"]), token_acc=T["tok_ok"] / T["tokens"],
                     steps=T["steps"], still_share=T["still"] / T["steps"], still_exact=T["still_exact"] / max(1, T["still"]),
                     moving_exact=(T["exact"] - T["still_exact"]) / max(1, T["steps"] - T["still"]), q_steps=len(Q["px"]), q_px_median=med(Q["px"]), q_within_50px=sum(x <= 50 for x in Q["px"]) / max(1, len(Q["px"])),
                     q_deg_vs_label=med(Q["deg"]), q_deg_vs_foe=med(Q["foe"]))
            res["models"][m] = r
            print("%-8s %11.1f%% %12.1f%% %12.1f%% %12.1f%% %9.2f%% | %7d %10.0f %6.0f%% %12.0f %12.0f" % (m, 100 * r["exact_steps"], 100 * r["active_exact"], 100 * r["still_exact"], 100 * r["moving_exact"], 100 * r["token_acc"],
                  r["q_steps"], r["q_px_median"], 100 * r["q_within_50px"], r["q_deg_vs_label"], r["q_deg_vs_foe"]))
        if label_foe: print("(labels themselves: median %.0f deg vs the enemy at the same Q steps)" % statistics.median(label_foe))
        all_res[split] = res
    if a.out: Path(a.out).write_text(json.dumps(all_res[a.split] if len(all_res) == 1 else all_res, indent=1))


if __name__ == "__main__":
    main()
