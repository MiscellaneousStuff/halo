"""Row-bootstrap 95% CIs for eval.py's held-out metrics, from its --dump (CPU only).
eval.py is deterministic (teacher-forced argmax), so the only noise is which rows are in the split: resample rows
(each a 16-step window) with replacement. Token accuracy is recomputed by re-tokenizing the decoded label and
prediction (checked against the eval's own JSON); Q aim px = |pred (dx,dy) - label (dx,dy)| on steps whose label
presses Q with a mouse move (the cursor cancels).
usage: python lumine2_1v1/boot_ci.py DUMP MODEL_KEY [MODEL_KEY ...]   (DUMP: eval.py --dump; keys as in the dump: base, model)"""
import sys, json, re, random, statistics, collections
from tokenizers import Tokenizer
tok = Tokenizer.from_pretrained("LumineResearch/Lumine2")
def xy(t):
    m = re.search(r"(-?\d+) (-?\d+) (-?\d+)", t); return (int(m[1]), int(m[2])) if m else None
def has_q(t): return any("Q" in seg for seg in t.split("<|action_sep|>")[1:])
dump, keys = sys.argv[1], sys.argv[2:]
rows = collections.OrderedDict()
for l in open(dump):
    d = json.loads(l); R = rows.setdefault(d["id"], {k: {"tok": 0, "ok": 0, "steps": 0, "exact": 0, "q": []} for k in keys})
    lt = tok.encode(d["label"], add_special_tokens=False).ids; lp = xy(d["label"])
    for k in keys:
        pt = tok.encode(d[k], add_special_tokens=False).ids; r = R[k]
        r["tok"] += len(lt); r["ok"] += sum(a == b for a, b in zip(lt, pt)); r["steps"] += 1; r["exact"] += d[k] == d["label"]
        pp = xy(d[k])
        if lp and pp and lp != (0, 0) and has_q(d["label"]): r["q"].append(((lp[0] - pp[0]) ** 2 + (lp[1] - pp[1]) ** 2) ** 0.5)
ids = list(rows); random.seed(0); B = 2000
def stats(sample, k):
    tokn = sum(rows[i][k]["tok"] for i in sample); okn = sum(rows[i][k]["ok"] for i in sample)
    q = [x for i in sample for x in rows[i][k]["q"]]
    return okn / tokn, statistics.median(q) if q else float("nan"), sum(rows[i][k]["exact"] for i in sample) / sum(rows[i][k]["steps"] for i in sample)
out = {"dump": dump, "rows": len(ids), "bootstrap": B, "models": {}}
boots = [[random.choice(ids) for _ in ids] for _ in range(B)]
for k in keys:
    pt = stats(ids, k); bs = [stats(s, k) for s in boots]
    ci = lambda j: (sorted(b[j] for b in bs)[int(0.025 * B)], sorted(b[j] for b in bs)[int(0.975 * B) - 1])
    out["models"][k] = {"token_acc": pt[0], "token_acc_ci": ci(0), "q_px_median": pt[1], "q_px_ci": ci(1), "exact": pt[2], "exact_ci": ci(2),
                        "q_steps": sum(len(rows[i][k]["q"]) for i in ids)}
    m = out["models"][k]; print(f"{k:8s} token acc {m['token_acc']:.2%} [{m['token_acc_ci'][0]:.2%}, {m['token_acc_ci'][1]:.2%}]  "
          f"Q px {m['q_px_median']:.0f} [{m['q_px_ci'][0]:.0f}, {m['q_px_ci'][1]:.0f}] (n={m['q_steps']})  exact {m['exact']:.1%} [{m['exact_ci'][0]:.1%}, {m['exact_ci'][1]:.1%}]")
json.dump(out, open(dump.replace(".jsonl", "") + ".ci.json", "w"), indent=1)
