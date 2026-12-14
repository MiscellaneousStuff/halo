"""Builds index.html from ../writeup.md. With eval JSON files (eval.py --out, one per seed) it fills the results table
and draws the base-vs-ours chart; without them both stay marked "pending".
  python lumine2_1v1/writeup-space/build.py [lumine2-eval-seed0.json ...] [--mid mid.json]
--mid: an eval JSON whose scored model is the base of the Halo stage, for the middle row of the table."""
import json, sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
COLS = [("token acc", "token_acc", 100, "%.2f%%"), ("Q aim median px", "q_px_median", 1, "%.0f"), ("Q within 50 px", "q_within_50px", 100, "%.0f%%"),
        ("exact steps", "exact_steps", 100, "%.1f%%"), ("exact, still steps", "still_exact", 100, "%.1f%%"), ("exact, moving steps", "moving_exact", 100, "%.1f%%")]
ROWS = [("LumineResearch/Lumine2 (base)", "base"), ("Halo-trained (ours)", "model")]
MID = "Avaterd/lumine2-1v1-runT-merged (before Halo)"
BASE_C, OURS_C = "#8a8f98", "#2563eb"


def mean(runs, who, key):
    return sum(r["models"][who][key] for r in runs) / len(runs)


def table(runs, mid):
    out = ["| model | " + " | ".join(c[0] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for name, who, rs in ((ROWS[0][0], "base", runs or mid), (MID, "model", mid), (ROWS[1][0], "model", runs)):
        out.append(f"| {name} | " + " | ".join((c[3] % (mean(rs, who, c[1]) * c[2])) if rs else "pending" for c in COLS) + " |")
    return "\n".join(out)


def panel(x, title, base, ours, fmt, top):
    """Two bars with their values on top; top is the axis maximum."""
    s = f'<text x="{x + 110}" y="24" text-anchor="middle" font-weight="600">{title}</text>'
    for k, (v, c, lab) in enumerate(((base, BASE_C, "base"), (ours, OURS_C, "ours"))):
        h = 170 * v / top; bx = x + 30 + k * 90
        s += (f'<rect x="{bx}" y="{220 - h:.1f}" width="70" height="{h:.1f}" rx="3" fill="{c}"/>'
              f'<text x="{bx + 35}" y="{212 - h:.1f}" text-anchor="middle">{fmt % v}</text>'
              f'<text x="{bx + 35}" y="240" text-anchor="middle" fill="#555">{lab}</text>')
    return s + f'<line x1="{x + 15}" y1="220" x2="{x + 205}" y2="220" stroke="#999"/>'


def chart(runs):
    if not runs: return "<p><em>Chart pending.</em></p>"
    ta = [mean(runs, w, "token_acc") * 100 for _, w in ROWS]; qp = [mean(runs, w, "q_px_median") for _, w in ROWS]
    return ('<svg viewBox="0 0 460 250" width="460" role="img" aria-label="Base vs ours: token accuracy and Q aim error" '
            'font-family="system-ui,sans-serif" font-size="13">'
            + panel(0, "Token accuracy (higher is better)", ta[0], ta[1], "%.1f%%", 100)
            + panel(230, "Q aim error, median px (lower is better)", qp[0], qp[1], "%.0f", max(qp) * 1.1) + "</svg>")


def main():
    args = sys.argv[1:]; mid = []
    if "--mid" in args: k = args.index("--mid"); mid = [args[k + 1]]; del args[k:k + 2]
    load = lambda ps: [r.get("heldout", r) for r in (json.loads(Path(p).read_text()) for p in ps)]   # eval.py nests by split when several are scored
    runs, mid = load(args), load(mid)
    md = (HERE.parent / "writeup.md").read_text().replace("{{TABLE}}", table(runs, mid))
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"]).replace("<p>{{CHART}}</p>", chart(runs))
    css = ("body{font:16px/1.55 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}"
           "table{border-collapse:collapse;display:block;overflow-x:auto}td,th{border:1px solid #ccc;padding:.3rem .6rem;text-align:left}"
           "code{background:#f3f3f3;padding:.1rem .25rem;border-radius:3px}pre{background:#f3f3f3;padding:.7rem;overflow-x:auto}pre code{padding:0}"
           "h1,h2{line-height:1.25}svg{max-width:100%;height:auto}")
    (HERE / "index.html").write_text('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n'
                                     "<title>Teaching Lumine2 to lane: Halo SFT on 1v1 League of Legends</title>\n<style>" + css + "</style></head><body>\n" + body + "\n</body></html>\n")
    print("index.html written", "with results from %d run(s)" % len(runs) if runs else "(results pending)")


if __name__ == "__main__":
    main()
