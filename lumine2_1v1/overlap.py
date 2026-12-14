"""Train / eval overlap check for convert.py's rows: sessions, exact frame duplicates (SHA-1 of the JPEG bytes) and near
duplicates: for each eval frame the nearest train frame by RMS difference of 64x36 grey thumbnails (0-255 scale; on
the GPU when there is one), counted as a near duplicate below --near grey levels.
  python overlap.py DATA [--train train] [--eval heldout] [--near 3]"""
import argparse, glob, hashlib, io, sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def hashes(path):
    out = []
    for r in pq.read_table(path, columns=["id", "images"]).to_pylist():
        for k, im in enumerate(r["images"]):
            b = im["bytes"]; g = Image.open(io.BytesIO(b)); g.draft("L", (160, 90))
            th = np.asarray(g.convert("L").resize((64, 36), Image.BILINEAR), dtype=np.uint8).ravel()
            out.append((r["id"], k, hashlib.sha1(b).hexdigest(), th))
    return out


def load(data, split, pool):
    files = sorted(glob.glob(f"{data}/{split}/*.parquet"))
    if not files: sys.exit(f"no {data}/{split}/*.parquet")
    return [h for part in pool.imap(hashes, files) for h in part]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--train", default="train"); ap.add_argument("--eval", default="heldout")
    ap.add_argument("--near", type=float, default=3.0)
    ap.add_argument("--list", help="write the ids of eval rows holding a near-duplicate frame here")
    a = ap.parse_args()
    with Pool(16) as pool:
        tr, ev = load(a.data, a.train, pool), load(a.data, a.eval, pool)
    sess = lambda rows: {r[0].rsplit("/", 2)[0] for r in rows}
    st, se = sess(tr), sess(ev)
    print(f"{a.train}: {len(tr)} frames from {len(st)} sessions; {a.eval}: {len(ev)} frames from {len(se)} sessions ({', '.join(sorted(se))})")
    print(f"sessions in both: {sorted(st & se) or 'none'}")
    exact = {h[2] for h in tr} & {h[2] for h in ev}
    print(f"exact duplicate frames across the splits: {len(exact)}")
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = torch.tensor(np.stack([h[3] for h in tr]), dtype=torch.float32, device=dev); tn = (T * T).sum(1)
    E = torch.tensor(np.stack([h[3] for h in ev]), dtype=torch.float32, device=dev); dim = T.shape[1]; best = []
    for c in range(0, len(E), 1024):
        e = E[c:c + 1024]; d = (e * e).sum(1, keepdim=True) + tn[None] - 2 * e @ T.T
        best.append((d.min(1).values.clamp_min(0) / dim).sqrt().cpu())
    best = torch.cat(best).numpy()
    near = int((best < a.near).sum())
    q = np.percentile(best, [0, 1, 5, 50])
    print(f"nearest {a.train} frame, RMS grey-level difference: min {q[0]:.1f}, 1% {q[1]:.1f}, 5% {q[2]:.1f}, median {q[3]:.1f}")
    print(f"near-duplicate {a.eval} frames (RMS < {a.near:g} grey levels): {near} of {len(ev)} = {near / len(ev):.2%}")
    rows = sorted({ev[k][0] for k in np.flatnonzero(best < a.near)}); n_rows = len({h[0] for h in ev})
    print(f"{a.eval} rows holding such a frame: {len(rows)} of {n_rows}")
    if a.list: Path(a.list).write_text("\n".join(rows) + "\n")
    examples = [f"{ev[k][0]} frame {ev[k][1]} (RMS {best[k]:.1f})" for k in np.argsort(best)[:min(5, near)]]
    for e in examples: print("  e.g.", e)


if __name__ == "__main__":
    main()
