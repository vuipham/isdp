"""Build the evaluation subsets with the paper's CLIP filter (tau = 0.7).

For every seed s: shuffle the shard with seed s, draw ONE random ground-truth caption per image
(upstream iterates over a caption-level CSV with shuffle=True), caption the image with ViT-GPT2 and
keep it iff CS(CLIP(y_pred), CLIP(y_gt)) >= 0.7 and len(y_gt) <= 76 characters (upstream check).
The first K kept images are the attack sources; the next K are the targets for the targeted attack.
Images are disjoint across seeds.
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import ROOT, Clip, load_captioner, load_flickr_rows, pil_from_bytes, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--tau", type=float, default=0.7)
args = ap.parse_args()

rows = list(load_flickr_rows())
cap, clip = load_captioner(), Clip()
img_dir = os.path.join(ROOT, "data/subset/images")
os.makedirs(img_dir, exist_ok=True)
used = set()
for seed in args.seeds:
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    kept, stats = [], {"seen": 0, "skip_len": 0, "skip_tau": 0}
    for i in order:
        r = rows[i]
        if r["img_id"] in used:
            continue
        gt = rng.choice(r["captions"])
        stats["seen"] += 1
        if len(gt) > 76:
            stats["skip_len"] += 1
            continue
        img = pil_from_bytes(r["jpeg"])
        pred = cap.caption(cap.to_tensor(img))[0]
        cos = clip.text_sim([pred], [gt])[0]
        if cos < args.tau:
            stats["skip_tau"] += 1
            continue
        with open(os.path.join(img_dir, r["filename"]), "wb") as f:  # original bytes, no re-encode
            f.write(r["jpeg"])
        kept.append({"img_id": r["img_id"], "filename": r["filename"], "gt": gt, "pred": pred,
                     "cos_pred_gt": round(cos, 4)})
        used.add(r["img_id"])
        print(f"[seed {seed}] {len(kept):2d}/{2 * args.k}  cos={cos:.3f}  pred='{pred}'  gt='{gt}'", flush=True)
        if len(kept) == 2 * args.k:
            break
    stats["pass_rate"] = round(len(kept) / max(1, stats["seen"] - stats["skip_len"]), 4)
    save_json({"seed": seed, "k": args.k, "tau": args.tau, "stats": stats,
               "sources": kept[:args.k], "targets": kept[args.k:]},
              os.path.join(ROOT, f"data/subset/seed{seed}.json"))
    print(f"[seed {seed}] stats {stats}", flush=True)
