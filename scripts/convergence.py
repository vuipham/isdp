"""Convergence probe: how many optimisation steps does the attack really need?

Runs the faithful attack for --steps steps on a few images and records the loss curve and the
caption of the adversarial image at intermediate steps. Used to justify the reduced step budget
(the paper uses 1000 epochs; one step costs ~1 s on our CPU).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import (ROOT, Clip, attack, load_captioner, pil_from_bytes, save_json, seed_all,
                       to_png_image, from_png_image)

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.3])
ap.add_argument("--out", default="convergence.json")
args = ap.parse_args()
seed_all(0)
snaps = tuple(s for s in (10, 25, 50, 75, 100, 150, 200, 250, 300, 500, 1000) if s <= args.steps)
cap, clip = load_captioner(), Clip()
sub = json.load(open(os.path.join(ROOT, "data/subset/seed0.json")))
load = lambda e: cap.to_tensor(pil_from_bytes(open(os.path.join(ROOT, "data/subset/images", e["filename"]), "rb").read()))

out = []
jobs = [("untargeted", e, None, eps) for e in sub["sources"][:args.n] for eps in args.eps]
jobs += [("targeted", sub["sources"][0], sub["targets"][0], 0.05)]
for mode, src, tgt, eps in jobs:
    x = load(src)
    x_ref = load(tgt) if tgt else x
    r = attack(cap.encoder, x, x_ref, targeted=tgt is not None, eps=eps, steps=args.steps, snapshot_at=snaps)
    rec = {"mode": mode, "file": src["filename"], "eps": eps, "orig_pred": src["pred"],
           "target_pred": tgt["pred"] if tgt else None, "seconds": r.seconds,
           "s_per_step": r.seconds / args.steps, "lr_final": r.lr_final, "losses": r.losses, "snap": {}}
    for s, xa in r.snapshots.items():
        c_float = cap.caption(xa)[0]
        c_png = cap.caption(from_png_image(to_png_image(xa)))[0]
        ref = rec["target_pred"] or rec["orig_pred"]
        rec["snap"][s] = {"cap_float": c_float, "cap_png": c_png,
                          "textsim_ref": round(clip.text_sim([c_png], [ref])[0], 4)}
    print(json.dumps({k: v for k, v in rec.items() if k != "losses"}, ensure_ascii=False), flush=True)
    out.append(rec)
save_json(out, os.path.join(ROOT, "results", args.out))
