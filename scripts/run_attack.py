"""Run the attack on the prepared subsets and log one JSON record per (image, eps).

Every record contains the captions (float tensor = upstream evaluation, PNG = realistic 8-bit
image), the upstream CLIP score (as computed in the original code), the corrected CLIP scores,
caption-change metrics and imperceptibility metrics. Re-running with the same --tag resumes.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import (ROOT, Clip, append_jsonl, attack, from_png_image, load_captioner,
                       load_surrogate_encoder, pil_from_bytes, psnr_ssim, read_jsonl, seed_all,
                       to_png_image)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--mode", choices=["untargeted", "targeted"], required=True)
ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--feature", choices=["pooler", "tokens"], default="pooler")
ap.add_argument("--encoder", choices=["victim", "surrogate"], default="victim")
ap.add_argument("--limit", type=int, default=None, help="images per seed (default: all)")
args = ap.parse_args()

out_dir = os.path.join(ROOT, "results", args.tag)
rec_path = os.path.join(out_dir, "records.jsonl")
done = {(r["seed"], r["file"], r["eps"]) for r in read_jsonl(rec_path)} if os.path.exists(rec_path) else set()
os.makedirs(os.path.join(out_dir, "orig"), exist_ok=True)
import transformers
from isdp.core import DEVICE
json.dump({**vars(args), "device": DEVICE, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
           "threads": torch.get_num_threads() if DEVICE == "cpu" else None},
          open(os.path.join(out_dir, "config.json"), "w"), indent=2)

cap, clip = load_captioner(), Clip()
enc = cap.encoder if args.encoder == "victim" else load_surrogate_encoder()
img_dir = os.path.join(ROOT, "data/subset/images")
load = lambda e: cap.to_tensor(pil_from_bytes(open(os.path.join(img_dir, e["filename"]), "rb").read()))

for seed in args.seeds:
    sub = json.load(open(os.path.join(ROOT, f"data/subset/seed{seed}.json")))
    pairs = list(zip(sub["sources"], sub["targets"]))[: args.limit]
    for src, tgt in pairs:
        x = load(src)
        orig_png = to_png_image(x)
        orig_png.save(os.path.join(out_dir, "orig", src["filename"].replace(".jpg", ".png")))
        targeted = args.mode == "targeted"
        x_tgt = load(tgt) if targeted else None
        for eps in args.eps:
            if (seed, src["filename"], eps) in done:
                continue
            seed_all(seed)
            r = attack(enc, x, x_tgt if targeted else x, targeted=targeted, eps=eps,
                       steps=args.steps, feature=args.feature)
            adv_png = to_png_image(r.x_adv)
            d = os.path.join(out_dir, f"eps{eps}")
            os.makedirs(d, exist_ok=True)
            adv_png.save(os.path.join(d, src["filename"].replace(".jpg", ".png")))

            pred_orig = cap.caption(x)[0]
            pred_adv_float = cap.caption(r.x_adv)[0]
            pred_adv_png = cap.caption(from_png_image(adv_png))[0]
            ref = tgt["pred"] if targeted else pred_orig

            # --- upstream CLIP score (CLIP fed the ViT-normalised tensor) ---------------------
            if targeted:  # upstream: mean over [target, source] images vs their GT captions
                up_before = sum(clip.score_upstream(torch.cat([x_tgt, x]), [tgt["gt"], src["gt"]])) / 2
            else:
                up_before = clip.score_upstream(x, [src["gt"]])[0]
            up_after = clip.score_upstream(r.x_adv, [pred_adv_float])[0]
            # --- corrected CLIP scores (CLIP's own preprocessing on 8-bit images) --------------
            s_x_gt, s_x_orig, s_adv_adv, s_x_adv = clip.score(
                [orig_png, orig_png, adv_png, orig_png], [src["gt"], pred_orig, pred_adv_png, pred_adv_png])
            ts_orig_adv, ts_ref_adv = clip.text_sim([pred_orig, ref], [pred_adv_png, pred_adv_png])
            psnr, ssim = psnr_ssim(orig_png, adv_png)
            linf = int(np.abs(np.asarray(orig_png, dtype=int) - np.asarray(adv_png, dtype=int)).max())

            rec = {
                "tag": args.tag, "mode": args.mode, "feature": args.feature, "encoder": args.encoder,
                "seed": seed, "file": src["filename"], "eps": eps, "steps": args.steps,
                "gt": src["gt"], "pred_orig": pred_orig, "pred_adv_float": pred_adv_float,
                "pred_adv_png": pred_adv_png, "target_file": tgt["filename"] if targeted else None,
                "target_pred": tgt["pred"] if targeted else None,
                "clip_up_before": up_before, "clip_up_after": up_after,
                "clip_x_gt": s_x_gt, "clip_x_orig": s_x_orig, "clip_adv_advcap": s_adv_adv,
                "clip_x_advcap": s_x_adv, "ts_orig_adv": ts_orig_adv, "ts_target_adv": ts_ref_adv,
                "changed": pred_adv_png != pred_orig, "float_png_same": pred_adv_float == pred_adv_png,
                "exact_target": targeted and pred_adv_png == tgt["pred"],
                "linf_255": linf, "psnr": psnr, "ssim": ssim,
                "final_loss": r.losses[-1], "loss_at": {k: r.losses[k - 1] for k in (10, 25, 50, 100, 200) if k <= len(r.losses)},
                "lr_final": r.lr_final, "seconds": r.seconds,
            }
            append_jsonl(rec, rec_path)
            print(f"[{args.tag}] seed={seed} eps={eps} {src['filename']} {r.seconds:.0f}s | "
                  f"'{pred_orig}' -> '{pred_adv_png}'" + (f" (target '{tgt['pred']}')" if targeted else ""), flush=True)
