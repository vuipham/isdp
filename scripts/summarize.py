"""Aggregate all records into the tables used in the paper (results/summary.md + summary.json).

mean ± std are over images (pooled over the 3 seeds), as in Table 1 of the paper;
"seed-sd" is the std of the 3 per-seed means (sampling variability of the subset).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import ROOT, read_jsonl
from isdp.paper_ref import PAPER

TAU_UNT, TAU_TGT = 0.7, 0.9


def ms(v, d=3):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}"


def seed_sd(recs, key):
    by = defaultdict(list)
    for r in recs:
        by[r["seed"]].append(float(r[key]))
    m = [np.mean(v) for v in by.values()]
    return float(np.std(m, ddof=1)) if len(m) > 1 else 0.0


def rate(xs):
    xs = list(xs)
    return f"{100 * np.mean(xs):.1f}% ({sum(xs)}/{len(xs)})"


def success(r):
    if r["mode"] == "untargeted":
        return r["ts_orig_adv"] < TAU_UNT
    return r["ts_target_adv"] >= TAU_TGT


def same(R, B):
    bm = {(r["seed"], r["file"]): r["pred_adv_png"] for r in B}
    return rate(r["pred_adv_png"] == bm[(r["seed"], r["file"])] for r in R if (r["seed"], r["file"]) in bm)


def load(tag):
    p = os.path.join(ROOT, "results", tag, "records.jsonl")
    return read_jsonl(p) if os.path.exists(p) else []


def group(recs):
    g = defaultdict(list)
    for r in recs:
        g[r["eps"]].append(r)
    return dict(sorted(g.items()))


lines, js = [], {}
out = lines.append

for tag, mode in (("main_untargeted", "untargeted"), ("main_targeted", "targeted")):
    recs = load(tag)
    if not recs:
        continue
    G = group(recs)
    out(f"\n## {tag}: paper metric (upstream CLIP computation) vs paper Table 1\n")
    out("| eps | paper No Attack | paper Our Attack | ours No Attack | ours Our Attack | Δ ours | n | seed-sd (after) |")
    out("|---|---|---|---|---|---|---|---|")
    for eps, rs in G.items():
        p = PAPER[mode].get(eps)
        b = [r["clip_up_before"] for r in rs]
        a = [r["clip_up_after"] for r in rs]
        out(f"| {eps} | {p[0]:.3f} ± {p[1]:.3f} | {p[2]:.3f} ± {p[3]:.3f} | {ms(b)} | {ms(a)} | "
            f"{np.mean(a) - np.mean(b):+.3f} | {len(rs)} | {seed_sd(rs, 'clip_up_after'):.3f} |" if p else "")
        js.setdefault(tag, {})[eps] = {"up_before": [np.mean(b), np.std(b, ddof=1)],
                                       "up_after": [np.mean(a), np.std(a, ddof=1)], "n": len(rs)}
    out(f"\n## {tag}: corrected metrics (CLIP preprocessing on 8-bit PNG)\n")
    if mode == "untargeted":
        out("| eps | CLIP(x, y_gt) | CLIP(x_adv, ŷ_adv) | CLIP(x, ŷ_adv) | caption changed | success (TS<0.7) | PSNR dB | SSIM | L∞/255 |")
    else:
        out("| eps | CLIP(x, y_gt) | CLIP(x_adv, ŷ_adv) | CLIP(x, ŷ_adv) | exact target | success (TS≥0.9) | PSNR dB | SSIM | L∞/255 |")
    out("|---|---|---|---|---|---|---|---|---|")
    for eps, rs in G.items():
        mid = rate(r["changed"] for r in rs) if mode == "untargeted" else rate(r["exact_target"] for r in rs)
        out(f"| {eps} | {ms([r['clip_x_gt'] for r in rs])} | {ms([r['clip_adv_advcap'] for r in rs])} | "
            f"{ms([r['clip_x_advcap'] for r in rs])} | {mid} | {rate(success(r) for r in rs)} | "
            f"{ms([r['psnr'] for r in rs], 1)} | {ms([r['ssim'] for r in rs])} | {np.mean([r['linf_255'] for r in rs]):.0f} |")
        js[tag][eps].update({
            "clip_x_gt": float(np.mean([r['clip_x_gt'] for r in rs])),
            "clip_adv_advcap": float(np.mean([r['clip_adv_advcap'] for r in rs])),
            "clip_x_advcap": float(np.mean([r['clip_x_advcap'] for r in rs])),
            "success": float(np.mean([success(r) for r in rs])),
            "psnr": float(np.mean([r['psnr'] for r in rs])), "ssim": float(np.mean([r['ssim'] for r in rs])),
            "float_png_agree": float(np.mean([r['float_png_same'] for r in rs])),
            "seconds": float(np.mean([r['seconds'] for r in rs]))})
    out(f"\nFloat-tensor vs 8-bit-PNG caption agreement: " +
        ", ".join(f"eps {e}: {rate(r['float_png_same'] for r in rs)}" for e, rs in G.items()))

# ---- extensions E1 (feature) & E2 (surrogate), compared on the same images / eps -------------
base = group(load("main_untargeted"))
ext = [("ext_tokens_untargeted", "E1: loss on last_hidden_state (decoder input) instead of pooler", "main_untargeted"),
       ("ext_tokens_targeted", "E1 targeted: last_hidden_state", "main_targeted"),
       ("ext_surrogate_untargeted", "E2: public ViT-in21k surrogate encoder (no access to fine-tuned encoder)", "main_untargeted"),
       ("ctrl_steps100_untargeted", "Control: 100 instead of 1000 steps, untargeted (GPU)", "main_untargeted"),
       ("ctrl_steps100_targeted", "Control: 100 instead of 1000 steps, targeted (GPU)", "main_targeted"),
       ("cpu_steps100_untargeted", "Control: same 100-step config on CPU vs GPU (hardware sensitivity)", "ctrl_steps100_untargeted")]
for tag, title, btag in ext:
    recs = load(tag)
    if not recs:
        continue
    bG = group(load(btag))
    out(f"\n## {title}\n")
    out("| eps | variant | n | success | CLIP(x, ŷ_adv) | TS(ref, ŷ_adv) | PSNR dB | paper CLIP after | same caption as baseline |")
    out("|---|---|---|---|---|---|---|---|---|")
    for eps, rs in group(recs).items():
        files = {(r["seed"], r["file"]) for r in rs}
        b = [r for r in bG.get(eps, []) if (r["seed"], r["file"]) in files]
        for name, R in ((f"baseline ({btag})", b), (tag, rs)):
            if not R:
                continue
            key = "ts_orig_adv" if R[0]["mode"] == "untargeted" else "ts_target_adv"
            out(f"| {eps} | {name} | {len(R)} | {rate(success(r) for r in R)} | "
                f"{ms([r['clip_x_advcap'] for r in R])} | {ms([r[key] for r in R])} | {ms([r['psnr'] for r in R], 1)} | "
                f"{ms([r['clip_up_after'] for r in R])} | {same(R, b) if R is rs else '—'} |")
            js.setdefault(tag, {}).setdefault(eps, {})[name] = float(np.mean([success(r) for r in R]))

# ---- E3 + C4: transfer to the paper's checkpoint and input-transformation defences ----------
for tag in ("main_untargeted", "main_targeted"):
    p = os.path.join(ROOT, "results", tag, "transfer.jsonl")
    if not os.path.exists(p):
        continue
    T = read_jsonl(p)
    out(f"\n## {tag}: transfer (C4) and input-transformation defences (E3) — attack success rate\n")
    combos = sorted({(t["model"], t["transform"]) for t in T}, key=lambda m: (m[0] != "victim", m[1] != "none", m[1]))
    eps_list = sorted({t["eps"] for t in T})
    out("| model / transform | " + " | ".join(f"eps {e}" for e in eps_list) + " | clean caption kept |")
    out("|---|" + "---|" * (len(eps_list) + 1))
    for m, tf in combos:
        cells = []
        for e in eps_list:
            rs = [t for t in T if t["model"] == m and t["transform"] == tf and t["eps"] == e]
            ok = [(t["ts_ref_adv"] < TAU_UNT) if t["mode"] == "untargeted" else (t["ts_ref_adv"] >= TAU_TGT) for t in rs]
            cells.append(rate(ok))
            js.setdefault(f"{tag}_transfer", {}).setdefault(f"{m}/{tf}", {})[e] = float(np.mean(ok))
        rs = [t for t in T if t["model"] == m and t["transform"] == tf]
        uniq = {(t["seed"], t["file"]): t["clean_unchanged"] for t in rs}
        out(f"| {m} / {tf} | " + " | ".join(cells) + f" | {rate(uniq.values())} |")

open(os.path.join(ROOT, "results/summary.md"), "w").write("\n".join(l for l in lines if l is not None) + "\n")
json.dump(js, open(os.path.join(ROOT, "results/summary.json"), "w"), indent=2, default=float)
print("\n".join(lines))
