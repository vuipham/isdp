"""Figures for the paper and slides (figures/*.png)."""
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import ROOT, read_jsonl
from isdp.paper_ref import PAPER

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # Vietnamese decimal comma
C = {"paper": "#9aa0a6", "ours": "#1f6feb", "fix": "#d97706", "alt": "#16a34a"}


def recs(tag):
    p = os.path.join(ROOT, "results", tag, "records.jsonl")
    return read_jsonl(p) if os.path.exists(p) else []


# 1) convergence ---------------------------------------------------------------------------------
cp = next((os.path.join(ROOT, "results", f) for f in ("convergence_gpu1000.json", "convergence.json")
           if os.path.exists(os.path.join(ROOT, "results", f))), "")
if os.path.exists(cp):
    conv = json.load(open(cp))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for r in conv:
        lab = f"{'không định hướng' if r['mode'] == 'untargeted' else 'có định hướng'}, ε = {str(r['eps']).replace('.', ',')}, ảnh {r['file'][:6]}"
        ax[0].plot(r["losses"], lw=1.2, label=lab)
        s = sorted(int(k) for k in r["snap"])
        ax[1].plot(s, [r["snap"][str(k)]["textsim_ref"] for k in s], marker="o", ms=3, lw=1.2, label=lab)
    ax[0].set(xlabel="bước tối ưu", ylabel="hàm mất mát L", title="Hàm mất mát")
    ax[1].set(xlabel="bước tối ưu", ylabel="TS(ref, ŷ_adv)", title="Độ tương đồng chú thích với tham chiếu")
    ax[1].axhline(0.7, ls="--", c="k", lw=0.8)
    ax[0].yaxis.set_major_formatter(COMMA)
    ax[1].yaxis.set_major_formatter(COMMA)
    fig.legend(*ax[1].get_legend_handles_labels(), fontsize=7.5, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.06))
    fig.savefig(os.path.join(FIG, "convergence.png"))
    plt.close(fig)

# 2) CLIP score: paper vs ours (upstream metric) and corrected metric ---------------------------
for tag, mode in (("main_untargeted", "untargeted"), ("main_targeted", "targeted")):
    R = recs(tag)
    if not R:
        continue
    eps = sorted({r["eps"] for r in R})
    fig, ax = plt.subplots(figsize=(5.2, 3))
    xs = np.arange(len(eps))
    w = 0.2
    for i, (lab, vals, col, hatch) in enumerate([
        ("Bài gốc – No Attack", [PAPER[mode][e][0] for e in eps], C["paper"], ""),
        ("Bài gốc – Attack", [PAPER[mode][e][2] for e in eps], C["paper"], "//"),
        ("Tái lập – No Attack", [np.mean([r["clip_up_before"] for r in R if r["eps"] == e]) for e in eps], C["ours"], ""),
        ("Tái lập – Attack", [np.mean([r["clip_up_after"] for r in R if r["eps"] == e]) for e in eps], C["ours"], "//"),
    ]):
        errs = None
        if "Tái lập" in lab:
            key = "clip_up_before" if "No" in lab else "clip_up_after"
            errs = [np.std([r[key] for r in R if r["eps"] == e], ddof=1) for e in eps]
        ax.bar(xs + (i - 1.5) * w, vals, w, color=col, hatch=hatch, edgecolor="white", yerr=errs,
               capsize=2, label=lab, alpha=0.95 if "Tái" in lab else 0.7)
    ax.set_xticks(xs, [f"ε = {str(e).replace('.', ',')}" for e in eps])
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_ylabel("CLIP score")
    ax.set_title(f"Bảng 1 ({'không định hướng' if mode == 'untargeted' else 'có định hướng'})")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.savefig(os.path.join(FIG, f"table1_{mode}.png"))
    plt.close(fig)

# 3) success rate vs eps for main + extensions ---------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3))
for tag, lab, col, key, thr, ge in [
    ("main_untargeted", "Không định hướng (pooler)", C["ours"], "ts_orig_adv", 0.7, False),
    ("main_targeted", "Có định hướng (pooler)", C["fix"], "ts_target_adv", 0.9, True),
    ("ext_tokens_untargeted", "E1: không định hướng (token)", C["alt"], "ts_orig_adv", 0.7, False),
    ("ext_surrogate_untargeted", "E2: encoder in21k công khai", "#7c3aed", "ts_orig_adv", 0.7, False),
    ("ext_tokens_targeted", "E1: có định hướng (token)", "#dc2626", "ts_target_adv", 0.9, True),
    ("ctrl_steps100_untargeted", "100 bước: không định hướng", "#94a3b8", "ts_orig_adv", 0.7, False),
    ("ctrl_steps100_targeted", "100 bước: có định hướng", "#fbbf24", "ts_target_adv", 0.9, True),
]:
    R = recs(tag)
    if not R:
        continue
    eps = sorted({r["eps"] for r in R})
    sr = [np.mean([(r[key] >= thr) if ge else (r[key] < thr) for r in R if r["eps"] == e]) * 100 for e in eps]
    ax.plot(eps, sr, marker="o", color=col, label=lab)
ax.set(xlabel="ε (không gian chuẩn hoá)", ylabel="Tỷ lệ thành công (%)", ylim=(-3, 103))
ax.xaxis.set_major_formatter(COMMA)
ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.savefig(os.path.join(FIG, "success_rate.png"))
plt.close(fig)

# 4) qualitative examples ------------------------------------------------------------------------
for tag, mode in (("main_untargeted", "untargeted"), ("main_targeted", "targeted")):
    R = [r for r in recs(tag) if r["eps"] == 0.05]
    if not R:
        continue
    R = sorted(R, key=lambda r: r["ts_orig_adv"] if mode == "untargeted" else -r["ts_target_adv"])[:3]
    ncol = 2 if mode == "untargeted" else 3
    fig, axes = plt.subplots(len(R), ncol, figsize=(2.4 * ncol, 2.7 * len(R)))
    for row, r in zip(np.atleast_2d(axes), R):
        name = r["file"].replace(".jpg", ".png")
        ims = [(Image.open(os.path.join(ROOT, "results", tag, "orig", name)), f"(Gốc) {r['pred_orig']}")]
        if mode == "targeted":
            ims.append((Image.open(os.path.join(ROOT, "data/subset/images", r["target_file"])).resize((224, 224)),
                        f"(Đích) {r['target_pred']}"))
        ims.append((Image.open(os.path.join(ROOT, "results", tag, "eps0.05", name)), f"(Đối kháng) {r['pred_adv_png']}"))
        for a, (im, t) in zip(row, ims):
            a.imshow(im)
            a.set_axis_off()
            a.set_title(textwrap.fill(t, 32), fontsize=7.5)
    fig.savefig(os.path.join(FIG, f"examples_{mode}.png"))
    plt.close(fig)
print("figures:", sorted(os.listdir(FIG)))
