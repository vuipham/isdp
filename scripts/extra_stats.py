"""Extra analyses on the saved records/images (no new attacks): results/extra_stats.json

* success on the float tensor (upstream evaluation) vs on the 8-bit PNG
* fraction of pixels whose perturbation sits on the l_inf bound (is eps active?)
* paired Wilcoxon tests (extensions and controls vs baseline, same images)
* cost of input-transformation defences on clean images (caption drift)
* are the two ViT-GPT2 checkpoints identical? (claim C4)
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import CAPTIONER, CAPTIONER_HF, ROOT, Clip, read_jsonl

R = lambda t: read_jsonl(os.path.join(ROOT, "results", t, "records.jsonl"))
clip = Clip()
out = {}

# 1) float vs PNG ------------------------------------------------------------------------------
for tag in ("main_untargeted", "main_targeted"):
    rs = R(tag)
    refs = [r["target_pred"] if r["mode"] == "targeted" else r["pred_orig"] for r in rs]
    ts_float = clip.text_sim(refs, [r["pred_adv_float"] for r in rs])
    by = defaultdict(lambda: defaultdict(list))
    for r, tf in zip(rs, ts_float):
        ok_f = tf < 0.7 if r["mode"] == "untargeted" else tf >= 0.9
        ok_p = r["ts_orig_adv"] < 0.7 if r["mode"] == "untargeted" else r["ts_target_adv"] >= 0.9
        by[r["eps"]]["float"].append(ok_f)
        by[r["eps"]]["png"].append(ok_p)
        if r["mode"] == "targeted":
            by[r["eps"]]["exact_float"].append(r["pred_adv_float"] == r["target_pred"])
            by[r["eps"]]["exact_png"].append(r["exact_target"])
    out[f"{tag}_float_vs_png"] = {e: {k: float(np.mean(v)) for k, v in d.items()} for e, d in sorted(by.items())}

# 2) is the l_inf bound active? ------------------------------------------------------------------
for tag in ("main_untargeted", "main_targeted"):
    res = {}
    for eps in (0.05, 0.1, 0.2, 0.3):
        bound = eps * 0.5 * 255  # normalised eps -> pixel units
        at, mean_abs, l2 = [], [], []
        for r in R(tag):
            if r["eps"] != eps:
                continue
            n = r["file"].replace(".jpg", ".png")
            o = np.asarray(Image.open(os.path.join(ROOT, "results", tag, "orig", n)), dtype=float)
            a = np.asarray(Image.open(os.path.join(ROOT, "results", tag, f"eps{eps}", n)), dtype=float)
            d = np.abs(a - o)
            at.append(float((d >= np.floor(bound) - 0.5).mean()))
            mean_abs.append(float(d.mean()))
            l2.append(float(np.sqrt(((d / 255) ** 2).sum())))
        res[eps] = {"bound_255": bound, "frac_pixels_at_bound": float(np.mean(at)),
                    "mean_abs_255": float(np.mean(mean_abs)), "l2_pixels01": float(np.mean(l2)),
                    "linf_max_255": max(r["linf_255"] for r in R(tag) if r["eps"] == eps)}
    out[f"{tag}_perturbation"] = res

# 3) paired tests ----------------------------------------------------------------------------------
def paired(tag, base, key):
    b = {(r["seed"], r["file"], r["eps"]): r for r in R(base)}
    res = {}
    for eps in sorted({r["eps"] for r in R(tag)}):
        pairs = [(b[(r["seed"], r["file"], r["eps"])][key], r[key]) for r in R(tag)
                 if r["eps"] == eps and (r["seed"], r["file"], r["eps"]) in b]
        x, y = np.array(pairs).T
        p = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
        res[eps] = {"n": len(pairs), "base_mean": float(x.mean()), "variant_mean": float(y.mean()), "p_wilcoxon": p}
    return res

out["tests"] = {
    "E1_untargeted_clip_x_advcap": paired("ext_tokens_untargeted", "main_untargeted", "clip_x_advcap"),
    "E1_untargeted_ts": paired("ext_tokens_untargeted", "main_untargeted", "ts_orig_adv"),
    "E1_untargeted_psnr": paired("ext_tokens_untargeted", "main_untargeted", "psnr"),
    "E1_targeted_ts": paired("ext_tokens_targeted", "main_targeted", "ts_target_adv"),
    "E1_targeted_psnr": paired("ext_tokens_targeted", "main_targeted", "psnr"),
    "E2_ts": paired("ext_surrogate_untargeted", "main_untargeted", "ts_orig_adv"),
    "E2_clip_x_advcap": paired("ext_surrogate_untargeted", "main_untargeted", "clip_x_advcap"),
    "steps100_untargeted_ts": paired("ctrl_steps100_untargeted", "main_untargeted", "ts_orig_adv"),
    "steps100_targeted_ts": paired("ctrl_steps100_targeted", "main_targeted", "ts_target_adv"),
    "steps100_untargeted_psnr": paired("ctrl_steps100_untargeted", "main_untargeted", "psnr"),
    "cpu_vs_gpu_ts": paired("cpu_steps100_untargeted", "ctrl_steps100_untargeted", "ts_orig_adv"),
}

# 4) defence cost on clean images -----------------------------------------------------------------
T = read_jsonl(os.path.join(ROOT, "results/main_untargeted/transfer.jsonl"))
seen, drift = set(), defaultdict(list)
orig = {(r["seed"], r["file"]): r["pred_orig"] for r in R("main_untargeted")}
rows = [t for t in T if t["model"] == "victim" and (t["seed"], t["file"], t["transform"]) not in seen
        and not seen.add((t["seed"], t["file"], t["transform"]))]
ts = clip.text_sim([orig[(t["seed"], t["file"])] for t in rows], [t["cap_clean"] for t in rows])
for t, s in zip(rows, ts):
    drift[t["transform"]].append(s)
out["defence_clean_drift"] = {k: {"mean_ts_vs_orig": float(np.mean(v)), "frac_semantic_change": float(np.mean(np.array(v) < 0.7)),
                                  "n": len(v)} for k, v in drift.items()}

# 5) checkpoints identical? -----------------------------------------------------------------------
from transformers import VisionEncoderDecoderModel  # noqa: E402
a = VisionEncoderDecoderModel.from_pretrained(CAPTIONER).state_dict()
b = VisionEncoderDecoderModel.from_pretrained(CAPTIONER_HF).state_dict()
common = set(a) & set(b)
diff = [k for k in common if a[k].shape != b[k].shape or not bool((a[k] == b[k]).all())]
out["checkpoints"] = {"n_tensors": len(common), "only_one_side": len(set(a) ^ set(b)), "n_different": len(diff),
                      "different_examples": sorted(diff)[:5],
                      "encoder_different": sum(k.startswith("encoder.") for k in diff),
                      "decoder_different": sum(k.startswith("decoder.") for k in diff)}
for tag in ("main_untargeted", "main_targeted"):
    T = read_jsonl(os.path.join(ROOT, "results", tag, "transfer.jsonl"))
    v = {(t["seed"], t["file"], t["eps"]): t["cap_adv"] for t in T if t["model"] == "victim" and t["transform"] == "none"}
    h = {(t["seed"], t["file"], t["eps"]): t["cap_adv"] for t in T if t["model"] == "hf_ckpt"}
    out["checkpoints"][f"{tag}_same_adv_caption"] = float(np.mean([v[k].lower() == h[k].lower() for k in v]))

json.dump(out, open(os.path.join(ROOT, "results/extra_stats.json"), "w"), indent=2)
print(json.dumps(out, indent=1)[:6000])
