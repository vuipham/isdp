"""Post-hoc evaluation of saved adversarial PNGs (no new optimisation, cheap).

(a) Claim C4 / Hugging Face substitute: caption the same adversarial PNGs with the checkpoint cited
    in the paper (nlpconnect/vit-gpt2-image-captioning, run LOCALLY - the assignment forbids
    testing third-party services).
(b) Extension E3: input-transformation defences applied to both the clean and the adversarial image
    (JPEG q=75/50, Gaussian blur sigma=1, 0.5x down/up-sampling) - does the attack survive?
"""
import argparse
import io
import os
import sys

from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import (CAPTIONER, CAPTIONER_HF, ROOT, Clip, append_jsonl, from_png_image,
                       load_captioner, read_jsonl)


def jpeg(q):
    def f(img):
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=q)
        return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return f


TRANSFORMS = {
    "none": lambda im: im,
    "jpeg75": jpeg(75),
    "jpeg50": jpeg(50),
    "blur1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
    "resize0.5": lambda im: im.resize((112, 112), Image.BILINEAR).resize((224, 224), Image.BILINEAR),
}

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--eps", type=float, nargs="+", default=None)
args = ap.parse_args()

clip = Clip()
models = {"victim": load_captioner(CAPTIONER), "hf_ckpt": load_captioner(CAPTIONER_HF)}
for tag in args.tags:
    out = os.path.join(ROOT, "results", tag, "transfer.jsonl")
    done = {(r["seed"], r["file"], r["eps"], r["model"], r["transform"]) for r in read_jsonl(out)} if os.path.exists(out) else set()
    for rec in read_jsonl(os.path.join(ROOT, "results", tag, "records.jsonl")):
        if args.eps and rec["eps"] not in args.eps:
            continue
        name = rec["file"].replace(".jpg", ".png")
        clean = Image.open(os.path.join(ROOT, "results", tag, "orig", name)).convert("RGB")
        adv = Image.open(os.path.join(ROOT, "results", tag, f"eps{rec['eps']}", name)).convert("RGB")
        for mname, cap in models.items():
            tlist = TRANSFORMS if mname == "victim" else {"none": TRANSFORMS["none"]}
            for tname, tf in tlist.items():
                key = (rec["seed"], rec["file"], rec["eps"], mname, tname)
                if key in done:
                    continue
                c_clean = cap.caption(from_png_image(tf(clean)))[0]
                c_adv = cap.caption(from_png_image(tf(adv)))[0]
                ref = rec["target_pred"] if rec["mode"] == "targeted" else c_clean
                ts_clean_adv, ts_ref_adv = clip.text_sim([c_clean, ref], [c_adv, c_adv])
                row = {"tag": tag, "mode": rec["mode"], "seed": rec["seed"], "file": rec["file"],
                       "eps": rec["eps"], "model": mname, "transform": tname,
                       "cap_clean": c_clean, "cap_adv": c_adv, "ts_clean_adv": ts_clean_adv,
                       "ts_ref_adv": ts_ref_adv, "clean_unchanged": c_clean == rec["pred_orig"],
                       "clip_clean_capclean": clip.score([clean], [c_clean])[0],
                       "clip_clean_capadv": clip.score([clean], [c_adv])[0]}
                append_jsonl(row, out)
                print(f"[{tag}] eps={rec['eps']} {mname}/{tname}: '{c_clean}' | '{c_adv}'", flush=True)
