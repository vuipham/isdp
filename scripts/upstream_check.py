"""Equivalence check: patched upstream code vs. our port (isdp/core.py).

Runs the minimally patched upstream scripts (patches/upstream_cpu.patch) for a few epochs on one
image (untargeted) and one pair (targeted), then runs our port on the same inputs and compares the
per-epoch loss trajectories and the final captions.
"""
import ast
import json
import os
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import ROOT, attack, load_captioner, pil_from_bytes, save_json

EPOCHS, EPS = 40, 0.05
code = os.path.join(ROOT, "build/upstream_patched")
work = os.path.join(ROOT, "build/upstream_run")
os.makedirs(work, exist_ok=True)
sub = json.load(open(os.path.join(ROOT, "data/subset/seed0.json")))
env = dict(os.environ, FLICKR_IMAGES=os.path.join(ROOT, "data/subset/images"),
           UPSTREAM_OUT=os.path.join(work, "out"), PYTHONHASHSEED="0")


def run_upstream(script, rows, extra):
    csv = os.path.join(work, f"{script}.csv")
    pd.DataFrame(rows, columns=["image", "caption"]).to_csv(csv, index=False)
    env["FLICKR_CSV"] = csv
    boot = (f"import sys,torch,runpy; torch.manual_seed(0); sys.argv=['{script}']+{extra!r}; "
            f"sys.path.insert(0,'{code}'); runpy.run_path('{code}/{script}', run_name='__main__')")
    p = subprocess.run([sys.executable, "-c", boot], cwd=code, env=env, capture_output=True, text=True)
    open(os.path.join(ROOT, f"logs/upstream_{script}.log"), "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    m = re.search(r"Total current losses: (\[.*?\])", p.stdout)
    return p, (ast.literal_eval(m.group(1)) if m else None)


cap = load_captioner()
load = lambda f: cap.to_tensor(pil_from_bytes(open(os.path.join(env["FLICKR_IMAGES"], f), "rb").read()))
report = {}

# --- untargeted: one image -------------------------------------------------------------------
s0 = sub["sources"][0]
p, up = run_upstream("attack_untargeted.py", [(s0["filename"], s0["gt"])],
                     ["--eps", str(EPS), "--n_epochs", str(EPOCHS), "--n_imgs", "2"])
ours = attack(cap.encoder, load(s0["filename"]), load(s0["filename"]), targeted=False, eps=EPS, steps=EPOCHS)
report["untargeted"] = {"returncode": p.returncode, "upstream_losses": up, "our_losses": ours.losses,
                        "max_abs_diff": max(abs(a - b) for a, b in zip(up, ours.losses)) if up else None,
                        "upstream_after": re.findall(r"After attack:\n\t(.*)", p.stdout),
                        "our_after": cap.caption(ours.x_adv)}

# --- targeted: batch of 6 rows, upstream uses x[0] as target and x[5] as source -----------------
imgs = sub["sources"][:3] + sub["targets"][:3]
p, up = run_upstream("attack_targeted.py", [(e["filename"], e["gt"]) for e in imgs],
                     ["--model", "vit-gpt2", "--eps", str(EPS), "--n_epochs", str(EPOCHS), "--n_imgs", "2"])
tgt_gt = re.search(r"Target: (.*)", p.stdout)
src_gt = re.search(r"Orig: (.*)", p.stdout)
by_gt = {e["gt"]: e for e in imgs}
if tgt_gt and src_gt:
    t, s = by_gt[tgt_gt.group(1)], by_gt[src_gt.group(1)]
    ours = attack(cap.encoder, load(s["filename"]), load(t["filename"]), targeted=True, eps=EPS, steps=EPOCHS)
    report["targeted"] = {"returncode": p.returncode, "source": s["filename"], "target": t["filename"],
                          "upstream_losses": up, "our_losses": ours.losses,
                          "max_abs_diff": max(abs(a - b) for a, b in zip(up, ours.losses)) if up else None,
                          "upstream_after": re.findall(r"After attack:\n\t(.*)", p.stdout),
                          "our_after": cap.caption(ours.x_adv)}
else:
    report["targeted"] = {"returncode": p.returncode, "error": p.stderr[-2000:]}

save_json(report, os.path.join(ROOT, "results/upstream_check.json"))
for k, v in report.items():
    print(k, {kk: vv for kk, vv in v.items() if "losses" not in kk})
