"""Write the images listed in data/subset/seed*.json from the parquet shard (fixed subset, no re-filtering)."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isdp.core import ROOT, load_flickr_rows

want = set()
for f in glob.glob(os.path.join(ROOT, "data/subset/seed*.json")):
    s = json.load(open(f))
    want |= {e["filename"] for e in s["sources"] + s["targets"]}
out = os.path.join(ROOT, "data/subset/images")
os.makedirs(out, exist_ok=True)
n = 0
for r in load_flickr_rows():
    if r["filename"] in want:
        open(os.path.join(out, r["filename"]), "wb").write(r["jpeg"])
        n += 1
print(f"wrote {n}/{len(want)} images")
assert n == len(want)
