"""Generate self-contained GPU notebooks (code + fixed subset embedded):

    notebooks/isdp_kaggle.ipynb   Kaggle (1 or 2 GPUs; on 2× T4 the two experiment queues run in parallel)
    notebooks/isdp_colab.ipynb    Google Colab (results on Google Drive)

Each notebook writes the project files, builds the pinned environment (Python 3.10.9, torch 2.0.0+cu118,
transformers 4.26.1), downloads the Flickr30k shard, runs every experiment with 1000 optimisation steps
(as in the paper) on the fixed 24-image subset, and zips results/, logs/ and figures/.
All runs are resumable: finished (image, eps) pairs are skipped.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["isdp/__init__.py", "isdp/core.py", "isdp/paper_ref.py",
         "scripts/materialize_subset.py", "scripts/run_attack.py", "scripts/eval_transfer.py",
         "scripts/convergence.py", "scripts/summarize.py", "scripts/make_figures.py", "scripts/make_diagram.py",
         "data/subset/seed0.json", "data/subset/seed1.json", "data/subset/seed2.json",
         "env/requirements.lock.txt"]

ATTACK = "scripts/run_attack.py"
# (tag, command) — two queues balanced for 2 GPUs (~145k vs ~168k optimisation steps)
QUEUE_A = [
    ("convergence_gpu1000", "scripts/convergence.py --steps 1000 --out convergence_gpu1000.json"),
    ("main_untargeted", f"{ATTACK} --tag main_untargeted --mode untargeted --steps 1000"),
    ("ext_tokens_untargeted", f"{ATTACK} --tag ext_tokens_untargeted --mode untargeted --feature tokens --eps 0.05 --steps 1000"),
    ("ctrl_steps100_untargeted", f"{ATTACK} --tag ctrl_steps100_untargeted --mode untargeted --steps 100"),
    ("ctrl_steps100_targeted", f"{ATTACK} --tag ctrl_steps100_targeted --mode targeted --steps 100"),
    ("eval_transfer_untargeted", "scripts/eval_transfer.py --tags main_untargeted"),
]
QUEUE_B = [
    ("main_targeted", f"{ATTACK} --tag main_targeted --mode targeted --steps 1000"),
    ("ext_tokens_targeted", f"{ATTACK} --tag ext_tokens_targeted --mode targeted --feature tokens --eps 0.05 --steps 1000"),
    ("ext_surrogate_untargeted", f"{ATTACK} --tag ext_surrogate_untargeted --mode untargeted --encoder surrogate --eps 0.05 0.1 --steps 1000"),
    ("eval_transfer_targeted", "scripts/eval_transfer.py --tags main_targeted"),
]
N_1000 = 96 + 96 + 24 + 24 + 48 + 5


def build(platform):
    cells = []
    md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
    code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": t.strip("\n").splitlines(True)})
    kaggle = platform == "kaggle"
    PROJ = "/tmp/isdp-repro" if kaggle else "/content/isdp-repro"
    STORE = "/kaggle/working/isdp_out" if kaggle else "/content/drive/MyDrive/isdp-repro"

    # ------------------------------------------------------------------ intro
    if kaggle:
        md(f"""
# Tái lập *I See Dead People* (Lapid & Sipper, 2023) trên Kaggle GPU

Notebook tự chứa: mã nguồn và tập ảnh cố định (3 seed × 16 ảnh Flickr30k, lọc CLIP τ = 0,7) được nhúng sẵn.

**Thiết lập (cột phải → Settings)**
1. **Accelerator: GPU T4 x2** (khuyến nghị — hai hàng đợi thực nghiệm chạy song song; P100 hoặc 1 GPU vẫn chạy được, lâu gấp đôi).
2. **Internet: On** (cần tài khoản đã xác minh số điện thoại) — để tải mô hình Hugging Face và dữ liệu.
3. Persistence: không cần.

**Chạy**: bấm **Save Version → Save & Run All (Commit)** để chạy nền (có thể đóng trình duyệt; giới hạn 12 giờ/lần).
Thời gian ước tính: **~2–2,5 giờ trên T4 x2**, ~4 giờ trên 1 GPU (ô kiểm tra tốc độ in ước tính chính xác).

**Kết quả**: tab *Output* của version → tải `isdp_results.zip` (chứa `results/`, `logs/`, `figures/`).

**Nếu bị dừng giữa chừng**: *Add Input → Notebook Output Files* → chọn version trước của notebook này, rồi chạy lại.
Ô thiết lập tự chép kết quả cũ vào và các ảnh đã xong sẽ được bỏ qua.

| Thực nghiệm | Cấu hình | Mục đích |
|---|---|---|
| `main_untargeted`, `main_targeted` | 24 ảnh × 4 ε × 1000 bước | Claim C1–C3 (Bảng 1 bài gốc) |
| `ext_tokens_*` | ε = 0,05, đặc trưng `last_hidden_state` | Mở rộng E1 |
| `ext_surrogate_untargeted` | ε = 0,05; 0,1, encoder ViT-in21k công khai | Mở rộng E2 |
| `ctrl_steps100_*` | như main nhưng 100 bước | Đối chứng số bước |
| `transfer.jsonl` | checkpoint `nlpconnect` + JPEG/blur/resize | Claim C4 + mở rộng E3 |
""")
    else:
        md(f"""
# Tái lập *I See Dead People* (Lapid & Sipper, 2023) trên Google Colab GPU

Notebook tự chứa: mã nguồn và tập ảnh cố định (3 seed × 16 ảnh Flickr30k, lọc CLIP τ = 0,7) được nhúng sẵn.

1. `Runtime → Change runtime type → T4 GPU`, rồi `Runtime → Run all`; cho phép truy cập Google Drive.
2. Ước tính **~4 giờ** trên T4. Nếu bị ngắt: kết nối lại và `Run all` — kết quả ở `MyDrive/isdp-repro/`, phần đã xong được bỏ qua.
3. Ô cuối tạo và tải về `isdp_results.zip`.
""")

    # ------------------------------------------------------------------ setup
    code("""
import subprocess
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
print("\\n".join(gpus) or "KHÔNG CÓ GPU")
assert gpus, "Hãy bật GPU (Kaggle: Settings → Accelerator; Colab: Runtime → Change runtime type)."
N_GPU = len(gpus)
""")
    if kaggle:
        code(f"""
import os, glob, shutil, subprocess
net = subprocess.run(["curl", "-sI", "--max-time", "10", "https://huggingface.co"], capture_output=True, text=True).stdout
assert net, "Không có Internet: Settings → Internet → On (tài khoản cần xác minh số điện thoại)."
PROJ, STORE = '{PROJ}', '{STORE}'       # code/venv/data ở /tmp (không vào output); kết quả ở /kaggle/working
for d in ['isdp', 'scripts', 'data/subset', 'env']:
    os.makedirs(f'{{PROJ}}/{{d}}', exist_ok=True)
for d in ['results', 'logs', 'figures']:
    os.makedirs(f'{{STORE}}/{{d}}', exist_ok=True)
    if not os.path.islink(f'{{PROJ}}/{{d}}'):
        os.symlink(f'{{STORE}}/{{d}}', f'{{PROJ}}/{{d}}')
# chạy tiếp: nếu output của version trước được gắn làm input, chép kết quả cũ vào
prev = sorted(glob.glob('/kaggle/input/**/isdp_out/results', recursive=True))
if prev and not any(os.scandir(f'{{STORE}}/results')):
    src = os.path.dirname(prev[0])
    for d in ['results', 'logs', 'figures']:
        if os.path.isdir(f'{{src}}/{{d}}'):
            shutil.copytree(f'{{src}}/{{d}}', f'{{STORE}}/{{d}}', dirs_exist_ok=True)
    print('Đã chép kết quả cũ từ', src)
print(sorted(os.listdir(f'{{STORE}}/results')))
""")
    else:
        code(f"""
from google.colab import drive
drive.mount('/content/drive')
import os
PROJ, STORE = '{PROJ}', '{STORE}'
for d in ['isdp', 'scripts', 'data/subset', 'env']:
    os.makedirs(f'{{PROJ}}/{{d}}', exist_ok=True)
for d in ['results', 'logs', 'figures']:
    os.makedirs(f'{{STORE}}/{{d}}', exist_ok=True)
    if not os.path.islink(f'{{PROJ}}/{{d}}'):
        os.symlink(f'{{STORE}}/{{d}}', f'{{PROJ}}/{{d}}')
print(sorted(os.listdir(f'{{STORE}}/results')))
""")

    md(f"## 1. Mã nguồn và tập ảnh cố định (ghi ra `{PROJ}`)")
    for f in FILES:
        src = open(os.path.join(ROOT, f)).read()
        assert src.strip(), f"{f} is empty: %%writefile refuses an empty cell body"
        code(f"%%writefile {PROJ}/{f}\n" + src)

    md("""
## 2. Môi trường: Python 3.10.9, torch 2.0.0 + CUDA 11.8, transformers 4.26.1 (theo `requirements.txt` của tác giả)
Dựng venv riêng bằng `uv` vì Python của nền tảng không cài được torch 2.0.0 (~5 phút).
""")
    code(f"""
%%bash
set -e
cd {PROJ}
pip -q install uv
if [ ! -x .venv/bin/python ]; then
  uv python install 3.10.9 >/dev/null
  uv venv -q --python 3.10.9 .venv
fi
echo "setuptools<70" > /tmp/bc.txt
uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu118 torch==2.0.0 torchvision==0.15.1
grep -vE "^(torch|torchvision)==" env/requirements.lock.txt > /tmp/req.txt
uv pip install -q --python .venv/bin/python --build-constraint /tmp/bc.txt --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match -r /tmp/req.txt
.venv/bin/python -c "import torch, transformers, clip; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0), '| transformers', transformers.__version__)"
(nvidia-smi; echo; uv pip freeze --python .venv/bin/python) > results/env_{platform}.txt
""")

    md("## 3. Dữ liệu: Flickr30k shard 0/9 (470 MB, kiểm tra SHA-256) → 48 ảnh của tập con")
    code(f"""
%%bash
set -e
cd {PROJ}
mkdir -p data/raw
F=data/raw/flickr30k-test-00000.parquet
[ -f "$F" ] || curl -sL -o "$F" "https://huggingface.co/datasets/lmms-lab/flickr30k/resolve/main/data/test-00000-of-00009.parquet"
echo "d13d9758b0b4a4f8ff46b26c09cc76b7fa40bd40fe556b153a628c95a7ffd931  $F" | sha256sum -c -
.venv/bin/python -I scripts/materialize_subset.py
""")

    md("## 4. Kiểm tra tốc độ (20 bước trên 1 ảnh) và ước tính thời gian")
    code(f"""
%%bash
cd {PROJ}
export ISDP_DEVICE=cuda CUDA_VISIBLE_DEVICES=0
.venv/bin/python -I {ATTACK} --tag _speedtest --mode untargeted --eps 0.05 --seeds 0 --limit 1 --steps 20 2>&1 | grep -v -i warn | tail -1
""")
    code(f"""
import json, shutil
r = json.loads(open(f'{{PROJ}}/results/_speedtest/records.jsonl').readline())
s = r['seconds'] / 20
shutil.rmtree(f'{{PROJ}}/results/_speedtest')
hours = {N_1000} * (1000 * s + 3) / 3600 + 0.5
print(f"{{s*1000:.0f}} ms/bước → ước tính ~{{hours / min(N_GPU, 2):.1f}} giờ trên {{min(N_GPU, 2)}} GPU")
""")

    # ------------------------------------------------------------------ experiments
    md(f"""
## 5. Chạy toàn bộ thực nghiệm
Hai hàng đợi; với ≥ 2 GPU chúng chạy song song (mỗi hàng đợi một GPU), với 1 GPU chạy nối tiếp.
Log chi tiết ở `logs/<tag>.log`; ô này in tiến độ 10 phút/lần.

* Hàng đợi A: {", ".join(t for t, _ in QUEUE_A)}
* Hàng đợi B: {", ".join(t for t, _ in QUEUE_B)}
""")
    qa = json.dumps(QUEUE_A)
    qb = json.dumps(QUEUE_B)
    code(f"""
import subprocess, time, os, glob
QUEUE_A = {qa}
QUEUE_B = {qb}

def chain(queue, gpu):
    lines = ["cd {PROJ}", f"export ISDP_DEVICE=cuda CUDA_VISIBLE_DEVICES={{gpu}}"]
    for tag, cmd in queue:
        if tag == "convergence_gpu1000":
            lines.append(f"[ -f results/convergence_gpu1000.json ] || .venv/bin/python -I {{cmd}} > logs/{{tag}}.log 2>&1")
        else:
            lines.append(f"echo '=== {{tag}}' $(date -Is); .venv/bin/python -I {{cmd}} >> logs/{{tag}}.log 2>&1 || echo 'FAILED {{tag}}'")
    return "\\n".join(lines)

def progress():
    rows = []
    for f in sorted(glob.glob('{PROJ}/results/*/records.jsonl')):
        rows.append(f"{{f.split('/')[-2]}}={{sum(1 for _ in open(f))}}")
    for f in sorted(glob.glob('{PROJ}/results/*/transfer.jsonl')):
        rows.append(f"{{f.split('/')[-2]}}/transfer={{sum(1 for _ in open(f))}}")
    return ", ".join(rows)

if N_GPU >= 2:
    procs = [subprocess.Popen(["bash", "-c", chain(QUEUE_A, 0)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
             subprocess.Popen(["bash", "-c", chain(QUEUE_B, 1)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)]
else:
    procs = [subprocess.Popen(["bash", "-c", chain(QUEUE_A + QUEUE_B, 0)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)]
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(600)
    print(f"[{{(time.time() - t0) / 3600:.1f}} h] {{progress()}}", flush=True)
for p in procs:
    print(p.stdout.read())
print("XONG sau", round((time.time() - t0) / 3600, 2), "giờ.", progress())
""")

    md("## 6. Tổng hợp bảng và hình")
    code(f"""
%%bash
cd {PROJ}
.venv/bin/python -I scripts/summarize.py > /dev/null 2>&1 || echo "summarize lỗi"
.venv/bin/python -I scripts/make_diagram.py > /dev/null 2>&1
.venv/bin/python -I scripts/make_figures.py 2>&1 | grep -v -i warn
grep -h "FAILED\\|Traceback\\|Error" logs/*.log | head -20
""")
    code(f"""
from IPython.display import Markdown, display
display(Markdown(open('{PROJ}/results/summary.md').read()))
""")

    md("## 7. Đóng gói `isdp_results.zip` (results/, logs/, figures/)")
    if kaggle:
        code(f"""
import shutil, os
z = shutil.make_archive('/kaggle/working/isdp_results', 'zip', '{STORE}', '.')
print(f'{{os.path.getsize(z) / 1e6:.1f}} MB →', z, '(tab Output của version để tải về)')
""")
    else:
        code(f"""
import shutil, os
from google.colab import files
z = shutil.make_archive('/content/isdp_results', 'zip', '{STORE}', '.')
shutil.copy(z, '{STORE}/isdp_results.zip')
print(f'{{os.path.getsize(z) / 1e6:.1f}} MB')
files.download(z)
""")

    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}}
    if kaggle:
        meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    else:
        meta.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}


os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
for platform in ("kaggle", "colab"):
    out = os.path.join(ROOT, f"notebooks/isdp_{platform}.ipynb")
    nb = build(platform)
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
    print(out, len(nb["cells"]), "cells")
