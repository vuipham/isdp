"""Method / threat-model diagram (figures/attack_overview.png)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.6)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, text=None, color="#334155", ls="-", dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3, linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", va="bottom", fontsize=8, color=color)


# attacker zone
ax.add_patch(FancyBboxPatch((0.1, 2.35), 7.0, 2.15, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc="#fff7ed", ec="#d97706", lw=1.2, ls="--"))
ax.text(0.25, 4.32, "Kẻ tấn công (offline, chỉ có bộ mã hoá ảnh)", fontsize=9, color="#b45309", weight="bold")
box(0.35, 3.2, 1.35, 0.8, "Ảnh gốc x\n(+ ảnh đích x_t)", "#ffffff", "#64748b")
box(2.15, 3.2, 1.7, 0.8, "x_adv = x + δ\n‖δ‖∞ ≤ ε", "#ffedd5", "#d97706")
box(4.3, 3.2, 1.55, 0.8, "ViT encoder f_θ\n(sao chép)", "#dbeafe", "#2563eb")
box(3.9, 2.45, 3.1, 0.6, "L = CS(f(x), f(x_adv)) + λ‖δ‖₂\nhoặc  L = 1 − CS(f(x_t), f(x_adv)) + λ‖δ‖₂", "#ffffff", "#d97706", fs=7.5)
arrow(1.7, 3.6, 2.15, 3.6)
arrow(3.85, 3.6, 4.3, 3.6)
arrow(5.85, 3.3, 6.2, 3.05, color="#d97706")
ax.add_patch(FancyArrowPatch((3.9, 2.75), (3.0, 3.2), arrowstyle="-|>", mutation_scale=12, color="#d97706", lw=1.3,
                             connectionstyle="arc3,rad=-0.3"))
ax.text(1.95, 2.85, "Adam + chiếu\nvề [−ε, ε]", fontsize=8, color="#b45309", ha="center")

# victim zone
ax.add_patch(FancyBboxPatch((0.1, 0.15), 10.8, 1.85, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc="#f1f5f9", ec="#475569", lw=1.2))
ax.text(2.3, 1.82, "Hệ thống nạn nhân ViT-GPT2 (hộp đen với kẻ tấn công, không bị truy vấn khi tối ưu)", fontsize=9,
        color="#334155", weight="bold")
box(0.35, 0.45, 1.75, 0.95, "Ảnh nộp vào\n(PNG 8-bit)", "#ffffff", "#64748b")
box(2.8, 0.45, 1.9, 0.95, "ViT encoder\n(197 token × 768)", "#dbeafe", "#2563eb")
box(5.4, 0.45, 2.1, 0.95, "GPT-2 decoder\n(cross-attention\nlên chuỗi token)", "#ede9fe", "#7c3aed")
box(8.2, 0.45, 2.5, 0.95, "Chú thích sai lệch /\nchú thích theo ý\nkẻ tấn công", "#fee2e2", "#dc2626")
arrow(2.1, 0.92, 2.8, 0.92)
arrow(4.7, 0.92, 5.4, 0.92)
ax.text(5.05, 0.25, "last_hidden_state", ha="center", fontsize=8, color="#334155")
arrow(7.5, 0.92, 8.2, 0.92)
ax.add_patch(FancyArrowPatch((3.0, 3.2), (1.2, 1.4), arrowstyle="-|>", mutation_scale=12, color="#dc2626", lw=1.5,
                             connectionstyle="arc3,rad=0.2"))
ax.text(1.35, 2.15, "chuyển giao", fontsize=8, color="#dc2626")
ax.text(7.25, 3.95, "Mã gốc tối ưu trên pooler_output\n(CLS → dense → tanh), đầu ra\nmà decoder KHÔNG sử dụng", fontsize=8,
        color="#1d4ed8", ha="left", va="top")
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures/attack_overview.png"), dpi=200, bbox_inches="tight")
print("ok")
