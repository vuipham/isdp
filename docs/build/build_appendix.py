"""Build docs/TaiLieuKemTheo_ISDP.docx: error log, task split and AI-use declaration (separate document required by
the course because the report must not contain appendices). Uses the same CTU template.

Usage: python build_appendix.py <template.docx>
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from docxkit import Report  # noqa: E402

r = Report(sys.argv[1], 24)
r.set_cover_text(6, "TÀI LIỆU KÈM THEO BÁO CÁO TÁI LẬP")
r.set_cover_text(7, "CHUYÊN ĐỀ CHÍNH SÁCH VÀ QUẢN TRỊ AN NINH MẠNG")
r.set_cover_text(11, "NHẬT KÝ LỖI, BẢNG PHÂN CÔNG")
r.set_cover_text(12, "VÀ KÊ KHAI SỬ DỤNG CÔNG CỤ AI")
r.set_cover_text(13, "Đề tài 12: I See Dead People (Lapid & Sipper, 2023)")

r.h1("A. NHẬT KÝ LỖI VÀ CÁCH KHẮC PHỤC", new_page=False)
r.para("Mã gốc: github.com/razla/I-See-Dead-People-Gray-Box-Adversarial-Attack-on-Image-To-Text-Models, commit e6d6967 "
       "(18/08/2024). Mỗi dòng ghi lại hiện tượng, nguyên nhân, cách khắc phục và ảnh hưởng tới kết quả. Log đầy đủ nằm "
       "trong thư mục `logs/` (CPU: `logs/cpu/`) của kho mã.")
LOG = [
    ("1", "Dựng môi trường", "Máy không có GPU; mã gọi `.cuda()` cố định", "`device = 'cuda' if torch.cuda.is_available else 'cpu'` thiếu `()` nên luôn chọn CUDA",
     "Bản vá `patches/upstream_cpu.patch`; bản port `isdp/core.py` chọn thiết bị tự động", "Không (đã kiểm chứng với mã gốc)"),
    ("2", "Dựng môi trường", "Không có conda; Python 3.12 của hệ thống không có torch 2.0.0", "README yêu cầu Python 3.10.9",
     "Dùng `uv` cài CPython 3.10.9 và venv riêng", "Không"),
    ("3", "Dựng môi trường", "`No module named 'pkg_resources'` khi cài và khi import CLIP", "setuptools ≥ 70 đã bỏ `pkg_resources`",
     "Ràng buộc build `setuptools<70`, cài setuptools 69.5.1", "Không"),
    ("4", "Dữ liệu", "Không có tệp `results_new.csv`; đường dẫn `/cs_storage/...` của tác giả", "Tệp nhãn và danh sách ảnh không được công bố",
     "Dùng bản HF `lmms-lab/flickr30k` (kiểm tra SHA-256), tự tạo tập con có seed", "Tập ảnh khác bài gốc"),
    ("5", "Chạy mã gốc", "`attack_untargeted.py` lỗi khi chạy", "`load_model` trả 6 giá trị; `predict`, `save_img_and_text` đổi chữ ký",
     "Vá 5 dòng (ghi `[patch]`)", "Không"),
    ("6", "Chạy mã gốc", "Ảnh được ghi vào `/home/razla/...`; `dataset.py` import `cv2` thừa", "Đường dẫn cố định, phụ thuộc thừa",
     "Đọc đường dẫn từ biến môi trường; bỏ import thừa", "Không"),
    ("7", "Ngân sách", "1.000 bước × 1.000 ảnh ≈ 8 triệu bước, ~0,7 s/bước trên CPU (hơn 2 tháng)", "Không có GPU",
     "Thí nghiệm hội tụ; chuyển thực nghiệm chính sang Kaggle 2 × T4 (56 ms/bước); giữ 1.000 bước, tập con 24 ảnh", "Phạm vi: 24 ảnh/cấu hình"),
    ("8", "Kiểm chứng", "Bản port lệch quỹ đạo mất mát tới 0,12 so với mã gốc", "Khác số luồng CPU (4 so với 8) → thứ tự cộng số thực khác, Adam khuếch đại",
     "Cố định 4 luồng: lệch 0,0, cùng chú thích", "Phát hiện: từng chú thích phụ thuộc phần cứng"),
    ("9", "Chạy trên CPU", "Tiến độ chậm gấp ~3 lần ước tính (73/96 lượt sau 3,7 giờ)", "CPU bị chia với ứng dụng khác",
     "Dừng; giữ 73 lượt làm đối chứng CPU/GPU", "Mục 3.6"),
    ("10", "Colab/Kaggle", "Python 3.12 của nền tảng không cài được torch 2.0.0", "Wheel torch 2.0.0 chỉ có cho Python ≤ 3.11",
     "Notebook tự dựng venv Python 3.10.9 bằng uv, torch 2.0.0+cu118", "Không"),
    ("11", "Kaggle", "`UsageError: %%writefile is a cell magic, but the cell body is empty`", "Tệp `isdp/__init__.py` rỗng",
     "Thêm docstring; trình sinh notebook từ chối tệp rỗng", "Không"),
    ("12", "Đánh giá", "CLIP score của mã đưa tensor chuẩn hoá ViT vào CLIP; No Attack và Attack so hai loại chú thích khác nhau",
     "Thiết kế độ đo", "Báo cáo song song độ đo gốc và độ đo hiệu chỉnh trên PNG 8-bit, thêm tỷ lệ thành công", "Mục 2.5, 3.1"),
    ("13", "Đọc mã", "Bài trích checkpoint `nlpconnect`, mã dùng `ydshieh`", "Không nhất quán",
     "So sánh trọng số: 493/493 tensor giống hệt", "C4 (Mục 3.4)"),
    ("14", "Đọc mã", "Đặc trưng bị tấn công là `pooler_output`", "Decoder chỉ đọc `last_hidden_state`; pooler không đổi khi tinh chỉnh",
     "Thiết kế mở rộng E1", "Mục 3.5"),
]
r.table([["#", "Giai đoạn", "Hiện tượng", "Nguyên nhân", "Cách khắc phục", "Ảnh hưởng"]] + [list(x) for x in LOG],
        [1.0, 1.9, 3.3, 3.3, 3.5, 2.5], "Nhật ký lỗi và cách khắc phục", size=9.5,
        align=["center", "left", "left", "left", "left", "left"])

r.h1("B. BẢNG PHÂN CÔNG CÔNG VIỆC")
r.para("*Phân công dưới đây là bản đề xuất; nhóm điều chỉnh cho đúng thực tế và khớp với lịch sử commit trước khi nộp.*")
r.table([["Thành viên", "Phần việc", "Sản phẩm / thư mục chính"],
         ["M5125027 – Phạm Thị Cà Vui", "Trưởng nhóm. Dựng môi trường, vá và kiểm chứng mã gốc, cài đặt thuật toán, chạy toàn bộ thực nghiệm (CPU, Kaggle), "
          "tổng hợp và kiểm định thống kê; viết Mục 2.1, 2.4, 3.1–3.4, 3.6, 4",
          "`isdp/`, `env/`, `patches/`, `scripts/` (chạy, tổng hợp), `notebooks/`, `results/`, `logs/`"],
         ["M5125024 – Nguyễn Thị Thu Thịnh", "Mô hình đe dọa, hình vẽ, slides; viết Mục 1, 2.2, 2.3, 2.5, 3.7",
          "`scripts/make_diagram.py`, `scripts/make_figures.py`, `figures/`, slides"],
         ["M5125006 – Bạch Văn Thanh Huy", "Mở rộng E3 (chuyển giao, phòng thủ), dựng khung bài báo, demo; viết Mục 2.6, 3.5",
          "`scripts/eval_transfer.py`, `docs/build/` (bài báo), bài báo"]],
        [4.5, 6.5, 4.5], "Bảng phân công", size=11, align=["left", "left", "left"])

r.h1("C. KÊ KHAI SỬ DỤNG CÔNG CỤ AI")
r.table([["Công cụ", "Phần sử dụng", "Cách kiểm chứng"],
         ["Claude Code (Anthropic)", "Đọc và đối chiếu mã gốc; viết script thực nghiệm, bản vá, notebook Kaggle; gỡ lỗi cài đặt; "
          "phân tích thống kê, vẽ hình, lập bảng; soạn nháp báo cáo dài, slides, tài liệu này; dựng khung và gạch đầu dòng ý "
          "chính cho bài báo",
          "Mọi số liệu được sinh tự động từ `results/*/records.jsonl` bằng `scripts/summarize.py` và `scripts/extra_stats.py`; "
          "bản port được so với mã gốc (`results/upstream_check.json`). **[Nhóm điền: đã tự kiểm tra lại những gì, ai làm, "
          "phần văn bản nào do nhóm viết]**"]],
        [3.2, 6.0, 6.3], "Kê khai sử dụng công cụ AI", size=11, align=["left", "left", "left"])

out = os.path.join(ROOT, "docs/TaiLieuKemTheo_ISDP.docx")
r.save(out)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", os.path.dirname(out), out], check=True, capture_output=True)
print(out)
