"""Build docs/Slides_TaiLap_ISDP.pptx from the group's CTU slide template (base deck prepared from Slide_NLP.pptx:
cover, agenda, N duplicated content frames with logo/title/footer, thank-you slide).

Usage: python build_slides.py <base.pptx>
"""
import copy
import json
import os
import sys

import numpy as np
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "docs/Slides_TaiLap_ISDP.pptx")
FONT = "Times New Roman"
DY = 0.4  # content starts below the template logo (logo bottom ≈ 1.57 in)
NAVY, BLUE, LIGHT, GREY = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x75, 0xB6), RGBColor(0xDE, 0xEB, 0xF7), RGBColor(0x59, 0x59, 0x59)
ORANGE, GREEN, RED, WHITE = RGBColor(0xC5, 0x5A, 0x11), RGBColor(0x38, 0x76, 0x1D), RGBColor(0xC0, 0x00, 0x00), RGBColor(0xFF, 0xFF, 0xFF)


def load(tag, name="records.jsonl"):
    return [json.loads(l) for l in open(os.path.join(ROOT, "results", tag, name))]


def vn(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


U, T = load("main_untargeted"), load("main_targeted")
X = json.load(open(os.path.join(ROOT, "results/extra_stats.json")))
succ = lambda r: r["ts_orig_adv"] < 0.7 if r["mode"] == "untargeted" else r["ts_target_adv"] >= 0.9
E = lambda rs, e: [r for r in rs if r["eps"] == e]
mean = lambda rs, k: float(np.mean([r[k] for r in rs]))
rate = lambda rs: 100 * float(np.mean([succ(r) for r in rs]))

prs = Presentation(sys.argv[1])
slides = list(prs.slides)


# ----------------------------------------------------------------------------- helpers
def runs_text(shape, lines, size=None, bold=None, color=None, align=None):
    """Replace a template text frame, cloning its first paragraph/run so the template formatting is kept."""
    tf = shape.text_frame
    proto = copy.deepcopy(tf.paragraphs[0]._p)
    runs = proto.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
    for r in runs[1:]:
        proto.remove(r)
    for el in proto.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}br"):
        proto.remove(el)
    body = tf._txBody
    for p in list(tf.paragraphs):
        body.remove(p._p)
    for line in lines:
        el = copy.deepcopy(proto)
        body.append(el)
        p = tf.paragraphs[-1]
        r = p.runs[0] if p.runs else p.add_run()
        r.text = line
        if size:
            r.font.size = Pt(size)
        if bold is not None:
            r.font.bold = bold
        if color is not None:
            r.font.color.rgb = color
        if align is not None:
            p.alignment = align


def frame(slide, title):
    """Content slide from the duplicated template frame: set title, drop the template body text box."""
    for sh in list(slide.shapes):
        if sh.name == "Google Shape;154;p2":
            runs_text(sh, [title], size=28)
        elif sh.has_text_frame and sh.name == "Google Shape;157;p2":
            sh._element.getparent().remove(sh._element)
    return slide


def text(slide, x, y, w, h, paras, size=18, color=None, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, spacing=6):
    """paras: list of str or (str, dict(size,bold,color,italic)) ; '**x**' segments become bold."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y + DY), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    items = []
    for item in paras:  # one paragraph per line, so that alignment applies to every line
        t, o = (item, {}) if isinstance(item, str) else item
        items += [(line, o) for line in t.split("\n")]
    for i, (txt, opt) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opt.get("align", align)
        p.space_after = Pt(opt.get("after", spacing))
        if bullet or opt.get("bullet"):
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.28)))
            pPr.set("indent", str(-Inches(0.24)))
            bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
            pPr.append(bu)
        parts = txt.split("**")
        for j, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            f = r.font
            f.name = FONT
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold) or (j % 2 == 1)
            f.italic = opt.get("italic", False)
            c = opt.get("color", color)
            if c is not None:
                f.color.rgb = c
    return tb


def card(slide, x, y, w, h, head, body, fill=LIGHT, head_color=NAVY, size=15, head_size=18):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y + DY), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    two_lines = len(head) * head_size * 0.0075 > w - 0.3
    off = 0.95 if two_lines else 0.62
    text(slide, x + 0.15, y + 0.12, w - 0.3, off - 0.1, [(head, {"bold": True, "size": head_size, "color": head_color})])
    text(slide, x + 0.15, y + off, w - 0.3, h - off - 0.08, body if isinstance(body, list) else [body], size=size,
         color=RGBColor(0x3A, 0x3A, 0x3A))
    return s


def stat(slide, x, y, w, value, label, color=BLUE, vsize=40):
    text(slide, x, y, w, 0.8, [(value, {"bold": True, "size": vsize, "color": color, "align": PP_ALIGN.CENTER})])
    text(slide, x, y + 0.85, w, 0.9, [(label, {"size": 14, "color": GREY, "align": PP_ALIGN.CENTER})])


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, Inches(x), Inches(y + DY), Inches(w) if w else None, Inches(h) if h else None)


def table(slide, rows, x, y, w, col_w, size=14, row_h=0.42, header_fill=BLUE, colors=None, left_cols=(0,)):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y + DY), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (i > 0 and j in left_cols) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0
            r.font.color.rgb = WHITE if i == 0 else RGBColor(0x26, 0x26, 0x26)
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (LIGHT if i % 2 == 0 else WHITE)
            if colors and (i, j) in colors:
                r.font.color.rgb = colors[(i, j)]
                r.font.bold = True
    return t


def bar_chart(slide, x, y, w, h, cats, series, colors, title, maxv=100, fmt='0"%"'):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y + DY), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0]
    tr.font.size, tr.font.bold, tr.font.name = Pt(15), True, FONT
    ch.has_legend = len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size, ch.legend.font.name = Pt(13), FONT
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale = maxv, 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
    va.tick_labels.font.size, va.tick_labels.font.name = Pt(12), FONT
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(13), FONT
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.font.size, dl.font.name, dl.font.bold = Pt(12), FONT, True
    dl.number_format, dl.number_format_is_linked = '0"%"', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for s, c in zip(pl.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    return ch


# ----------------------------------------------------------------------------- slide 1: cover
cover = slides[0]
for sh in cover.shapes:
    if sh.name == "Google Shape;144;p1":
        runs_text(sh, ["BÁO CÁO MÔN HỌC"])
    if sh.name == "Google Shape;145;p1":
        tf = sh.text_frame
        lines = ["CHUYÊN ĐỀ CHÍNH SÁCH VÀ QUẢN TRỊ AN NINH MẠNG", "",
                 "TÁI LẬP VÀ MỞ RỘNG THỰC NGHIỆM", "TẤN CÔNG ĐỐI KHÁNG HỘP XÁM", "LÊN MÔ HÌNH SINH CHÚ THÍCH ẢNH VIT-GPT2"]
        paras = tf.paragraphs
        # keep the template's two styles: first paragraph (light, 24pt) and title paragraphs (yellow, bold)
        tpl_small, tpl_big = copy.deepcopy(paras[0]._p), copy.deepcopy(paras[-1]._p)
        for p in list(paras):
            p._p.getparent().remove(p._p)
        for i, line in enumerate(lines):
            el = copy.deepcopy(tpl_small if i < 2 else tpl_big)
            tf._txBody.append(el)
            p = tf.paragraphs[-1]
            for r in list(p.runs)[1:]:
                r._r.getparent().remove(r._r)
            r = p.runs[0] if p.runs else p.add_run()
            r.text = line
            r.font.name = FONT
            r.font.size = Pt(22 if i < 2 else 30)
            r.font.bold = i >= 2
            r.font.color.rgb = RGBColor(0xB1, 0xDE, 0xE4) if i < 2 else RGBColor(0xFF, 0xFF, 0x00)
        text(cover, 0, 4.55, 13.33, 0.5, [("(I See Dead People – Lapid & Sipper, ECML-PKDD Workshop 2023)",
                                           {"italic": True, "size": 18, "color": RGBColor(0xB1, 0xDE, 0xE4), "align": PP_ALIGN.CENTER})])
cover.notes_slide.notes_text_frame.text = ("Giới thiệu nhóm và đề tài 12: tái lập bài báo I See Dead People về tấn công "
                                           "đối kháng hộp xám lên mô hình sinh chú thích ảnh.")

# ----------------------------------------------------------------------------- slide 2: agenda
agenda = slides[1]
for sh in agenda.shapes:
    if sh.name == "Google Shape;157;p2":
        runs_text(sh, ["1. Bài toán và mô hình đe doạ", "2. Ý tưởng chính của bài gốc", "3. Các claim được kiểm chứng",
                       "4. Môi trường, dữ liệu và khó khăn khi dựng lại", "5. Kết quả tái lập so với bài gốc",
                       "6. Thực nghiệm mở rộng", "7. Bài học và ý nghĩa an toàn, bảo mật", "8. Demo"], size=22)
    elif sh.has_text_frame and "Github" in sh.text_frame.text:
        runs_text(sh, ["Mã nguồn: isdp-repro (README – chạy lại bằng run_all.sh / notebooks/isdp_kaggle.ipynb)"])
agenda.notes_slide.notes_text_frame.text = "Trình bày theo 8 phần như yêu cầu của môn học."

content = slides[2:-1]
it = iter(content)
notes = []

# ----------------------------------------------------------------------------- 3: problem & threat model
s = frame(next(it), "BÀI TOÁN VÀ MÔ HÌNH ĐE DOẠ")
text(s, 0.7, 1.35, 6.0, 4.9, [
    ("Mô hình sinh chú thích ảnh = **bộ mã hoá ảnh (ViT)** + **bộ giải mã ngôn ngữ (GPT-2)**", {"size": 20}),
    ("Chú thích đi vào công cụ đọc màn hình, gắn thẻ, kiểm duyệt nội dung", {"size": 18, "bullet": True}),
    ("Nhiễu nhỏ, mắt không thấy → chú thích sai hoặc theo ý kẻ tấn công", {"size": 18, "bullet": True}),
    ("→ lách kiểm duyệt, đánh lừa người khiếm thị", {"size": 18, "bullet": True, "color": ORANGE, "bold": True}),
], size=18, spacing=12)
card(s, 7.0, 1.35, 5.6, 1.45, "Hiểu biết (hộp xám)", "Có trọng số + gradient của bộ mã hoá ảnh; không biết bộ giải mã", size=17)
card(s, 7.0, 2.95, 5.6, 1.45, "Khả năng", "Sửa ảnh trong giới hạn ‖δ‖∞ ≤ ε; không truy vấn hệ thống khi tối ưu", size=17)
card(s, 7.0, 4.55, 5.6, 1.45, "Mục tiêu", "Không định hướng: chú thích sai nghĩa\nCó định hướng: sinh chú thích của ảnh đích", size=17)
notes.append((s, "Bài toán: chú thích ảnh là cửa ngõ cho nhiều hệ thống phía sau. Mô hình đe doạ hộp xám: kẻ tấn công có "
                 "bộ mã hoá ảnh nhưng không có bộ giải mã và không cần truy vấn hệ thống."))

# ----------------------------------------------------------------------------- 4: method
s = frame(next(it), "Ý TƯỞNG CHÍNH CỦA BÀI GỐC")
picture(s, os.path.join(FIG, "attack_overview.png"), 0.75, 1.25, w=8.3)
text(s, 9.3, 1.35, 3.6, 4.9, [
    ("Không định hướng", {"bold": True, "size": 18, "color": NAVY}),
    ("min CS(f(x), f(x+δ)) + λ‖δ‖₂", {"size": 16, "italic": True}),
    ("Có định hướng", {"bold": True, "size": 18, "color": NAVY}),
    ("min 1 − CS(f(x_đích), f(x+δ)) + λ‖δ‖₂", {"size": 16, "italic": True}),
    ("Adam lr 0,01 · ReduceLROnPlateau · λ = 0,1 · 1.000 bước · chiếu về ‖δ‖∞ ≤ ε", {"size": 15, "color": GREY}),
    ("Đánh giá: CLIP score giữa ảnh và chú thích (Bảng 1 của bài)", {"size": 15, "color": GREY}),
], spacing=8)
notes.append((s, "Thuật toán chỉ dùng bộ mã hoá: đẩy vector đặc trưng ra xa ảnh gốc hoặc kéo về gần ảnh đích."))

# ----------------------------------------------------------------------------- 5: claims
s = frame(next(it), "CÁC CLAIM ĐƯỢC CHỌN ĐỂ KIỂM CHỨNG")
table(s, [["Claim", "Nội dung", "Vị trí trong bài gốc"],
          ["C1", "Tấn công không định hướng giảm CLIP score ở cả 4 mức ε (0,27–0,36 → 0,155–0,189)", "Bảng 1 (Untargeted), Hình 3"],
          ["C2", "Tăng ε không làm CLIP score giảm thêm", "Mục 4.2"],
          ["C3", "Tấn công có định hướng giảm CLIP score và \"thường sinh đúng chú thích đích\"", "Bảng 1 (Targeted), Hình 4"],
          ["C4", "Chỉ cần bộ mã hoá; chuyển giao sang mô hình triển khai trên Hugging Face", "Đóng góp 1, 3; Hình 5"]],
      0.75, 1.5, 11.8, [1.1, 7.6, 3.1], size=17, row_h=0.75, left_cols=(1, 2))
text(s, 0.75, 5.6, 11.8, 0.7, [("Lý do: C1–C3 là toàn bộ kết quả định lượng của bài; C4 là luận điểm an ninh trung tâm (\"hộp xám\").",
                                {"size": 16, "color": GREY, "italic": True})])
notes.append((s, "Bốn claim, mỗi claim gắn với bảng hoặc hình cụ thể của bài gốc."))

# ----------------------------------------------------------------------------- 6: environment & data
s = frame(next(it), "MÔI TRƯỜNG VÀ DỮ LIỆU")
card(s, 0.7, 1.35, 5.8, 4.7, "Dữ liệu", [
    "Flickr30k (bản HF lmms-lab, phân mảnh 0/9, kiểm tra SHA-256)",
    "Bộ lọc như bài: CLIP text cosine(ŷ, y) ≥ 0,7 → 55% ảnh qua lọc",
    "3 seed × 8 ảnh nguồn (+ 8 ảnh đích) = 24 ảnh/cấu hình, cùng ảnh cho mọi ε",
    "Theo gợi ý đề tài: giữ 1.000 bước, chạy trên tập con"], size=18)
card(s, 6.8, 1.35, 5.8, 4.7, "Môi trường (khớp requirements.txt gốc)", [
    "Python 3.10.9 · torch 2.0.0 · transformers 4.26.1 · CLIP a9b1bf5",
    "Thực nghiệm chính: Kaggle 2 × Tesla T4 – 56 ms/bước, 4,7 giờ GPU",
    "Kiểm chứng mã: laptop i7-1185G7 (CPU, 4 luồng)",
    "Một lệnh: run_all.sh hoặc notebook Kaggle tự chứa"], size=18)
notes.append((s, "Tập con 24 ảnh theo gợi ý của đề; môi trường cố định phiên bản như tác giả."))

# ----------------------------------------------------------------------------- 7: difficulties
s = frame(next(it), "KHÓ KHĂN KHI DỰNG LẠI THỰC NGHIỆM")
text(s, 0.7, 1.3, 7.2, 5.0, [
    ("Mã gán cứng .cuda(); đường dẫn riêng của tác giả; tệp results_new.csv không công bố", {"bullet": True}),
    ("attack_untargeted.py **không chạy được**: utils.py đã đổi chữ ký hàm", {"bullet": True}),
    ("CLIP không cài được (setuptools ≥ 70 bỏ pkg_resources)", {"bullet": True}),
    ("Bài trích checkpoint nlpconnect, mã dùng ydshieh", {"bullet": True}),
    ("1.000 bước × 1.000 ảnh ≈ 2 tháng trên CPU → chuyển sang Kaggle GPU", {"bullet": True}),
    ("Bản port lệch quỹ đạo mất mát khi đổi số luồng CPU", {"bullet": True}),
], size=17, spacing=10)
card(s, 8.2, 1.4, 4.4, 2.2, "Kiểm chứng tương đương", "Mã gốc (vá tối thiểu) và bản port, 40 bước: hàm mất mát lệch 0,0 (không định hướng), ≤ 0,036 (có định hướng); cùng chú thích cuối",
     fill=RGBColor(0xE2, 0xF0, 0xD9), head_color=GREEN, size=16)
card(s, 8.2, 3.8, 4.4, 2.3, "Bài học", "Đổi 4 → 8 luồng làm đổi thứ tự cộng số thực ~10⁻⁷; Adam khuếch đại → chú thích khác hẳn",
     fill=RGBColor(0xFB, 0xE5, 0xD6), head_color=ORANGE, size=16)
notes.append((s, "14 vấn đề được ghi trong nhật ký lỗi; đây là 6 vấn đề chính. Bản port trùng khớp từng bit với mã gốc ở kịch bản không định hướng; kịch bản có định hướng lệch tối đa 0,036 nhưng cùng chú thích cuối."))

# ----------------------------------------------------------------------------- 8: code findings
s = frame(next(it), "PHÁT HIỆN KHI ĐỌC MÃ NGUỒN")
card(s, 0.7, 1.4, 3.85, 4.6, "Tấn công nhầm đầu ra", [
    "Mã tối ưu trên pooler_output (CLS → dense → tanh)",
    "GPT-2 chỉ đọc last_hidden_state",
    "Bằng chứng: 198/200 tensor encoder đổi khi tinh chỉnh, chỉ pooler giữ nguyên"], size=17)
card(s, 4.75, 1.4, 3.85, 4.6, "ε trong không gian chuẩn hoá", [
    "Ảnh chuẩn hoá về [−1, 1] (std 0,5)",
    "ε = 0,05 ≈ 6/255 điểm ảnh; ε = 0,3 ≈ 38/255",
    "Bài báo không nêu"], size=17)
card(s, 8.8, 1.4, 3.85, 4.6, "Độ đo CLIP score", [
    "\"No Attack\" = CLIP(ảnh, chú thích người viết)",
    "\"Attack\" = CLIP(ảnh đối kháng, chú thích máy)",
    "Ảnh đưa vào CLIP sai tiền xử lý; đánh giá trên tensor số thực, không phải ảnh 8-bit"], size=17)
notes.append((s, "Ba chi tiết chỉ có trong mã, ảnh hưởng tới cách đọc kết quả. Nhóm báo cáo cả độ đo gốc lẫn độ đo hiệu chỉnh."))

# ----------------------------------------------------------------------------- 9: C1
s = frame(next(it), "KẾT QUẢ C1: TẤN CÔNG KHÔNG ĐỊNH HƯỚNG")
picture(s, os.path.join(FIG, "table1_untargeted.png"), 0.6, 1.25, w=7.4)
u5 = E(U, 0.05)
stat(s, 8.3, 1.35, 4.3, f"{vn(mean(u5, 'clip_up_before'))} → {vn(mean(u5, 'clip_up_after'))}",
     "CLIP score (cách tính của mã gốc), ε = 0,05\nBài gốc: 0,273 → 0,166", vsize=34)
stat(s, 8.3, 3.2, 2.1, f"{vn(rate(u5), 1)}%", "ảnh bị đổi nghĩa\n(TS < 0,7)", color=ORANGE, vsize=32)
stat(s, 10.5, 3.2, 2.1, f"{vn(mean(u5, 'psnr'), 1)} dB", "PSNR\n(SSIM 0,99)", color=GREEN, vsize=32)
text(s, 8.3, 5.2, 4.4, 1.0, [("✔ Tái lập được – sau tấn công, chênh không quá một độ lệch chuẩn ở cả 4 mức ε", {"bold": True, "size": 17, "color": GREEN})])
notes.append((s, "Số liệu khớp sát Bảng 1. Lưu ý cột No Attack của bài gốc dao động 0,273–0,364 giữa các ε dù ảnh chưa "
                 "bị tấn công; với 1.000 ảnh, chọn mẫu không giải thích được mức này và bài không nêu lý do."))

# ----------------------------------------------------------------------------- 10: C2
s = frame(next(it), "KẾT QUẢ C2: VÌ SAO ε KHÔNG QUAN TRỌNG?")
P = X["main_untargeted_perturbation"]
rows = [["ε", "Giới hạn (/255)", "‖δ‖∞ thực tế (/255)", "Điểm ảnh chạm giới hạn", "Thành công"]]
for e, lab in ((0.05, "0,05"), (0.1, "0,1"), (0.2, "0,2"), (0.3, "0,3")):
    q = P[str(e)]
    rows.append([lab, vn(q["bound_255"], 1), str(q["linf_max_255"]),
                 f"{vn(100 * q['frac_pixels_at_bound'], 2)}%", f"{vn(rate(E(U, e)), 1)}%"])
table(s, rows, 0.75, 1.5, 7.4, [0.9, 1.6, 1.9, 1.9, 1.1], size=16, row_h=0.6, colors={(3, 3): RED, (4, 3): RED})
text(s, 8.5, 1.45, 4.2, 4.6, [
    ("Bài gốc: nhiễu lớn làm mô hình \"thận trọng\" hơn", {"size": 17, "color": GREY}),
    ("Tái lập: nhiễu **không bao giờ chạm giới hạn** khi ε ≥ 0,2", {"size": 18}),
    ("|δ| trung bình ≈ 0,8/255 – số hạng λ‖δ‖₂ giữ nhiễu nhỏ", {"size": 17}),
    ("ε = 0,2 và ε = 0,3 cho **24/24 chú thích giống hệt**", {"size": 17}),
    ("◐ Hiện tượng tái lập được; lời giải thích không được ủng hộ", {"size": 17, "bold": True, "color": ORANGE}),
], spacing=12)
notes.append((s, "Ràng buộc ε gần như không hoạt động; không cần giả thuyết mô hình thận trọng."))

# ----------------------------------------------------------------------------- 11: C3
s = frame(next(it), "KẾT QUẢ C3: TẤN CÔNG CÓ ĐỊNH HƯỚNG")
picture(s, os.path.join(FIG, "examples_targeted.png"), 0.7, 1.2, h=5.15)
t5 = E(T, 0.05)
stat(s, 6.6, 1.3, 3.0, f"{vn(mean(t5, 'clip_up_before'))} → {vn(mean(t5, 'clip_up_after'))}", "CLIP score (mã gốc), ε = 0,05\nBài gốc: 0,261 → 0,161", vsize=28)
stat(s, 9.7, 1.3, 3.0, "4–12,5%", "trùng khớp nguyên văn\nchú thích đích", color=RED, vsize=30)
stat(s, 6.6, 3.3, 3.0, "33–42%", "đúng nghĩa chú thích đích\n(TS ≥ 0,9)", color=ORANGE, vsize=30)
stat(s, 9.7, 3.3, 3.0, vn(mean(t5, "ts_target_adv"), 2), "độ tương đồng trung bình\nvới chú thích đích", color=BLUE, vsize=30)
text(s, 6.6, 5.3, 6.2, 1.0, [("◐ Tái lập một phần: chú thích bị kéo về chủ đề của ảnh đích nhưng hiếm khi trùng khớp – "
                              "\"thường sinh đúng chú thích đích\" không được xác nhận", {"bold": True, "size": 16, "color": ORANGE})])
notes.append((s, "CLIP score không đo được việc có sinh đúng chú thích đích hay không; đo trực tiếp thì tỷ lệ thấp."))

# ----------------------------------------------------------------------------- 12: C4 + E2
s = frame(next(it), "KẾT QUẢ C4 VÀ MỞ RỘNG E2: CHUYỂN GIAO")
ck = X["checkpoints"]
card(s, 0.7, 1.35, 5.2, 4.75, "Checkpoint \"triển khai\" = mô hình bị tấn công", [
    f"nlpconnect (Hugging Face) và ydshieh (mã): {ck['n_tensors']}/{ck['n_tensors']} tensor giống hệt, kể cả GPT-2",
    "Chạy cục bộ (không thử dịch vụ bên thứ ba): 100% chú thích đối kháng trùng nhau",
    "→ Thí nghiệm Hugging Face của bài không kiểm tra chuyển giao"], fill=RGBColor(0xFB, 0xE5, 0xD6), head_color=RED, size=15)
E2 = load("ext_surrogate_untargeted")
bar_chart(s, 6.2, 1.3, 6.5, 4.9, ["ε = 0,05", "ε = 0,1"],
          [("Có encoder đã tinh chỉnh (giả định gốc)", [rate(E(U, 0.05)), rate(E(U, 0.1))]),
           ("Chỉ có ViT-in21k công khai (E2)", [rate(E(E2, 0.05)), rate(E(E2, 0.1))])],
          [BLUE, ORANGE], "Tỷ lệ tấn công không định hướng thành công")
notes.append((s, "C4: hai checkpoint là một nên kết quả chuyển giao là hiển nhiên. E2 kiểm tra chuyển giao thật: chỉ có "
                 "bộ mã hoá công khai thì tỷ lệ thành công giảm còn 37,5–45,8% (p < 0,001)."))

# ----------------------------------------------------------------------------- 13: E3
s = frame(next(it), "MỞ RỘNG E3: NHIỄU CÓ BỀN KHI TRIỂN KHAI?")
TU, TT = load("main_untargeted", "transfer.jsonl"), load("main_targeted", "transfer.jsonl")
tfs = [("none", "Không biến đổi"), ("jpeg75", "JPEG 75"), ("jpeg50", "JPEG 50"), ("blur1", "Làm mờ σ=1"), ("resize0.5", "Thu nhỏ 0,5×")]


def tr(TX, tf, mode):
    rs = [t for t in TX if t["model"] == "victim" and t["transform"] == tf and t["eps"] == 0.05]
    return 100 * float(np.mean([(t["ts_ref_adv"] < 0.7) if mode == "u" else (t["ts_ref_adv"] >= 0.9) for t in rs]))


bar_chart(s, 0.6, 1.25, 7.6, 5.0, [n for _, n in tfs],
          [("Không định hướng", [tr(TU, t, "u") for t, _ in tfs]), ("Có định hướng", [tr(TT, t, "t") for t, _ in tfs])],
          [BLUE, ORANGE], "Tỷ lệ thành công sau biến đổi ảnh (ε = 0,05)")
D = X["defence_clean_drift"]
text(s, 8.5, 1.4, 4.2, 4.8, [
    ("JPEG 50 → **0%** thành công", {"size": 19}),
    ("Có định hướng: **0%** sau mọi biến đổi", {"size": 19}),
    (f"Ảnh sạch vẫn giữ nghĩa chú thích: TS {vn(min(v['mean_ts_vs_orig'] for v in D.values()), 2)}–0,97, ≤ 4,2% đổi nghĩa", {"size": 17}),
    ("Lưu ý: kẻ tấn công không thích nghi; chưa thử EOT (Athalye và cộng sự, 2018)", {"size": 15, "italic": True, "color": GREY}),
], spacing=14)
notes.append((s, "Tấn công nguyên bản rất mong manh trước nén JPEG/làm mờ – các thao tác nền tảng thường tự làm."))

# ----------------------------------------------------------------------------- 14: E1 + controls
s = frame(next(it), "MỞ RỘNG E1 VÀ CÁC THÍ NGHIỆM ĐỐI CHỨNG")
E1u, E1t = load("ext_tokens_untargeted"), load("ext_tokens_targeted")
tE = X["tests"]
table(s, [["E1 (ε = 0,05)", "pooler (gốc)", "last_hidden_state", "p"],
          ["Không định hướng – thành công", f"{vn(rate(u5), 1)}%", f"{vn(rate(E1u), 1)}%", vn(tE['E1_untargeted_ts']['0.05']['p_wilcoxon'], 2)],
          ["Có định hướng – thành công", f"{vn(rate(t5), 1)}%", f"{vn(rate(E1t), 1)}%", vn(tE['E1_targeted_ts']['0.05']['p_wilcoxon'], 2)],
          ["PSNR (không định hướng)", f"{vn(mean(u5, 'psnr'), 1)} dB", f"{vn(mean(E1u, 'psnr'), 1)} dB", "< 0,001"]],
      0.7, 1.5, 6.8, [2.6, 1.4, 2.0, 0.8], size=15, row_h=0.62)
text(s, 0.7, 4.3, 6.6, 1.9, [("Tấn công đúng đầu vào của GPT-2 tốt hơn một chút nhưng chưa có ý nghĩa thống kê (n = 24) "
                              "và cần nhiễu lớn hơn → giả thuyết E1 chưa được xác nhận", {"size": 16, "color": GREY})])
card(s, 7.7, 1.45, 4.95, 2.25, "100 bước thay vì 1.000", ["Độ tương đồng chú thích không khác biệt (p > 0,05)", "1.000 bước: nhiễu nhỏ hơn (+1,4 dB PSNR)",
                                                          "Nhưng 83–96% chú thích cụ thể khác đi"], size=16, head_size=18)
card(s, 7.7, 3.9, 4.95, 2.25, "CPU thay GPU (cùng cấu hình)", ["0% chú thích trùng nhau", "Độ tương đồng không khác biệt (p > 0,05)",
                                                               "→ chỉ số liệu tổng hợp mới tái lập được"], size=16, head_size=18)
notes.append((s, "Đối chứng giải thích sai khác: ngân sách bước và phần cứng không đổi kết luận, nhưng từng chú thích thì "
                 "không tái lập được."))

# ----------------------------------------------------------------------------- 15: verdicts
s = frame(next(it), "TỔNG HỢP: KẾT LUẬN TỪNG CLAIM")
table(s, [["Claim", "Kết luận", "Bằng chứng chính"],
          ["C1", "Tái lập được", "CLIP 0,162–0,166 sau tấn công (bài gốc 0,155–0,189); 95,8% ảnh đổi nghĩa"],
          ["C2", "Hiện tượng: được\nGiải thích: không", "Nhiễu không chạm giới hạn ε; ε = 0,2 và 0,3 cho kết quả giống hệt"],
          ["C3", "Một phần", "CLIP giảm ≈ 0,10 nhưng chỉ 4–12,5% trùng khớp chú thích đích"],
          ["C4", "Số liệu: được\nBằng chứng: không", "Checkpoint triển khai trùng 100% trọng số; encoder công khai: 37,5–45,8%"]],
      0.7, 1.45, 11.9, [1.1, 3.0, 7.8], size=17, row_h=0.85, left_cols=(1, 2),
      colors={(1, 1): GREEN, (2, 1): ORANGE, (3, 1): ORANGE, (4, 1): ORANGE})
notes.append((s, "Một claim tái lập trọn vẹn, ba claim tái lập một phần với nguyên nhân được kiểm chứng bằng thực nghiệm."))

# ----------------------------------------------------------------------------- 16: lessons
s = frame(next(it), "BÀI HỌC VÀ Ý NGHĨA AN TOÀN, BẢO MẬT")
card(s, 0.7, 1.35, 5.85, 2.3, "Trọng số encoder là tài sản cần bảo vệ", "Có đúng trọng số: ~1 phút GPU/ảnh làm sai 96% chú thích. "
     "Đừng dùng nguyên trạng checkpoint công khai cho chức năng an ninh.", size=18)
card(s, 6.8, 1.35, 5.85, 2.3, "Tinh chỉnh riêng giảm rủi ro", "Encoder khác bản công khai → tỷ lệ thành công của kẻ tấn "
     "công không có trọng số giảm hơn một nửa (E2).", size=18)
card(s, 0.7, 3.85, 5.85, 2.3, "Tiền xử lý đầu vào: rẻ và hiệu quả", "Nén lại ảnh tải lên (JPEG) vô hiệu hoá tấn công nguyên "
     "bản; cần kiểm tra thêm với kẻ tấn công thích nghi.", size=18)
card(s, 6.8, 3.85, 5.85, 2.3, "Đo đúng điều tuyên bố", "Đo trên chú thích thật, ảnh 8-bit, cùng tập ảnh cho mọi ε; "
     "CLIP score trên tensor có thể phóng đại tấn công có định hướng.", size=18)
notes.append((s, "Khuyến nghị cho tác giả: sửa script, công bố danh sách ảnh và seed, báo cáo tỷ lệ thành công theo chú thích."))

# ----------------------------------------------------------------------------- 17: demo + team
s = frame(next(it), "DEMO VÀ PHÂN CÔNG")
text(s, 0.7, 1.35, 6.3, 4.9, [
    ("Demo (≈ 2 phút)", {"bold": True, "size": 20, "color": NAVY}),
    ("1. Chọn 1 ảnh Flickr30k, xem chú thích gốc", {"size": 17}),
    ("2. Chạy: python scripts/run_attack.py --tag demo --mode untargeted --eps 0.05 --seeds 0 --limit 1 --steps 100", {"size": 14, "italic": True}),
    ("3. So sánh ảnh gốc / ảnh đối kháng và hai chú thích", {"size": 17}),
    ("4. Nén JPEG 50 → chú thích trở về gần nghĩa ban đầu", {"size": 17}),
    ("Mã nguồn và kết quả thô: thư mục results/, logs/, README", {"size": 15, "color": GREY}),
], spacing=10)
table(s, [["Thành viên", "Phần việc"],
          ["Phạm Thị Cà Vui (trưởng nhóm)", "Kiểm chứng mã gốc, cài đặt thuật toán, chạy thực nghiệm, phân tích; Mục 2.1, 2.4, 3.1–3.4, 3.6, 4"],
          ["Nguyễn Thị Thu Thịnh", "Mô hình đe dọa, hình vẽ, slides; Mục 1, 2.2, 2.3, 2.5, 3.7"],
          ["Bạch Văn Thanh Huy", "Mở rộng E3, dựng khung bài báo, demo; Mục 2.6, 3.5"]],
      7.3, 1.45, 5.4, [2.0, 3.4], size=14, row_h=0.9, left_cols=(0, 1))
notes.append((s, "Phân công là đề xuất – nhóm điều chỉnh cho đúng thực tế trước khi nộp."))

for sl, n in notes:
    sl.notes_slide.notes_text_frame.text = n

# drop unused duplicated frames
left = list(it)
sldIdLst = prs.slides._sldIdLst
for sl in left:
    for sid in list(sldIdLst):
        if prs.part.related_part(sid.rId) is sl.part:
            prs.part.drop_rel(sid.rId)
            sldIdLst.remove(sid)
prs.save(OUT)
print(OUT, len(prs.slides), "slides; dropped", len(left))
