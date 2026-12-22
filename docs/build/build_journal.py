"""Build docs/BaiBao_TapChiCTU_ISDP.docx on top of the CTU Journal of Science Word template (part A).

The result is a WORKING FRAME: front matter, tables, figures, equations, numbers and references are final; the running
text is left to the group as highlighted "NHÓM VIẾT" blocks holding the facts each paragraph must cover (the course
requires the prose to be in the group's own words). Every number is computed from results/*.

Usage: python build_journal.py <template.docx>
"""
import copy
import json
import os
import re
import subprocess
import sys

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from content import REFS, by_eps, msd, pct, pval, seed_sd, succ, vn  # noqa: E402
from isdp.paper_ref import PAPER  # noqa: E402

FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "docs/BaiBao_TapChiCTU_ISDP.docx")
EPS = [0.05, 0.1, 0.2, 0.3]
EV = {0.05: "0,05", 0.1: "0,1", 0.2: "0,2", 0.3: "0,3"}
FULL, COL = 15.4, 7.3  # text width / column width in cm


def load(tag, name="records.jsonl"):
    return [json.loads(l) for l in open(os.path.join(ROOT, "results", tag, name))]


# ------------------------------------------------------------------------------------------------ template
d = Document(sys.argv[1])
ST = {s.name: s for s in d.styles}
body = d.element.body
els = list(body)
final = body.find(qn("w:sectPr"))
TWO = copy.deepcopy(els[18].find(".//" + qn("w:sectPr")))
ONE = copy.deepcopy(els[21].find(".//" + qn("w:sectPr")))
TBLPR = copy.deepcopy(els[20].find(qn("w:tblPr")))
assert TWO.find(qn("w:cols")).get(qn("w:num")) == "2"
for el in els[9:]:
    if el is not final:
        body.remove(el)

cols = 2
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")


def runs(p, text, **fmt):
    text = re.sub(r"([ε=<>≥]) (?=[\d=])", "\\1\u00a0", text)  # keep "ε = 0,05", "< 0,001" on one line
    for part in TOKEN.split(text):
        if not part:
            continue
        f = dict(fmt)
        if not TOKEN.fullmatch(part):
            part = "\0" + part  # plain text, even if it starts with a lone "*"
        if part.startswith("**"):
            part, f["bold"] = part[2:-2], True
        elif part.startswith("*"):
            part, f["italic"] = part[1:-1], True
        elif part.startswith("^{"):
            part, f["sup"] = part[2:-1], True
        elif part.startswith("_{"):
            part, f["sub"] = part[2:-1], True
        r = p.add_run(part.lstrip("\0"))
        if "bold" in f:
            r.bold = f["bold"]
        if "italic" in f:
            r.italic = f["italic"]
        if "size" in f:
            r.font.size = Pt(f["size"])
        if f.get("sup"):
            r.font.superscript = True
        if f.get("sub"):
            r.font.subscript = True
        if f.get("color"):
            r.font.color.rgb = RGBColor.from_string(f["color"])
        if f.get("mark"):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def para(style, text="", **fmt):
    return runs(d.add_paragraph(style=ST[style]), text, **fmt)


def switch(n):
    """Close the current section (its column count is stored in a tiny last paragraph) and go on with n columns."""
    global cols
    if n == cols:
        return
    p = d.add_paragraph(style=ST["Normal"])
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(2)
    p._p.get_or_add_pPr().append(copy.deepcopy(TWO if cols == 2 else ONE))
    cols = n


h1 = lambda t: para("Heading 1", t)
h2 = lambda t: para("Heading 2", t)
todo_words = 0


def todo(words, *points):
    """Block for the group: what to write (highlighted) + the facts to use. To be replaced by the group's own prose."""
    global todo_words
    todo_words += words
    p = para("Text", f"[NHÓM VIẾT, khoảng {words} từ]", bold=True, mark=True)
    p.paragraph_format.keep_with_next = True
    for t in points:
        q = para("Text", "– " + t, color="1F4E79")
        q.paragraph_format.first_line_indent = Cm(-0.3)
        q.paragraph_format.left_indent = Cm(0.3)
        q.paragraph_format.space_before = Pt(1)
        q.paragraph_format.space_after = Pt(1)


def equation(text, no):
    p = para("Text", text + f"      ({no})")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)


tab = fig = 0


def table(title, rows, widths, note=None, left=(0,), size=9):
    global tab
    tab += 1
    p = para("Table Title", f"Bảng {tab}. {title}")
    p.paragraph_format.left_indent = p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    total = FULL if cols == 1 else COL
    widths = [w * total / sum(widths) for w in widths]
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t._tbl.replace(t._tbl.tblPr, copy.deepcopy(TBLPR))
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(int(w * 567)))
    for i, row in enumerate(rows):
        pr = t.rows[i]._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            pr.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            q = c.paragraphs[0]
            q.style = ST["bang"]
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left else WD_ALIGN_PARAGRAPH.CENTER
            if i < len(rows) - 1 or note:
                q.paragraph_format.keep_with_next = True
            runs(q, str(v), size=size, **({"bold": True} if i == 0 else {}))
    para("Note", note or "")


def figure(name, title, width, note=None):
    global fig
    fig += 1
    p = para("Figure Titlte")
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width))
    para("Figure Titlte", f"Hình {fig}. {title}")
    if note:
        para("Note", note).alignment = WD_ALIGN_PARAGRAPH.CENTER


# ------------------------------------------------------------------------------------------------ data
U, T = load("main_untargeted"), load("main_targeted")
X = json.load(open(os.path.join(ROOT, "results/extra_stats.json")))
UPC = json.load(open(os.path.join(ROOT, "results/upstream_check.json")))
CONV = json.load(open(os.path.join(ROOT, "results/convergence_gpu1000.json")))
SUB = [json.load(open(os.path.join(ROOT, f"data/subset/seed{s}.json"))) for s in (0, 1, 2)]
m = lambda rs, k: float(np.mean([r[k] for r in rs]))
short = lambda xs: pct(xs).split(" ")[0]
u5, t5 = by_eps(U, 0.05), by_eps(T, 0.05)
seen = sum(s["stats"]["seen"] for s in SUB)
kept = sum(len(s["sources"]) + len(s["targets"]) for s in SUB)
long_ = sum(s["stats"]["skip_len"] for s in SUB)
srate = lambda rs: [100 * float(np.mean([succ(r) for r in by_eps(rs, e)])) for e in sorted({r["eps"] for r in rs})]
rng = lambda v, dd=1: vn(min(v), dd) if min(v) == max(v) else f"{vn(min(v), dd)}–{vn(max(v), dd)}"
exact = [100 * m(by_eps(T, e), "exact_target") for e in EPS]


def same(tag, base):
    b = {(r["seed"], r["file"], r["eps"]): r["pred_adv_png"] for r in load(base)}
    rs = load(tag)
    return {e: 100 * float(np.mean([r["pred_adv_png"] == b[(r["seed"], r["file"], e)] for r in by_eps(rs, e)])) for e in EPS}


# ------------------------------------------------------------------------------------------------ front matter
def refill(p, text, keep=0):
    """Replace a template paragraph's runs after the first `keep` ones, with the formatting of the next run."""
    proto = copy.deepcopy(p.runs[keep]._r.find(qn("w:rPr"))) if len(p.runs) > keep else None
    for r in p.runs[keep:]:
        r._r.getparent().remove(r._r)
    n = len(p.runs)
    runs(p, text)
    for r in p.runs[n:]:
        if proto is not None:
            extra = r._r.find(qn("w:rPr"))
            new = copy.deepcopy(proto)
            for tag in ("w:vertAlign",):
                for e in new.findall(qn(tag)):
                    new.remove(e)
            if extra is not None:
                if extra.find(qn("w:vertAlign")) is not None:
                    new.append(copy.deepcopy(extra.find(qn("w:vertAlign"))))
                r._r.remove(extra)
            r._r.insert(0, new)


P = d.paragraphs
refill(P[2], "TÁI LẬP VÀ MỞ RỘNG THỰC NGHIỆM TẤN CÔNG ĐỐI KHÁNG HỘP XÁM LÊN MÔ HÌNH SINH CHÚ THÍCH ẢNH")
refill(P[3], "Phạm Thị Cà Vui^{1*}, Nguyễn Thị Thu Thịnh^{1} và Bạch Văn Thanh Huy^{1}")
refill(P[4], "^{1}Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ")
P[5]._p.getparent().remove(P[5]._p)
refill(P[6], "*Tác giả liên hệ (Corresponding author): [điền email]")
L, Rr = d.tables[0].rows[0].cells
refill(L.paragraphs[5], "Reproducing and extending a gray-box adversarial attack on an image captioning model", 2)
refill(L.paragraphs[7], "Pham Thi Ca Vui, Nguyen Thi Thu Thinh and Bach Van Thanh Huy", 3)
refill(L.paragraphs[9], "College of Information and Communication Technology, Can Tho University", 3)

abs_vi = Rr.paragraphs[1]
for r in list(abs_vi.runs):
    r._r.getparent().remove(r._r)
runs(abs_vi, "[NHÓM VIẾT, tối đa 200 từ, không trích dẫn] ", bold=True, mark=True)
runs(abs_vi, "Mục đích: tái lập tấn công hộp xám lên ViT-GPT2, kẻ tấn công chỉ có bộ mã hóa ảnh. Phương pháp: chạy lại mã công "
     "khai, 1.000 bước, 24 ảnh Flickr30k, 3 seed; thêm độ đo hiệu chỉnh và ba mở rộng. Kết quả: không định hướng tái lập "
     f"được (CLIP score {vn(m(u5, 'clip_up_before'))} → {vn(m(u5, 'clip_up_after'))}, {short(succ(x) for x in u5)} chú thích "
     f"đổi nghĩa); có định hướng trùng khớp chú thích đích ở {rng(exact)}% cặp; tăng ε không đổi kết quả vì nhiễu hầu như "
     "không chạm giới hạn; checkpoint dùng để chứng minh chuyển giao trùng với mô hình bị tấn công. Mở rộng: chỉ có bộ mã "
     f"hóa công khai, thành công còn {rng(srate(load('ext_surrogate_untargeted')))}%; nén JPEG 50 đưa về 0%. Kết luận và ý "
     "nghĩa: (nhóm nêu).", color="1F4E79")
refill(Rr.paragraphs[2], "Hộp xám, sinh chú thích ảnh, tái lập, tấn công đối kháng, ViT-GPT2", 2)
abs_en = Rr.paragraphs[4]
for r in list(abs_en.runs):
    r._r.getparent().remove(r._r)
runs(abs_en, "[NHÓM VIẾT, max 200 words] ", bold=True, mark=True)
runs(abs_en, "English version of the Vietnamese abstract: purpose, methods, primary results, conclusions.", color="1F4E79")
refill(Rr.paragraphs[5], "Adversarial attack, gray-box, image captioning, reproducibility, ViT-GPT2", 2)

# ------------------------------------------------------------------------------------------------ 1. introduction
h1("Giới thiệu")
todo(180,
     "Bối cảnh: sinh chú thích ảnh dùng cho người khiếm thị, tìm kiếm ảnh, kiểm duyệt nội dung; kiến trúc bộ mã hóa ảnh + "
     "bộ giải mã ngôn ngữ.",
     "Rủi ro: nhiễu nhỏ làm mô hình mô tả sai hoặc mô tả theo ý kẻ tấn công; hệ thống phía sau tin vào chú thích sẽ bị lừa.")
todo(220,
     "Tấn công đối kháng: Szegedy et al. (2014), Goodfellow et al. (2015), Carlini and Wagner (2017), Madry et al. (2018).",
     "Trên mô hình chú thích ảnh: Chen et al. (2018) hộp trắng; Aafaq et al. (2023) hộp xám, phải huấn luyện bộ sinh nhiễu; "
     "Zhao et al. (2023) trên mô hình thị giác – ngôn ngữ lớn.",
     "Bài gốc: Lapid and Sipper (2023) chỉ tối ưu trên bộ mã hóa ViT, không truy vấn hệ thống.",
     "Vì sao cần tái lập: Pineau et al. (2021); lỗi đánh giá dễ làm kết quả an ninh trông mạnh hơn thực tế, Athalye et al. "
     "(2018).")
todo(90, "Mục tiêu: kiểm chứng bốn tuyên bố C1–C4 (Bảng 1), giải thích sai khác bằng đối chứng và mở rộng ba hướng E1–E3.",
     "Lý do chọn: C1–C3 phủ toàn bộ kết quả định lượng của bài gốc; C4 là luận điểm an ninh trung tâm.")
switch(1)
table("Các tuyên bố của bài gốc được chọn để kiểm chứng",
      [["Mã", "Tuyên bố", "Vị trí trong bài gốc"],
       ["C1", "Tấn công không định hướng làm giảm CLIP score ở cả bốn mức ε (từ 0,273–0,364 xuống 0,155–0,189)", "Bảng 1, Hình 3"],
       ["C2", "Tăng ε không làm CLIP score giảm thêm; giả thuyết: nhiễu lớn khiến mô hình “thận trọng” hơn", "Mục 4.2"],
       ["C3", "Tấn công có định hướng làm giảm CLIP score (thấp nhất 0,134) và thường sinh đúng chú thích đích", "Bảng 1, Hình 4"],
       ["C4", "Chỉ cần bộ mã hóa ảnh, không phụ thuộc mô hình ngôn ngữ, và đánh lừa được mô hình triển khai trên Hugging Face",
        "Đóng góp 1 và 3, Hình 5"]],
      [1, 10.6, 3.8], "(Lapid & Sipper, 2023)", left=(0, 1, 2))

# ------------------------------------------------------------------------------------------------ 2. methods
switch(2)
h1("Phương pháp nghiên cứu")
h2("Mô hình nạn nhân và phương pháp tấn công")
todo(150,
     "ViT-GPT2: ảnh 224 × 224, chuẩn hóa về [−1; 1]; ViT-B/16 (Dosovitskiy et al., 2021) cho 197 vector 768 chiều; GPT-2 "
     "(Radford et al., 2019) đọc chuỗi này và sinh câu bằng beam search (4 beam, tối đa 16 token).",
     "Giải thích bằng lời phương trình (1)–(3): f là bộ mã hóa, x ảnh gốc, x_{t} ảnh đích, δ nhiễu, CS độ tương đồng cosine.")
equation("L_{u} = CS(f(x), f(x + δ))", 1)
equation("L_{t} = 1 − CS(f(x_{t}), f(x + δ))", 2)
equation("min_{δ} L + λ‖δ‖_{2},  ‖δ‖_{∞} ≤ ε", 3)
todo(120,
     "Tối ưu: Adam (Kingma & Ba, 2015), giảm tốc độ học khi hàm mất mát chững, sau mỗi bước cắt δ về [−ε; ε].",
     "Mã gốc lấy đặc trưng ở *pooler_output*, trong khi GPT-2 chỉ đọc *last_hidden_state* (Hình 1). Bằng chứng: so với "
     "ViT-in21k công khai, 198/200 tensor của bộ mã hóa đã đổi sau tinh chỉnh, chỉ hai tensor của pooler giữ nguyên.")
switch(1)
figure("attack_overview.png", "Quy trình tấn công và vị trí của kẻ tấn công trong hệ thống", 13.5,
       "Ghi chú: nhóm vẽ lại theo bài gốc và mã nguồn")
switch(2)
h2("Mô hình đe dọa")
todo(130,
     "Hiểu biết: có trọng số và gradient của bộ mã hóa ảnh; không biết bộ giải mã.",
     "Khả năng: sửa ảnh trong giới hạn ε trước khi nộp; không truy vấn hệ thống khi tối ưu.",
     "Mục tiêu: làm sai nghĩa chú thích, hoặc khiến hệ thống sinh chú thích của ảnh đích.",
     "Giả định ngầm cần kiểm tra: có đúng bản bộ mã hóa đã tinh chỉnh (E2); ảnh đến hệ thống nguyên vẹn, không bị nén hay "
     "đổi kích thước (E3).")
h2("Dữ liệu và môi trường")
todo(150,
     "Flickr30k (Plummer et al., 2015), bản sao công khai của LMMs-Lab (2024), phân mảnh đầu gồm 3.532 ảnh. Tệp nhãn và danh "
     "sách 1.000 ảnh của tác giả không được công bố.",
     f"Lọc như bài gốc: độ tương đồng văn bản CLIP (Radford et al., 2021) giữa chú thích máy và người ≥ 0,7. Duyệt {seen} "
     f"ảnh, loại {long_} ảnh có chú thích quá 76 ký tự; {kept}/{seen - long_} ảnh còn lại qua lọc "
     f"({vn(100 * kept / (seen - long_), 1)}%).",
     "3 seed × 8 ảnh nguồn, kèm 8 ảnh đích mỗi seed; cùng ảnh cho mọi ε. Đây là tập con do giới hạn GPU.",
     "Cấu hình và nguồn của từng tham số: Bảng 2.")
switch(1)
table("Cấu hình thực nghiệm và nguồn của từng thiết lập",
      [["Hạng mục", "Thiết lập trong tái lập", "Nguồn"],
       ["Phần mềm", "Python 3.10.9, PyTorch 2.0.0, transformers 4.26.1, CLIP ViT-B/32", "Mã"],
       ["Phần cứng", "2 GPU Tesla T4 (Kaggle); CPU Intel i7-1185G7 cho kiểm chứng mã và đối chứng", "Nhóm"],
       ["Bộ tối ưu", "Adam, tốc độ học 0,01; giảm 10 lần sau 30 bước không cải thiện; λ = 0,1", "Bài và mã"],
       ["Số bước tối ưu", "1.000 (đối chứng: 100)", "Bài và mã"],
       ["ε", "0,05; 0,1; 0,2; 0,3 trong không gian đã chuẩn hóa, tương ứng 6,4; 12,8; 25,5; 38,3 trên thang 255", "Bài (giá trị), mã (không gian)"],
       ["Đặc trưng bị tấn công", "*pooler_output* của ViT", "Chỉ có trong mã"],
       ["Giới hạn ảnh về [−1; 1]", "Có ở kịch bản không định hướng, không có ở kịch bản có định hướng", "Chỉ có trong mã"],
       ["Số ảnh mỗi cấu hình", "24 ảnh, seed 0, 1, 2 (bài gốc: 1.000 ảnh, không công bố seed)", "Nhóm"]],
      [3.4, 8.8, 3.2], left=(0, 1, 2))
switch(2)
h2("Kiểm chứng mã nguồn")
todo(130,
     "Mã gốc (Lapid, 2024) không chạy được ngay: script không định hướng gọi sai hàm trong *utils.py*, cố định CUDA, đường "
     "dẫn riêng của tác giả. Nhóm vá tối thiểu rồi so với bản cài đặt của nhóm trong 40 bước.",
     f"Không định hướng: hàm mất mát trùng khớp hoàn toàn (lệch {vn(UPC['untargeted']['max_abs_diff'], 1)}), cùng chú thích. "
     f"Có định hướng: lệch tối đa {vn(UPC['targeted']['max_abs_diff'])}, cùng chú thích cuối.",
     "Đổi từ 4 sang 8 luồng CPU cho chú thích khác, do sai số cộng số thực (Goldberg, 1991).")
h2("Độ đo")
todo(160,
     "CLIP score theo mã gốc: cosine giữa vector ảnh và vector văn bản, không nhân hệ số 2,5 như Hessel et al. (2021). Hai vấn "
     "đề: “trước tấn công” dùng chú thích của người, “sau tấn công” dùng chú thích của máy; ảnh đưa vào CLIP sai tiền xử lý.",
     "Độ đo hiệu chỉnh: lưu ảnh đối kháng thành PNG 8 bit, tiền xử lý đúng của CLIP. TS là độ tương đồng văn bản CLIP. Không "
     "định hướng thành công khi TS với chú thích ban đầu < 0,7; có định hướng thành công khi TS với chú thích đích ≥ 0,9.",
     "Chất lượng ảnh: PSNR, SSIM (Wang et al., 2004).")
h2("Thiết kế mở rộng và đối chứng")
todo(150,
     "E1: tấn công vào *last_hidden_state*, đặc trưng mà GPT-2 thực sự đọc. Giả thuyết: hiệu quả hơn.",
     "E2: tối ưu trên ViT-in21k công khai (Ridnik et al., 2021), chưa tinh chỉnh. Giả thuyết: kẻ tấn công biết ít hơn vẫn tấn "
     "công được.",
     "E3: nén JPEG 75 và 50, làm mờ Gauss σ = 1, thu nhỏ 0,5 lần rồi phóng lại. Giả thuyết: nhiễu bị phá.",
     "Đối chứng: 100 bước thay 1.000 bước; CPU thay GPU. So sánh cặp trên cùng ảnh, kiểm định Wilcoxon.")

# ------------------------------------------------------------------------------------------------ 3. results
h1("Kết quả và thảo luận")
h2("Tấn công không định hướng (C1)")
todo(190,
     f"ε = 0,05: CLIP score {vn(m(u5, 'clip_up_before'))} → {vn(m(u5, 'clip_up_after'))}; bài gốc 0,273 → 0,166 (Bảng 3). Sau "
     "tấn công, chênh với bài gốc không quá một độ lệch chuẩn ở cả bốn mức ε.",
     f"Độ đo hiệu chỉnh: {short(succ(x) for x in u5)} chú thích đổi nghĩa, PSNR {vn(m(u5, 'psnr'), 1)} dB (Bảng 4, Hình 2).",
     f"Thay chú thích người bằng chú thích máy chỉ làm điểm giảm từ {vn(m(u5, 'clip_x_gt'))} xuống {vn(m(u5, 'clip_x_orig'))}, "
     f"khoảng {vn(100 * (m(u5, 'clip_x_gt') - m(u5, 'clip_x_orig')) / (m(u5, 'clip_x_gt') - m(u5, 'clip_x_advcap')), 0)}% mức "
     "giảm; phần còn lại do nhiễu.",
     "Điểm bất thường của bài gốc: cột “trước tấn công” thay đổi 0,273–0,364 theo ε dù ảnh chưa bị tấn công. Với 1.000 ảnh, "
     "sai số chuẩn chỉ khoảng 0,001, nên chọn mẫu ngẫu nhiên không giải thích được; bài không nêu lý do.",
     "**Kết luận C1: tái lập được.**")
switch(1)
rows = [["Kịch bản", "ε", "Bài gốc, trước", "Bài gốc, sau", "Tái lập, trước", "Tái lập, sau", "Độ lệch giữa seed"]]
for name, rs, key in (("Không định hướng", U, "untargeted"), ("Có định hướng", T, "targeted")):
    for e in EPS:
        p, q = PAPER[key][e], by_eps(rs, e)
        rows.append([name if e == 0.05 else "", EV[e], f"{vn(p[0])} ± {vn(p[1])}", f"{vn(p[2])} ± {vn(p[3])}",
                     msd([x["clip_up_before"] for x in q]), msd([x["clip_up_after"] for x in q]), vn(seed_sd(q, "clip_up_after"))])
table("CLIP score trước và sau tấn công, tính theo mã gốc", rows, [2.9, 1.1, 2.4, 2.4, 2.4, 2.4, 1.8],
      "Ghi chú: trung bình ± độ lệch chuẩn; tái lập trên 24 ảnh. Số liệu bài gốc trích từ Bảng 1 của Lapid and Sipper (2023)")
rows = [["Kịch bản", "ε", "CLIP với ảnh gốc", "Thành công", "Trùng khớp chú thích đích", "PSNR (dB)", "SSIM", "‖δ‖_{∞} lớn nhất (/255)"]]
for name, rs in (("Không định hướng", U), ("Có định hướng", T)):
    for e in EPS:
        q = by_eps(rs, e)
        rows.append([name if e == 0.05 else "", EV[e], msd([x["clip_x_advcap"] for x in q]), pct(succ(x) for x in q),
                     "–" if rs is U else pct(x["exact_target"] for x in q), msd([x["psnr"] for x in q], 1),
                     vn(m(q, "ssim")), str(max(x["linf_255"] for x in q))])
table("Độ đo hiệu chỉnh trên ảnh PNG 8 bit", rows, [2.7, 1.0, 2.2, 2.6, 2.3, 1.8, 1.3, 1.5],
      "Ghi chú: “CLIP với ảnh gốc” là điểm giữa ảnh gốc và chú thích đối kháng, càng thấp thì chú thích càng sai")
switch(2)
h2("Ảnh hưởng của ε (C2)")
Q = X["main_untargeted_perturbation"]
todo(140,
     f"Kết quả gần như không đổi theo ε (Bảng 3, 4). Ở ε = 0,05 chỉ {vn(100 * Q['0.05']['frac_pixels_at_bound'], 1)}% giá trị "
     "điểm ảnh chạm giới hạn; từ ε = 0,2 không còn giá trị nào chạm, nên ε = 0,2 và 0,3 cho 24/24 chú thích giống hệt "
     "(Bảng 5).",
     "Giải thích của nhóm: số hạng λ‖δ‖_{2} giữ nhiễu nhỏ, ε không còn là tham số điều khiển. Không cần giả thuyết mô hình "
     "“thận trọng”.",
     "**Kết luận C2: tái lập được hiện tượng, không ủng hộ lời giải thích.**")
table("Mức độ hoạt động của giới hạn ε, không định hướng",
      [["ε", "Giới hạn (/255)", "Lớn nhất (/255)", "Chạm giới hạn", "|δ| trung bình"]] +
      [[EV[e], vn(Q[str(e)]["bound_255"], 1), str(Q[str(e)]["linf_max_255"]),
        f"{vn(100 * Q[str(e)]['frac_pixels_at_bound'], 2)}%", vn(Q[str(e)]["mean_abs_255"], 2)] for e in EPS],
      [1.2, 1.5, 1.5, 1.6, 1.5], "Ghi chú: giới hạn làm tròn khi lưu ảnh 8 bit")
figure("examples_untargeted.png", "Ví dụ tấn công không định hướng, ε = 0,05", 5.4,
       "Ghi chú: trái là ảnh gốc, phải là ảnh đối kháng; ba trường hợp lệch nghĩa nhất")
h2("Tấn công có định hướng (C3)")
todo(180,
     f"CLIP score giảm khoảng 0,10 ở mọi ε; bài gốc giảm 0,073–0,162 và đạt thấp nhất 0,134, nhóm không đạt mức này.",
     f"Đo trực tiếp chú thích: trùng khớp nguyên văn {rng(exact)}%, đúng nghĩa {rng(srate(T))}% (Bảng 4). TS trung bình với chú "
     f"thích đích là {vn(m(t5, 'ts_target_adv'), 2)}: chú thích bị kéo về chủ đề của ảnh đích (Hình 3).",
     "CLIP score không phân biệt được chú thích đúng đích với chú thích chỉ đơn giản là sai.",
     "**Kết luận C3: tái lập một phần.**")
switch(1)
figure("examples_targeted.png", "Ba cặp có định hướng thành công nhất, ε = 0,05", 8.0,
       "Ghi chú: trái là ảnh gốc, giữa là ảnh đích, phải là ảnh đối kháng")
switch(2)
h2("Chuyển giao sang mô hình triển khai (C4)")
ck = X["checkpoints"]
todo(140,
     "Không thử trên dịch vụ của bên thứ ba; chạy cục bộ checkpoint *nlpconnect* (NLP Connect, 2022) mà bài gốc trích dẫn.",
     f"Kết quả trùng 100%, vì {ck['n_tensors']}/{ck['n_tensors']} tensor của checkpoint này giống hệt checkpoint *ydshieh* trong "
     "mã, kể cả GPT-2. Thí nghiệm không kiểm tra được chuyển giao hay tính độc lập với mô hình ngôn ngữ.",
     "**Kết luận C4: số liệu tái lập được, nhưng không chứng minh được tuyên bố.**")
h2("Kết quả mở rộng")
E1u, E1t, E2 = load("ext_tokens_untargeted"), load("ext_tokens_targeted"), load("ext_surrogate_untargeted")
tt = X["tests"]
todo(120,
     f"E1: thành công tăng nhẹ ở cả hai kịch bản nhưng chưa có ý nghĩa thống kê (p = {pval(tt['E1_untargeted_ts']['0.05']['p_wilcoxon'])} "
     f"và {pval(tt['E1_targeted_ts']['0.05']['p_wilcoxon'])}), đổi lại nhiễu lớn hơn (Bảng 6). Giả thuyết chưa được xác nhận.",
     f"E2: không có trọng số đã tinh chỉnh, thành công giảm còn {rng(srate(E2))}% (p < 0,001). Sức mạnh tấn công phụ thuộc vào "
     "giả định có đúng bộ mã hóa.")
switch(1)
row = lambda a, b, rs, key, p: [a, b, pct(succ(x) for x in rs), msd([x[key] for x in rs]), msd([x["psnr"] for x in rs], 1), p]
P1 = lambda k, e="0.05": pval(tt[k][e]["p_wilcoxon"])
table("Kết quả mở rộng E1 và E2 so với cấu hình gốc",
      [["So sánh", "Cấu hình", "Thành công", "TS", "PSNR (dB)", "p"],
       row("E1, không định hướng, ε = 0,05", "*pooler_output* (gốc)", u5, "ts_orig_adv", ""),
       row("", "*last_hidden_state*", E1u, "ts_orig_adv", P1("E1_untargeted_ts")),
       row("E1, có định hướng, ε = 0,05", "*pooler_output* (gốc)", t5, "ts_target_adv", ""),
       row("", "*last_hidden_state*", E1t, "ts_target_adv", P1("E1_targeted_ts")),
       row("E2, không định hướng, ε = 0,05", "Đã tinh chỉnh (gốc)", u5, "ts_orig_adv", ""),
       row("", "ViT-in21k công khai", by_eps(E2, 0.05), "ts_orig_adv", P1("E2_ts")),
       row("E2, không định hướng, ε = 0,1", "Đã tinh chỉnh (gốc)", by_eps(U, 0.1), "ts_orig_adv", ""),
       row("", "ViT-in21k công khai", by_eps(E2, 0.1), "ts_orig_adv", P1("E2_ts", "0.1"))],
      [4.4, 2.9, 2.6, 2.2, 1.9, 1.4],
      "Ghi chú: TS so với chú thích ban đầu (không định hướng, càng thấp càng thành công) hoặc chú thích đích (có định hướng, "
      "càng cao càng thành công); p của kiểm định Wilcoxon trên TS", left=(0, 1))
TU, TT = load("main_untargeted", "transfer.jsonl"), load("main_targeted", "transfer.jsonl")
D = X["defence_clean_drift"]


def e3(rs, tf, e, unt):
    s = [x for x in rs if x["model"] == "victim" and x["transform"] == tf and x["eps"] == e]
    return short((x["ts_ref_adv"] < 0.7) if unt else (x["ts_ref_adv"] >= 0.9) for x in s)


table("Mở rộng E3: tỷ lệ thành công sau biến đổi ảnh và chi phí trên ảnh sạch",
      [["Biến đổi", "Không định hướng, ε = 0,05", "Không định hướng, ε = 0,3", "Có định hướng, ε = 0,05", "Ảnh sạch: TS", "Ảnh sạch: đổi nghĩa"]] +
      [[n, e3(TU, k, 0.05, 1), e3(TU, k, 0.3, 1), e3(TT, k, 0.05, 0), vn(D[k]["mean_ts_vs_orig"]),
        f"{vn(100 * D[k]['frac_semantic_change'], 1)}%"]
       for k, n in (("none", "Không biến đổi"), ("jpeg75", "Nén JPEG, chất lượng 75"), ("jpeg50", "Nén JPEG, chất lượng 50"),
                    ("blur1", "Làm mờ Gauss, σ = 1"), ("resize0.5", "Thu nhỏ 0,5 lần rồi phóng lại"))],
      [4.6, 2.4, 2.4, 2.2, 1.9, 1.9], "Ghi chú: TS của ảnh sạch so chú thích sau biến đổi với chú thích ban đầu")
switch(2)
jp = [x for x in TU if x["model"] == "victim" and x["transform"] == "jpeg50" and x["eps"] == 0.05]
todo(130,
     "E3: JPEG 50 đưa tỷ lệ thành công về 0%; không cặp có định hướng nào còn thành công sau bất kỳ biến đổi nào (Bảng 7). Ảnh "
     "sạch hầu như giữ nghĩa.",
     f"Lưu ý khi diễn đạt: chú thích trở về gần nghĩa ban đầu, nhưng chỉ {sum(x['cap_adv'] == x['cap_clean'] for x in jp)}/"
     f"{len(jp)} ảnh cho lại nguyên văn chú thích của ảnh sạch cùng mức nén.",
     "Hạn chế: kẻ tấn công không thích nghi. Athalye et al. (2018) cho thấy phòng thủ kiểu này có thể bị vượt qua.")
h2("Nguyên nhân sai khác so với bài gốc")
s1, s2 = same("ctrl_steps100_untargeted", "main_untargeted"), same("ctrl_steps100_targeted", "main_targeted")
ps = tt["steps100_untargeted_psnr"]["0.05"]
assert 0.05 < min(tt[k][str(e)]["p_wilcoxon"] for k in ("steps100_untargeted_ts", "steps100_targeted_ts") for e in EPS)
todo(170,
     f"Số bước: 100 và 1.000 bước không khác biệt có ý nghĩa về TS (p > 0,05 ở mọi ε); 1.000 bước cho nhiễu nhỏ hơn "
     f"(PSNR {vn(ps['variant_mean'], 1)} → {vn(ps['base_mean'], 1)} dB, p < 0,001) (Bảng 8, Hình 4).",
     "Phần cứng: cùng cấu hình, CPU và GPU không cho chú thích nào trùng nhau, nhưng thống kê tổng hợp không khác biệt. Chỉ số "
     "liệu tổng hợp là tái lập được, từng ví dụ thì không.",
     "Độ đo và tập ảnh: xem Mục 2.5 và phần C1.",
     "Hạn chế: 24 ảnh mỗi cấu hình, chưa đủ để kết luận về khác biệt nhỏ như E1; chưa có đánh giá bằng người.")
switch(1)


def ctrl(name, sc, tag, base, key, tk):
    b = by_eps(load(tag), 0.05)
    ks = {(x["seed"], x["file"]) for x in b}
    a = [x for x in by_eps(load(base), 0.05) if (x["seed"], x["file"]) in ks]
    return [name, sc, str(len(b)), short(succ(x) for x in a), short(succ(x) for x in b),
            f"{vn(m(a, key))} → {vn(m(b, key))}", P1(tk), f"{vn(same(tag, base)[0.05], 1)}%"]


table("Đối chứng số bước tối ưu và phần cứng, ε = 0,05",
      [["Đối chứng", "Kịch bản", "n", "Thành công, gốc", "Thành công, đối chứng", "TS: gốc → đối chứng", "p", "Chú thích trùng"],
       ctrl("100 thay 1.000 bước", "Không định hướng", "ctrl_steps100_untargeted", "main_untargeted", "ts_orig_adv", "steps100_untargeted_ts"),
       ctrl("100 thay 1.000 bước", "Có định hướng", "ctrl_steps100_targeted", "main_targeted", "ts_target_adv", "steps100_targeted_ts"),
       ctrl("CPU thay GPU, 100 bước", "Không định hướng", "cpu_steps100_untargeted", "ctrl_steps100_untargeted", "ts_orig_adv", "cpu_vs_gpu_ts")],
      [3.3, 2.7, 0.9, 1.5, 1.7, 2.5, 1.4, 1.4], "Ghi chú: đối chứng CPU gồm 19 ảnh đã chạy xong trước khi chuyển sang GPU", left=(0, 1))
figure("convergence.png", "Hàm mất mát và độ tương đồng chú thích theo số bước tối ưu", 13.0,
       "Ghi chú: hai ảnh không định hướng ở hai mức ε và một cặp có định hướng; nét đứt là ngưỡng 0,7")
switch(2)
h2("Tổng hợp và ý nghĩa an toàn, bảo mật")
todo(190,
     "Tổng hợp bốn kết luận (Bảng 9).",
     f"Trọng số bộ mã hóa là tài sản cần bảo vệ: có đúng trọng số, khoảng {vn(m(U, 'seconds'), 0)} giây trên một GPU T4 đủ tạo "
     "một ảnh đối kháng khó nhận ra.",
     "Tinh chỉnh riêng và không công bố bộ mã hóa làm giảm rủi ro (E2); nén lại ảnh tải lên là lớp phòng thủ rẻ nhưng cần kiểm "
     "tra với kẻ tấn công thích nghi (E3).",
     "Đánh giá an ninh nên đo trực tiếp chú thích, trên ảnh đúng định dạng được gửi đi.")
switch(1)
table("Tổng hợp kết quả kiểm chứng",
      [["Mã", "Kết luận", "Bằng chứng chính"],
       ["C1", "Tái lập được", f"CLIP score sau tấn công {rng([m(by_eps(U, e), 'clip_up_after') for e in EPS], 3)} (bài gốc 0,155–0,189); "
        f"{rng(srate(U))}% chú thích đổi nghĩa"],
       ["C2", "Tái lập hiện tượng, không ủng hộ lời giải thích", "Không điểm ảnh nào chạm giới hạn khi ε ≥ 0,2"],
       ["C3", "Tái lập một phần", f"Trùng khớp chú thích đích {rng(exact)}%; đúng nghĩa {rng(srate(T))}%"],
       ["C4", "Số liệu tái lập được, không chứng minh được tuyên bố",
        f"Hai checkpoint trùng {ck['n_tensors']}/{ck['n_tensors']} tensor; chỉ có bộ mã hóa công khai: {rng(srate(E2))}%"]],
      [1, 5.2, 9.2], left=(0, 1, 2))

# ------------------------------------------------------------------------------------------------ 4. conclusion
switch(2)
h1("Kết luận")
todo(170,
     "Nêu ý nghĩa, không lặp lại số liệu: điều gì của bài gốc đứng vững, điều gì cần diễn giải lại.",
     "Khuyến nghị cho tác giả gốc: sửa script không định hướng; công bố danh sách ảnh và seed; dùng cùng tập ảnh cho mọi ε; báo "
     "cáo tỷ lệ thành công theo chú thích; nêu rõ không gian tính ε.",
     "Hướng tiếp theo: tăng số ảnh, tấn công thích nghi với JPEG, chuyển giao sang mô hình khác như BLIP.",
     "Địa chỉ kho mã của nhóm: [điền liên kết].")
switch(1)
p = para("Text", "TÀI LIỆU THAM KHẢO", bold=True)
p.paragraph_format.keep_with_next = True
switch(2)
for ref in REFS:
    para("References", ref)
# last section of the document = the 2-column reference list
new_final = copy.deepcopy(TWO)
body.replace(body.find(qn("w:sectPr")), new_final)
d.core_properties.title = "Tái lập và mở rộng thực nghiệm tấn công đối kháng hộp xám lên mô hình sinh chú thích ảnh"
d.core_properties.author = "Phạm Thị Cà Vui, Nguyễn Thị Thu Thịnh, Bạch Văn Thanh Huy"
d.save(OUT)

# every reference is cited and every citation has a reference
txt = "\n".join(p.text for p in d.paragraphs) + "\n".join(c.text for t in d.tables for r in t.rows for c in r.cells)
main = txt[: txt.index("TÀI LIỆU THAM KHẢO")] + txt[txt.rindex("Zhao, Y."):]
for ref in REFS:
    name, year = re.split(r",|\. \(", ref)[0], re.search(r"\((\d{4})\)", ref).group(1)
    if not re.search(re.escape(name) + r"[^()]{0,30}\(?,? ?\(?" + year, main):
        print("NOT CITED:", name, year)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", os.path.dirname(OUT), OUT], check=True, capture_output=True)
info = subprocess.run(["pdfinfo", OUT[:-5] + ".pdf"], capture_output=True, text=True).stdout
print(OUT, re.search(r"Pages:\s+(\d+)", info).group(1), "pages;", tab, "tables;", fig, "figures; prose to write ≈", todo_words, "words")
