"""Build docs/BaoCao_TaiLap_ISDP.docx (+ PDF) on top of the group's CTU report template.

Usage:  python build_report.py <template.docx>
Two passes: the first renders the document to PDF to find the page of every heading,
the second writes the table of contents with the real page numbers.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from docxkit import Report  # noqa: E402
import content  # noqa: E402

TEMPLATE = sys.argv[1]
OUT_DIR = os.path.join(ROOT, "docs")
OUT = os.path.join(OUT_DIR, "BaoCao_TaiLap_ISDP.docx")
COVER_KEEP = 24  # paragraphs 0..23 of the template are the cover page


def cover(r):
    r.set_cover_text(7, "CHUYÊN ĐỀ CHÍNH SÁCH VÀ QUẢN TRỊ AN NINH MẠNG")
    r.set_cover_text(11, "TÁI LẬP VÀ MỞ RỘNG THỰC NGHIỆM")
    r.set_cover_text(12, "TẤN CÔNG ĐỐI KHÁNG HỘP XÁM")
    r.set_cover_text(13, "LÊN MÔ HÌNH SINH CHÚ THÍCH ẢNH VIT-GPT2")
    r.set_cover_text(14, "(I See Dead People – Lapid & Sipper, 2023)", size=14, bold=False, italic=True)


def front(r, pages):
    pg = lambda t: pages.get(t, "")
    r.h1("MỤC LỤC", center=True, toc=False, new_page=False)  # the cover already ends with a page break
    for lvl, text in r_body_headings:
        r.toc_line(text, pg(text), bold=(lvl == 1), level_indent=0 if lvl == 1 else 0.0)
    r.h1("DANH MỤC HÌNH ẢNH", toc=False)
    r.list_table(r_body_figures, "Tên hình")
    r.h2("DANH MỤC BẢNG BIỂU", toc=False)
    r.list_table(r_body_tables, "Tên bảng")


def build(pages):
    r = Report(TEMPLATE, COVER_KEEP)
    cover(r)
    if pages is not None:
        front(r, pages)
    content.body(r)
    return r


# pass 0: collect headings / figure and table lists
probe = build(None)
r_body_headings = [(1, "DANH MỤC HÌNH ẢNH"), (1, "DANH MỤC BẢNG BIỂU")] + probe.headings
r_body_figures, r_body_tables = probe.figures, probe.tables


def render(r, path):
    r.save(path)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", OUT_DIR, path],
                   check=True, capture_output=True)
    pdf = path[:-5] + ".pdf"
    txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], check=True, capture_output=True, text=True).stdout
    return txt.split("\f")


def find_pages(page_texts, headings):
    """Page number printed in the footer == physical page index (cover has no number but counts)."""
    out, start = {}, 3
    for lvl, h in headings:
        key = re.sub(r"\s+", " ", h).strip()[:45]
        for i in range(start, len(page_texts)):
            if key in re.sub(r"\s+", " ", page_texts[i]):
                out[h] = str(i + 1)
                start = i
                break
    return out


pass1 = build({h: "00" for _, h in r_body_headings})
pages = find_pages(render(pass1, OUT), r_body_headings)
final = build(pages)
texts = render(final, OUT)
missing = [h for _, h in r_body_headings if h not in pages]
print(f"pages: {len(texts) - 1}; figures {len(r_body_figures)}; tables {len(r_body_tables)}; toc missing: {missing}")
