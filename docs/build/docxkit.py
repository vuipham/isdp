"""Small helper to write a report on top of the group's CTU report template (BaoCao_NLP_v1.docx).

Keeps the cover page, page setup, footers (page numbers) and styles of the template; replaces the body.
Formatting values are copied from the template XML (Times New Roman 13 pt, line 1.2, justified body,
italic centred captions, grey table headers, hanging-indent references).
"""
import copy
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
BODY = 13
BULLET_NUMID = "68"  # bullet list numbering used in the template


def _font(run, size=BODY, bold=None, italic=None, color=None, sup=False, sub=False):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if sup:
        run.font.superscript = True
    if sub:
        run.font.subscript = True
    return run


def _spacing(p, before=0, after=160, line=1.2):
    pf = p.paragraph_format
    pf.space_before = Pt(before / 20 if before > 40 else before)
    pf.space_after = Pt(after / 20)
    pf.line_spacing = line


TOKEN = re.compile(r"(`.+?`|\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")


def add_runs(p, text, size=BODY, bold=False, italic=False, color=None):
    """Inline markup: **bold**, *italic*, ^{sup}, _{sub}."""
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("`"):  # code names: italic, without the markdown backticks
            _font(p.add_run(part[1:-1]), size, bold, True, color)
        elif part.startswith("**"):
            _font(p.add_run(part[2:-2]), size, True, italic, color)
        elif part.startswith("*"):
            _font(p.add_run(part[1:-1]), size, bold, True, color)
        elif part.startswith("^{"):
            _font(p.add_run(part[2:-1]), size, bold, italic, color, sup=True)
        elif part.startswith("_{"):
            _font(p.add_run(part[2:-1]), size, bold, italic, color, sub=True)
        else:
            _font(p.add_run(part), size, bold, italic, color)
    return p


class Report:
    def __init__(self, template, keep_paragraphs):
        self.doc = Document(template)
        body = self.doc.element.body
        paras = body.findall(qn("w:p"))
        last_keep = paras[keep_paragraphs - 1]
        # drop everything after the cover (keep the final sectPr)
        drop, seen = [], False
        for el in list(body):
            if el is last_keep:
                seen = True
                continue
            if seen and el.tag != qn("w:sectPr"):
                drop.append(el)
        for el in drop:
            body.remove(el)
        self._styles = {st.name: st for st in self.doc.styles}
        self.headings = []  # (level, text) for the table of contents
        self.figures, self.tables = [], []
        self.fig_no = self.tab_no = 0

    # ------------------------------------------------------------------ cover
    def cover_paragraph(self, idx):
        return self.doc.paragraphs[idx]

    def set_cover_text(self, idx, text, size=None, bold=None, italic=None):
        p = self.doc.paragraphs[idx]
        runs = p.runs
        ref = runs[0] if runs else None
        sz = size or (ref.font.size.pt if ref is not None and ref.font.size else BODY)
        b = ref.bold if (bold is None and ref is not None) else bold
        it = ref.italic if (italic is None and ref is not None) else italic
        for r in runs:
            r._element.getparent().remove(r._element)
        lines = text.split("\n")
        for i, line in enumerate(lines):
            r = _font(p.add_run(line), sz, b, it)
            if i < len(lines) - 1:
                r.add_break()

    def st(self, name):
        """Style object by its exact name (template styles are capitalised: python-docx's name lookup lowercases
        built-in names such as 'Heading 1' and then misses them)."""
        return self._styles[name]

    # ------------------------------------------------------------------ blocks
    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)
        _spacing(p, 0, 0)

    def h1(self, text, center=False, toc=True, new_page=True):
        if new_page:
            self.page_break()
        p = self.doc.add_paragraph(style=self.st("Heading 1"))
        _spacing(p, 0, 240, 1.2)
        p.paragraph_format.keep_with_next = True
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(p.add_run(text), 15, True, False, "000000")
        if toc:
            self.headings.append((1, text))
        return p

    def h2(self, text, toc=True):
        p = self.doc.add_paragraph(style=self.st("Heading 2"))
        _spacing(p, 240, 120, 1.2)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(text), 14, True, False, "000000")
        if toc:
            self.headings.append((2, text))
        return p

    def h3(self, text):
        p = self.doc.add_paragraph(style=self.st("Heading 3"))
        _spacing(p, 200, 120, 1.2)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(text), BODY, True, True, "000000")
        return p

    def para(self, text, align="both", italic=False, size=BODY, after=160, indent_first=False):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        _spacing(p, 0, after, 1.2)
        p.alignment = {"both": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                       "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
        if indent_first:
            p.paragraph_format.first_line_indent = Cm(1)
        add_runs(p, text, size, False, italic)
        return p

    def equation(self, text, number):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        _spacing(p, 60, 120, 1.2)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(7.75), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT)
        _font(p.add_run("\t"), BODY)
        add_runs(p, text, BODY, False, True)
        _font(p.add_run(f"\t({number})"), BODY)

    def bullets(self, items, level=0):
        for it in items:
            p = self.doc.add_paragraph(style=self.st("List Paragraph"))
            ppr = p._p.get_or_add_pPr()
            num = OxmlElement("w:numPr")
            il = OxmlElement("w:ilvl"); il.set(qn("w:val"), str(level))
            ni = OxmlElement("w:numId"); ni.set(qn("w:val"), BULLET_NUMID)
            num.append(il); num.append(ni)
            ppr.insert(1, num)
            _spacing(p, 0, 100, 1.2)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, it)

    def caption(self, text):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        _spacing(p, 60, 240, 1.0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, text, BODY, False, True, "000000")
        return p

    def figure(self, path, title, width_cm=15.0, source=None):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        _spacing(p, 120, 0, 1.0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Cm(width_cm))
        self.fig_no += 1
        cap = f"Hình {self.fig_no}. {title}" + (f" (Nguồn: {source})" if source else "")
        self.caption(cap)
        self.figures.append(f"Hình {self.fig_no}. {title}")
        return self.fig_no

    def table(self, rows, widths_cm, title, header_rows=1, size=11, align=None, note=None):
        """rows: list of lists of str (inline markup allowed). Caption goes ABOVE the table."""
        text_w = 15.5  # A4 21 cm minus template margins 3.5 + 2.0 cm
        if sum(widths_cm) > text_w:
            widths_cm = [w * text_w / sum(widths_cm) for w in widths_cm]
        self.tab_no += 1
        cap = self.caption(f"Bảng {self.tab_no}. {title}")
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_after = Pt(4)
        self.tables.append(f"Bảng {self.tab_no}. {title}")
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), "000000")
            borders.append(b)
        tblPr.append(borders)
        for ri, row in enumerate(rows):
            tr = t.rows[ri]
            trPr = tr._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
            if ri < header_rows:
                th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
            for ci, val in enumerate(row):
                cell = tr.cells[ci]
                cell.width = Cm(widths_cm[ci])
                tcPr = cell._tc.get_or_add_tcPr()
                if ri < header_rows:
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "D9D9D9")
                    tcPr.append(shd)
                va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
                p = cell.paragraphs[0]
                _spacing(p, 0, 0, 1.1)
                a = (align[ci] if align else ("left" if ci == 0 else "center"))
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri < header_rows or a == "center") else WD_ALIGN_PARAGRAPH.LEFT
                add_runs(p, str(val), size, ri < header_rows)
        for ci, w in enumerate(widths_cm):
            t.columns[ci].width = Cm(w)
        if note:
            p = self.para(note, align="left", italic=True, size=11, after=200)
            p.paragraph_format.space_before = Pt(4)
        else:
            spacer = self.doc.add_paragraph(style=self.st("Normal"))
            _spacing(spacer, 0, 120, 1.0)
        return self.tab_no

    def references(self, refs):
        for r in refs:
            p = self.doc.add_paragraph(style=self.st("Normal"))
            _spacing(p, 0, 140, 1.2)
            p.paragraph_format.left_indent = Cm(0.7)
            p.paragraph_format.first_line_indent = Cm(-0.7)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_runs(p, r)

    # ------------------------------------------------------------------ front matter
    def toc_line(self, text, page, bold=False, level_indent=0.0):
        p = self.doc.add_paragraph(style=self.st("Normal"))
        _spacing(p, 0, 100, 1.2)
        p.paragraph_format.left_indent = Cm(level_indent)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        _font(p.add_run(f"{text}\t{page}"), BODY, bold)
        return p

    def list_table(self, items, head):
        rows = [["STT", head]] + [[it.split(".")[0], it.split(". ", 1)[1]] for it in items]
        t = self.doc.add_table(rows=len(rows), cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), "000000")
            borders.append(b)
        tblPr.append(borders)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = t.rows[ri].cells[ci]
                cell.width = Cm([2.5, 13.0][ci])
                if ri == 0:
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "D9D9D9")
                    cell._tc.get_or_add_tcPr().append(shd)
                p = cell.paragraphs[0]
                _spacing(p, 0, 0, 1.1)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci == 0) else WD_ALIGN_PARAGRAPH.LEFT
                add_runs(p, val, 12, ri == 0)

    def move_to(self, anchor_el, elements):
        """Move freshly appended block elements right after anchor_el (used to put the front matter
        after the cover once the body has been written)."""
        for el in reversed(elements):
            anchor_el.addnext(el)

    def save(self, path):
        self.doc.save(path)
