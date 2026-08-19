from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
HANDOVER = ROOT / "stage2_iccd" / "handover_20260819"
SOURCE = HANDOVER / "项目移交总览_20260819.md"
OUTPUT = HANDOVER / "项目移交总览_20260819.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "203748"
MUTED = "666666"
GOLD = "9A6B00"
HEADER_FILL = "E8EEF5"
LIGHT_FILL = "F4F6F9"
RISK_FILL = "FDECEC"
RISK_RED = "9B1C1C"
WHITE = "FFFFFF"


def set_run_font(run, *, ascii_font="Calibri", east_asia="Microsoft YaHei", size=None,
                 color=None, bold=None, italic=None):
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_dxa):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:type"), "dxa")
    tc_w.set(qn("w:w"), str(width_dxa))


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_fixed_geometry(table, widths):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), "120")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            set_cell_width(cell, widths[idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table, color="B7C3D0", size=4):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        elem = borders.find(qn(f"w:{edge}"))
        if elem is None:
            elem = OxmlElement(f"w:{edge}")
            borders.append(elem)
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), str(size))
        elem.set(qn("w:color"), color)


def add_field(paragraph, instruction):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, end])
    set_run_font(run, size=9, color=MUTED)


def add_num_definition(doc, *, num_id, abstract_id, fmt, text, left=540, hanging=270):
    numbering = doc.part.numbering_part.element
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    nsid = OxmlElement("w:nsid")
    nsid.set(qn("w:val"), f"{(0xA1000000 + abstract_id):08X}")
    abstract.append(nsid)
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    tmpl = OxmlElement("w:tmpl")
    tmpl.set(qn("w:val"), f"{(0xB2000000 + abstract_id):08X}")
    abstract.append(tmpl)
    lvl = OxmlElement("w:lvl")
    lvl.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    lvl.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), fmt)
    lvl.append(num_fmt)
    lvl_text = OxmlElement("w:lvlText")
    lvl_text.set(qn("w:val"), text)
    lvl.append(lvl_text)
    suff = OxmlElement("w:suff")
    suff.set(qn("w:val"), "tab")
    lvl.append(suff)
    lvl_jc = OxmlElement("w:lvlJc")
    lvl_jc.set(qn("w:val"), "left")
    lvl.append(lvl_jc)
    ppr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), str(left))
    tabs.append(tab)
    ppr.append(tabs)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), str(left))
    ind.set(qn("w:hanging"), str(hanging))
    ppr.append(ind)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:after"), "80")
    spacing.set(qn("w:line"), "300")
    spacing.set(qn("w:lineRule"), "auto")
    ppr.append(spacing)
    lvl.append(ppr)
    if fmt == "bullet":
        rpr = OxmlElement("w:rPr")
        rfonts = OxmlElement("w:rFonts")
        rfonts.set(qn("w:ascii"), "Arial")
        rfonts.set(qn("w:hAnsi"), "Arial")
        rpr.append(rfonts)
        lvl.append(rpr)
    abstract.append(lvl)
    first_num_index = next(
        (idx for idx, child in enumerate(list(numbering)) if child.tag == qn("w:num")),
        len(numbering),
    )
    numbering.insert(first_num_index, abstract)
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    aid = OxmlElement("w:abstractNumId")
    aid.set(qn("w:val"), str(abstract_id))
    num.append(aid)
    numbering.append(num)


def assign_num(paragraph, num_id):
    ppr = paragraph._p.get_or_add_pPr()
    num_pr = ppr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        ppr.append(num_pr)
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_id_elem = OxmlElement("w:numId")
    num_id_elem.set(qn("w:val"), str(num_id))
    num_pr.extend([ilvl, num_id_elem])


def add_num_instance(doc, *, num_id, abstract_id):
    numbering = doc.part.numbering_part.element
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    aid = OxmlElement("w:abstractNumId")
    aid.set(qn("w:val"), str(abstract_id))
    num.append(aid)
    override = OxmlElement("w:lvlOverride")
    override.set(qn("w:ilvl"), "0")
    start_override = OxmlElement("w:startOverride")
    start_override.set(qn("w:val"), "1")
    override.append(start_override)
    num.append(override)
    numbering.append(num)


def add_inline(paragraph, text, *, base_size=11, base_color=None):
    pattern = re.compile(r"(\*\*.+?\*\*|`.+?`)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos:match.start()])
            set_run_font(run, size=base_size, color=base_color)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=base_size, color=base_color, bold=True)
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, ascii_font="Consolas", east_asia="Microsoft YaHei", size=max(8.5, base_size - 1), color=DARK_BLUE)
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "EEF2F6")
            run._r.get_or_add_rPr().append(shd)
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=base_size, color=base_color)


def strip_md(text):
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).replace("`", "")


def configure_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25
    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
    if "Code Block" not in [s.name for s in styles]:
        code_style = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    else:
        code_style = styles["Code Block"]
    code_style.font.name = "Consolas"
    code_style.font.size = Pt(8.5)
    code_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    code_style.paragraph_format.left_indent = Inches(0.18)
    code_style.paragraph_format.right_indent = Inches(0.18)
    code_style.paragraph_format.space_before = Pt(4)
    code_style.paragraph_format.space_after = Pt(6)
    code_style.paragraph_format.line_spacing = 1.0


def configure_section(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    section.different_first_page_header_footer = False


def add_header_footer(section):
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("神经网络—ICCD—ACMD 项目移交")
    set_run_font(run, size=9, color=MUTED, bold=True)
    run2 = p.add_run("    |    内部技术资料 · 2026-08-19")
    set_run_font(run2, size=8.5, color=MUTED)
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    r = fp.add_run("第 ")
    set_run_font(r, size=9, color=MUTED)
    add_field(fp, "PAGE")
    r = fp.add_run(" 页 / 共 ")
    set_run_font(r, size=9, color=MUTED)
    add_field(fp, "NUMPAGES")
    r = fp.add_run(" 页")
    set_run_font(r, size=9, color=MUTED)


def add_cover(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.add_run("\n\n\n")
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(16)
    r = kicker.add_run("项目移交手册  ·  研究原型冻结版")
    set_run_font(r, size=11, color=GOLD, bold=True)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    r = title.add_run("神经网络—ICCD—ACMD\n非平稳信号分解项目")
    set_run_font(r, size=28, color=NAVY, bold=True)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(32)
    r = sub.add_run("代码 · 文献 · 科研思路 · 实测结果 · 下一步任务")
    set_run_font(r, size=14, color=DARK_BLUE)
    table = doc.add_table(rows=5, cols=2)
    table.style = "Table Grid"
    values = [
        ("移交日期", "2026-08-19"),
        ("工作区", r"D:\signal analysis"),
        ("Git 基线", "main / d3831d93081032a6aaa0571c94c054781d0a5a67"),
        ("冻结配置", "stage2_iccd/configs/frozen_blind_v2.json"),
        ("当前判断", "研究原型可复现；第三组真实盲测尚未完成"),
    ]
    for i, (label, value) in enumerate(values):
        table.cell(i, 0).text = label
        table.cell(i, 1).text = value
        set_cell_shading(table.cell(i, 0), HEADER_FILL)
        for run in table.cell(i, 0).paragraphs[0].runs:
            set_run_font(run, size=10, bold=True, color=DARK_BLUE)
        for run in table.cell(i, 1).paragraphs[0].runs:
            set_run_font(run, size=9.5)
    set_table_fixed_geometry(table, [1700, 7660])
    set_table_borders(table)
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.space_before = Pt(28)
    r = note.add_run("给接手人的核心原则：先守住冻结基线，再做独立盲测；所有改动另建版本。")
    set_run_font(r, size=11, color=RISK_RED, bold=True)
    doc.add_page_break()


def make_widths(headers, rows):
    n = len(headers)
    if n == 2:
        return [2700, 6660]
    if n == 3:
        return [2100, 2100, 5160]
    if n == 4:
        return [1900, 1600, 1600, 4260]
    if n == 5:
        return [1600, 1300, 1300, 2700, 2460]
    return [9360 // n] * (n - 1) + [9360 - (9360 // n) * (n - 1)]


def add_md_table(doc, lines):
    def split(line):
        return [strip_md(x.strip()) for x in line.strip().strip("|").split("|")]
    headers = split(lines[0])
    data = [split(x) for x in lines[2:]]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, text in enumerate(headers):
        cell = table.cell(0, idx)
        cell.text = text
        set_cell_shading(cell, HEADER_FILL)
        for run in cell.paragraphs[0].runs:
            set_run_font(run, size=9, color=DARK_BLUE, bold=True)
    for row in data:
        cells = table.add_row().cells
        for idx in range(len(headers)):
            text = row[idx] if idx < len(row) else ""
            cells[idx].text = text
            for run in cells[idx].paragraphs[0].runs:
                set_run_font(run, size=8.7)
    widths = make_widths(headers, data)
    set_table_fixed_geometry(table, widths)
    set_table_borders(table)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)


def add_callout(doc, text, risk=False):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    set_cell_shading(cell, RISK_FILL if risk else LIGHT_FILL)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    add_inline(p, text, base_size=10, base_color=RISK_RED if risk else DARK_BLUE)
    for run in p.runs:
        run.bold = True if risk else run.bold
    set_table_fixed_geometry(table, [9360])
    set_table_borders(table, color="E4B7B7" if risk else "C6D2DF", size=5)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(1)


def render_markdown(doc, source):
    lines = source.splitlines()
    # Skip source title and metadata already represented on the cover.
    start = next(i for i, line in enumerate(lines) if line.startswith("> **接手人先读"))
    lines = lines[start:]
    i = 0
    code_mode = False
    code_lines = []
    current_decimal_num = None
    next_decimal_num = 20
    page_break_sections = {"## 3.", "## 5.", "## 6.", "## 9.", "## 11."}
    while i < len(lines):
        line = lines[i]
        is_decimal_line = bool(re.match(r"^\d+\. ", line))
        if not is_decimal_line and line.strip():
            current_decimal_num = None
        if line.startswith("```"):
            if not code_mode:
                code_mode = True
                code_lines = []
            else:
                p = doc.add_paragraph(style="Code Block")
                p.paragraph_format.keep_together = True
                p_pr = p._p.get_or_add_pPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "F2F4F7")
                p_pr.append(shd)
                for idx, code_line in enumerate(code_lines):
                    r = p.add_run(code_line)
                    set_run_font(r, ascii_font="Consolas", east_asia="Microsoft YaHei", size=8.5, color="263238")
                    if idx != len(code_lines) - 1:
                        r.add_break()
                code_mode = False
            i += 1
            continue
        if code_mode:
            code_lines.append(line)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-+", lines[i + 1]):
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            add_md_table(doc, table_lines)
            continue
        if not line.strip() or line.strip() == "---":
            i += 1
            continue
        if line.startswith("> "):
            add_callout(doc, line[2:].strip(), risk="不要执行" in line or "接手人先读" in line)
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_inline(p, line[4:], base_size=13, base_color=BLUE)
            i += 1
            continue
        if line.startswith("## "):
            if any(line.startswith(prefix) for prefix in page_break_sections) and len(doc.paragraphs) > 5:
                doc.add_page_break()
            p = doc.add_paragraph(style="Heading 1")
            add_inline(p, line[3:], base_size=16, base_color=BLUE)
            i += 1
            continue
        if re.match(r"^\d+\. \*\*", line):
            if current_decimal_num is None:
                current_decimal_num = next_decimal_num
                add_num_definition(
                    doc, num_id=current_decimal_num, abstract_id=current_decimal_num,
                    fmt="decimal", text="%1.", left=540, hanging=270,
                )
                next_decimal_num += 1
            p = doc.add_paragraph()
            assign_num(p, current_decimal_num)
            add_inline(p, re.sub(r"^\d+\.\s*", "", line), base_size=11)
            i += 1
            continue
        if re.match(r"^\d+\. ", line):
            if current_decimal_num is None:
                current_decimal_num = next_decimal_num
                add_num_definition(
                    doc, num_id=current_decimal_num, abstract_id=current_decimal_num,
                    fmt="decimal", text="%1.", left=540, hanging=270,
                )
                next_decimal_num += 1
            p = doc.add_paragraph()
            assign_num(p, current_decimal_num)
            add_inline(p, re.sub(r"^\d+\.\s*", "", line), base_size=11)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph()
            assign_num(p, 10)
            add_inline(p, line[2:], base_size=11)
            i += 1
            continue
        # Join wrapped prose until a structural line.
        para_lines = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if (not nxt.strip() or nxt.startswith(("#", "|", "- ", "> ", "```"))
                    or re.match(r"^\d+\. ", nxt)):
                break
            para_lines.append(nxt.strip())
            i += 1
        text = " ".join(para_lines)
        if text.startswith("`x_m") or text.startswith("`phi_m") or text.startswith("`theta") or text.startswith("`delta_f") or text.startswith("`applied_delta"):
            add_callout(doc, text, risk=False)
        else:
            p = doc.add_paragraph()
            add_inline(p, text, base_size=11)


def audit_document(doc):
    section = doc.sections[0]
    assert round(section.page_width.inches, 3) == 8.5
    assert round(section.page_height.inches, 3) == 11.0
    assert round(section.left_margin.inches, 3) == 1.0
    assert round(section.header_distance.inches, 3) == 0.492
    assert doc.styles["Normal"].font.size.pt == 11
    assert len(doc.tables) >= 10
    assert len(doc.paragraphs) >= 80


def main():
    doc = Document()
    configure_styles(doc)
    for section in doc.sections:
        configure_section(section)
        add_header_footer(section)
    add_num_definition(doc, num_id=10, abstract_id=10, fmt="bullet", text="•", left=540, hanging=270)
    add_num_definition(doc, num_id=11, abstract_id=11, fmt="decimal", text="%1.", left=540, hanging=270)
    add_cover(doc)
    render_markdown(doc, SOURCE.read_text(encoding="utf-8"))
    doc.core_properties.title = "神经网络—ICCD—ACMD 非平稳信号分解项目移交总览"
    doc.core_properties.subject = "代码、文献、科研思路、实验结果与下一步任务"
    doc.core_properties.author = "Codex / 项目组"
    doc.core_properties.comments = "compact_reference_guide preset; editorial_cover first-page pattern"
    audit_document(doc)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
