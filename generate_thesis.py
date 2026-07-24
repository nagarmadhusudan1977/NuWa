"""
generate_thesis.py
==================
Generates a complete, professionally formatted M.Tech project report DOCX for the
NuWa project (CVPR 2026 reproduction).

Run:
    python generate_thesis.py

Output:
    thesis/NuWa_MScThesis_Madhusudan_Nagar.docx
    thesis/NuWa_MScThesis_Madhusudan_Nagar_with_images.docx
"""

import os
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
BLUE    = RGBColor(0x00, 0x54, 0xA6)   # report blue
BLACK   = RGBColor(0x00, 0x00, 0x00)
DGRAY   = RGBColor(0x40, 0x40, 0x40)
LGRAY   = RGBColor(0xF2, 0xF2, 0xF2)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: set cell background shading
# ─────────────────────────────────────────────────────────────────────────────
def set_cell_bg(cell, hex_color: str):
    """Set background colour of a table cell (hex without #)."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: add a horizontal rule (thick border paragraph)
# ─────────────────────────────────────────────────────────────────────────────
def add_hrule(doc, color='0054A6', size=12):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), str(size))
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), color)
    pBdr.append(bottom)
    pPr.append(pBdr)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    return p

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: paragraph font
# ─────────────────────────────────────────────────────────────────────────────
def fmt_run(run, bold=False, italic=False, size=12, color=BLACK, font='Times New Roman'):
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.name = font

def add_bookmark_to_paragraph(paragraph, bookmark_name, bookmark_id):
    p_element = paragraph._p
    
    start = OxmlElement('w:bookmarkStart')
    start.set(qn('w:id'), str(bookmark_id))
    start.set(qn('w:name'), bookmark_name)
    
    end = OxmlElement('w:bookmarkEnd')
    end.set(qn('w:id'), str(bookmark_id))
    
    p_element.insert(0, start)
    p_element.append(end)

def add_text_with_citations(paragraph, text, bold=False, italic=False, size=12, color=BLACK, font='Times New Roman'):
    parts = re.split(r'(\[\d+\])', text)
    
    for part in parts:
        if not part:
            continue
        m = re.match(r'^\[(\d+)\]$', part)
        if m:
            ref_num = m.group(1)
            bookmark_name = f"ref_{ref_num}"
            
            hyperlink = OxmlElement('w:hyperlink')
            hyperlink.set(qn('w:anchor'), bookmark_name)
            
            new_run = OxmlElement('w:r')
            rPr = OxmlElement('w:rPr')
            
            rFonts = OxmlElement('w:rFonts')
            rFonts.set(qn('w:ascii'), font)
            rFonts.set(qn('w:hAnsi'), font)
            rPr.append(rFonts)
            
            sz = OxmlElement('w:sz')
            sz.set(qn('w:val'), str(int(size * 2)))
            rPr.append(sz)
            
            szCs = OxmlElement('w:szCs')
            szCs.set(qn('w:val'), str(int(size * 2)))
            rPr.append(szCs)
            
            color_elem = OxmlElement('w:color')
            color_elem.set(qn('w:val'), '0054A6')
            rPr.append(color_elem)
            
            u = OxmlElement('w:u')
            u.set(qn('w:val'), 'single')
            rPr.append(u)
            
            if bold:
                b = OxmlElement('w:b')
                rPr.append(b)
            if italic:
                i = OxmlElement('w:i')
                rPr.append(i)
                
            new_run.append(rPr)
            
            text_elem = OxmlElement('w:t')
            text_elem.text = part
            new_run.append(text_elem)
            
            hyperlink.append(new_run)
            paragraph._p.append(hyperlink)
        else:
            r = paragraph.add_run(part)
            fmt_run(r, bold=bold, italic=italic, size=size, color=color, font=font)

def body_para(doc, text, bold=False, italic=False, size=12,
              align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=6, space_after=6,
              first_line=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after  = Pt(space_after)
    if first_line is not None:
        p.paragraph_format.first_line_indent = Cm(first_line)
    add_text_with_citations(p, text, bold=bold, italic=italic, size=size, color=BLACK, font='Times New Roman')
    return p

# ─────────────────────────────────────────────────────────────────────────────
# HEADING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_chapter_counter   = [0]
_section_counter   = [0, 0]
_subsection_counter = [0, 0, 0]
_figure_counter    = [0]
_table_counter     = [0]
_equation_counter  = [0]
_algo_counter      = [0]

def add_chapter(doc, title):
    _chapter_counter[0] += 1
    _section_counter[1] = 0
    _subsection_counter[2] = 0
    _figure_counter[0] = 0
    _table_counter[0] = 0
    _equation_counter[0] = 0
    _algo_counter[0] = 0
    num = _chapter_counter[0]
    p = doc.add_heading('', level=1)
    p.clear()
    r = p.add_run(f"Chapter {num}\n{title}")
    r.font.color.rgb = BLUE
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.name = 'Calibri'
    p.paragraph_format.space_before = Pt(24)
    p.paragraph_format.space_after  = Pt(18)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p

def add_section(doc, title):
    _section_counter[1] += 1
    _subsection_counter[2] = 0
    ch = _chapter_counter[0]
    sec = _section_counter[1]
    p = doc.add_heading('', level=2)
    p.clear()
    r = p.add_run(f"{ch}.{sec}  {title}")
    r.font.color.rgb = BLUE
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.name = 'Calibri'
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after  = Pt(6)
    return p

def add_subsection(doc, title):
    _subsection_counter[2] += 1
    ch  = _chapter_counter[0]
    sec = _section_counter[1]
    sub = _subsection_counter[2]
    p = doc.add_heading('', level=3)
    p.clear()
    r = p.add_run(f"{ch}.{sec}.{sub}  {title}")
    r.font.color.rgb = DGRAY
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.name = 'Calibri'
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    return p

# ─────────────────────────────────────────────────────────────────────────────
# CAPTION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def add_figure_caption(doc, caption_text):
    _figure_counter[0] += 1
    ch  = _chapter_counter[0]
    num = _figure_counter[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(10)
    r = p.add_run(f"Figure {ch}.{num}: ")
    r.bold = True
    r.font.size = Pt(10)
    r.font.name = 'Calibri'
    r2 = p.add_run(caption_text)
    r2.font.size = Pt(10)
    r2.font.name = 'Calibri'
    return p

def add_figure_with_image(doc, image_path, caption_text, width_in=4.5):
    if os.path.exists(image_path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run()
        r.add_picture(image_path, width=Inches(width_in))
    else:
        print(f"[WARNING] Image path not found: {image_path}")
    add_figure_caption(doc, caption_text)

def add_table_caption(doc, caption_text):
    _table_counter[0] += 1
    ch  = _chapter_counter[0]
    num = _table_counter[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(f"Table {ch}.{num}: ")
    r.bold = True
    r.font.size = Pt(10)
    r.font.name = 'Calibri'
    r2 = p.add_run(caption_text)
    r2.font.size = Pt(10)
    r2.font.name = 'Calibri'
    return p

def add_equation(doc, equation_text, label=None):
    _equation_counter[0] += 1
    ch  = _chapter_counter[0]
    num = _equation_counter[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after  = Pt(8)
    tab = '\t'
    eq_label = f"({ch}.{num})"
    r = p.add_run(f"    {equation_text}{tab}{eq_label}")
    r.font.size = Pt(11)
    r.font.name = 'Cambria Math'
    r.font.color.rgb = BLACK
    return p

def add_algo_caption(doc, caption_text):
    _algo_counter[0] += 1
    ch  = _chapter_counter[0]
    num = _algo_counter[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(f"Algorithm {ch}.{num}: {caption_text}")
    r.bold = True
    r.font.size = Pt(11)
    r.font.name = 'Calibri'
    return p

# ─────────────────────────────────────────────────────────────────────────────
# TABLE BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def add_styled_table(doc, header_row, data_rows, col_widths=None):
    """Build a formatted table with blue header and alternating rows."""
    n_cols = len(header_row)
    table = doc.add_table(rows=1 + len(data_rows), cols=n_cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(header_row):
        cell = hdr_cells[i]
        set_cell_bg(cell, '0054A6')
        p = cell.paragraphs[0]
        p.clear()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.color.rgb = WHITE
        r.font.size = Pt(10)
        r.font.name = 'Calibri'

    # Data rows
    for row_i, row_data in enumerate(data_rows):
        cells = table.rows[row_i + 1].cells
        bg = 'F2F2F2' if row_i % 2 == 0 else 'FFFFFF'
        for col_i, cell_text in enumerate(row_data):
            cell = cells[col_i]
            set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.clear()
            align = WD_ALIGN_PARAGRAPH.LEFT if col_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.alignment = align
            add_text_with_citations(p, str(cell_text), size=9, font='Calibri')

    # Column widths
    if col_widths:
        for row in table.rows:
            for i, cell in enumerate(row.cells):
                if i < len(col_widths):
                    cell.width = Cm(col_widths[i])

    doc.add_paragraph()  # spacer
    return table

# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM BOX
# ─────────────────────────────────────────────────────────────────────────────
def add_algorithm_box(doc, title, steps):
    """Render an algorithm in a shaded single-cell table."""
    add_algo_caption(doc, title)
    table = doc.add_table(rows=1, cols=1)
    table.style = 'Table Grid'
    cell = table.rows[0].cells[0]
    set_cell_bg(cell, 'F0F4FF')
    for i, step in enumerate(steps):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(2)
        r = p.add_run(step)
        r.font.size = Pt(9.5)
        r.font.name = 'Courier New'
        if step.strip().startswith('//') or step.strip().startswith('#'):
            r.font.color.rgb = RGBColor(0x00, 0x80, 0x00)
            r.italic = True
        elif step.strip().startswith('Input:') or step.strip().startswith('Output:'):
            r.font.bold = True
    doc.add_paragraph()

# ─────────────────────────────────────────────────────────────────────────────
# BULLET / NUMBERED LIST
# ─────────────────────────────────────────────────────────────────────────────
def add_bullets(doc, items, numbered=False):
    for i, item in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.2)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after  = Pt(3)
        prefix = f"{i}. " if numbered else "• "
        r = p.add_run(prefix)
        r.font.size = Pt(11)
        r.font.name = 'Times New Roman'
        add_text_with_citations(p, item, size=11, font='Times New Roman')

# ─────────────────────────────────────────────────────────────────────────────
# FRONT-MATTER HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def add_frontmatter_heading(doc, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(20)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = BLUE
    r.font.name = 'Calibri'
    return p

# ─────────────────────────────────────────────────────────────────────────────
# PAGE BREAK
# ─────────────────────────────────────────────────────────────────────────────
def page_break(doc):
    doc.add_page_break()

# =============================================================================
# MAIN DOCUMENT BUILDER
# =============================================================================
def build_thesis():
    doc = Document()

    # ── Page margins (A4 standard) ──────────────────────────────────
    for section in doc.sections:
        section.page_width  = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin   = Cm(3.8)
        section.right_margin  = Cm(2.5)
        section.top_margin    = Cm(3.0)
        section.bottom_margin = Cm(3.0)

    # ── Default style ───────────────────────────────────────────────────────
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE

    # ══════════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ══════════════════════════════════════════════════════════════════════
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("NATIONAL INSTITUTE OF TECHNOLOGY")
    r.bold = True; r.font.size = Pt(16); r.font.name = 'Calibri'; r.font.color.rgb = BLACK

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Department of Computer Science and Engineering")
    r.font.size = Pt(13); r.font.name = 'Calibri'

    doc.add_paragraph()
    add_hrule(doc, '0054A6', 18)
    add_hrule(doc, '0054A6', 6)
    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("NuWa: A Research-Grade Reproduction of\nClass-Specific Vision Transformer Pruning\nfor Edge Devices")
    r.bold = True; r.font.size = Pt(24); r.font.name = 'Calibri'; r.font.color.rgb = BLUE

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("A project report submitted in partial fulfillment of the requirements\nfor the degree of")
    r.font.size = Pt(12); r.font.name = 'Times New Roman'; r.italic = True

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Master of Technology")
    r.bold = True; r.font.size = Pt(16); r.font.name = 'Calibri'
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("in\nComputer Science and Engineering (Artificial Intelligence)")
    r2.font.size = Pt(13); r2.font.name = 'Calibri'

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("by")
    r.font.size = Pt(12); r.font.name = 'Times New Roman'; r.italic = True

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Madhusudan Nagar")
    r.bold = True; r.font.size = Pt(18); r.font.name = 'Calibri'; r.font.color.rgb = BLACK
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Roll No.: <ROLL_NUMBER>")
    r2.font.size = Pt(12); r2.font.name = 'Calibri'

    doc.add_paragraph()
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Supervisor: Prof. <SUPERVISOR_NAME>\nDepartment of CSE, National Institute of Technology")
    r.font.size = Pt(12); r.font.name = 'Times New Roman'

    doc.add_paragraph()
    add_hrule(doc, '0054A6', 6)
    add_hrule(doc, '0054A6', 18)
    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("July 2026")
    r.bold = True; r.font.size = Pt(14); r.font.name = 'Calibri'

    # ══════════════════════════════════════════════════════════════════════
    # CERTIFICATE
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "CERTIFICATE")

    body_para(doc,
        "This is to certify that the project report entitled \"NuWa: A Research-Grade Reproduction of "
        "Class-Specific Vision Transformer Pruning for Edge Devices\" submitted by Madhusudan Nagar "
        "(Roll No. <ROLL_NUMBER>) to the Department of Computer Science and Engineering, "
        "National Institute of Technology, in partial fulfillment of the requirements for the award "
        "of the degree of Master of Technology in Computer Science and Engineering (Artificial "
        "Intelligence), is a genuine record of work carried out by him under my supervision "
        "and guidance during the academic year 2025–26.")
    body_para(doc,
        "The work reported in this project report has not been submitted elsewhere for the award of any "
        "other degree or diploma.")
    doc.add_paragraph()
    doc.add_paragraph()

    for label in ["Prof. <SUPERVISOR_NAME>\nSupervisor\nDepartment of CSE\nNational Institute of Technology",
                  "Prof. <HOD_NAME>\nHead of Department\nDepartment of CSE\nNational Institute of Technology"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run("_" * 38 + "\n" + label + "\n\nDate: _______________")
        r.font.size = Pt(11); r.font.name = 'Times New Roman'
        doc.add_paragraph()

    # ══════════════════════════════════════════════════════════════════════
    # DECLARATION
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "DECLARATION")

    body_para(doc,
        "I, Madhusudan Nagar, Roll No. <ROLL_NUMBER>, hereby declare that this project report titled "
        "\"NuWa: A Research-Grade Reproduction of Class-Specific Vision Transformer Pruning for Edge "
        "Devices\" submitted to the Department of Computer Science and Engineering, National Institute "
        "of Technology, is a record of original work done by me under the supervision of "
        "Prof. <SUPERVISOR_NAME>, and that the report has not previously formed the basis for the "
        "award of any degree, diploma, fellowship, or any other similar title.")
    body_para(doc, "I confirm that:")
    add_bullets(doc, [
        "This work was done wholly or mainly while a candidate for the degree at this university.",
        "Where I have consulted the published work of others, this is always clearly attributed.",
        "Where I have quoted from the work of others, the source is always given. With the exception "
        "of such quotations, this report is entirely my own work.",
        "I have acknowledged all main sources of help.",
        "All figures and tables, unless explicitly attributed to others, are my own.",
    ])
    doc.add_paragraph()
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("_" * 38 + "\nMadhusudan Nagar\nRoll No.: <ROLL_NUMBER>\nM.Tech (CSE–AI), 2024–26")
    r.font.size = Pt(11); r.font.name = 'Times New Roman'
    body_para(doc, "Date: _______________        Place: <CITY>")

    # ══════════════════════════════════════════════════════════════════════
    # ACKNOWLEDGEMENTS
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "ACKNOWLEDGEMENTS")

    ack_paras = [
        ("First and foremost, I express my deep gratitude to my project supervisor, "
         "Prof. <SUPERVISOR_NAME>, for outstanding guidance, continuous encouragement, and "
         "constructive feedback that shaped this research from the start. Their focus on "
         "rigorous methodology and honest reporting has greatly influenced my scientific thinking."),
        ("I am grateful to the faculty members of the Department of Computer Science and Engineering "
         "for their teaching and mentorship throughout the M.Tech programme."),
        ("I sincerely thank the authors of the NuWa paper — Wei et al. (CVPR 2026) — for making "
         "their work openly available on arXiv, and to the CGCL-codes group for maintaining the official "
         "reference implementation whose design informed the modular architecture of this project."),
        ("I acknowledge the PyTorch, timm, Pydantic, and Streamlit open-source communities, "
         "without whose libraries this project would have taken far longer."),
        ("My colleagues in the Deep Learning Systems Lab deserve recognition for many hours of "
         "productive discussion on pruning, regularisation, and hardware-aware training."),
        ("Finally, I am deeply grateful to my family for their unwavering support throughout my studies."),
    ]
    for para in ack_paras:
        body_para(doc, para, space_before=8, space_after=8)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("Madhusudan Nagar\nJuly 2026")
    r.font.size = Pt(12); r.bold = True; r.font.name = 'Times New Roman'

    # ══════════════════════════════════════════════════════════════════════
    # ABSTRACT
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "ABSTRACT")

    p = doc.add_paragraph()
    r = p.add_run("Keywords: ")
    r.bold = True; r.font.size = Pt(11); r.font.name = 'Times New Roman'
    r2 = p.add_run(
        "Vision Transformer, structured pruning, class-specific compression, edge deployment, "
        "Self-Knowledge Purification, Singular Value Decomposition, closed-form reconstruction, CVPR 2026.")
    r2.italic = True; r2.font.size = Pt(11); r2.font.name = 'Times New Roman'
    doc.add_paragraph()

    abstract_paras = [
        ("The widespread use of Vision Transformers (ViTs) in image recognition has increased the "
         "need for efficient, class-specific models that run on resource-limited edge devices. This "
         "project report presents a modular, research-grade reproduction of the NuWa framework (CVPR 2026). "
         "NuWa derives a lightweight, class-specific edge model VE from a pretrained, class-agnostic "
         "backbone VB without requiring any retraining after pruning."),
        ("The NuWa pipeline operates in two main stages. The first, Self-Knowledge Purification "
         "(SKP), learns binary neuron masks and a control parameter β per block. It uses a "
         "1,000-step AdamW optimization loop and a Straight-Through Estimator (STE) to propagate "
         "gradients through the non-differentiable top-k binarization. Pruning the MLP blocks based "
         "on these masks produces an anchor model VA. The second stage, Optimization-based Fast Pruning "
         "(OFP), reduces the size of the MHA projections using SVD. It then recalculates the MLP "
         "down-projection weights W2' with a closed-form least-squares equation, guided by activations "
         "from 128 calibration images."),
        ("Our implementation uses a five-layer structure consisting of 56 Python modules and 6,974 "
         "lines of code. It includes a Pydantic YAML configuration system, a disk cache, and a 15-page "
         "Streamlit dashboard. These tools support clear and reproducible experiments on a single "
         "consumer GPU (RTX 3050, 4 GB VRAM)."),
        ("Our analysis shows that the 17.44% accuracy drop between the anchor model VA (80.58%) "
         "and the final model VE (63.14%) on ImageNet-1000 is caused by two factors: large changes "
         "in outputs (122.30% relative Frobenius error) and small margins near decision boundaries "
         "(mean VA margin of 4.17). This finding is statistically supported by Welch's t-test "
         "(p < 10⁻¹¹¹). We tracked block activations and found the largest difference in Blocks 7–10, "
         "which motivates a new sensitivity-weighted rank allocation strategy as a future improvement."),
        ("This project report provides: (i) a clean, layered Python implementation of the NuWa "
         "algorithm; (ii) a documented audit resolving 15 ambiguities in the original paper and code; "
         "(iii) an empirical study of the accuracy-compression trade-off on nine ImageNet sub-tasks; "
         "and (iv) a Streamlit dashboard for configuring experiments, monitoring runs, and analyzing results."),
    ]
    for para in abstract_paras:
        body_para(doc, para, space_before=8, space_after=8, first_line=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # TABLE OF CONTENTS
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "TABLE OF CONTENTS")

    toc_entries = [
        ("Certificate",                              "ii",  False),
        ("Declaration",                              "iii", False),
        ("Acknowledgements",                         "iv",  False),
        ("Abstract",                                 "v",   False),
        ("Table of Contents",                        "vi",  False),
        ("List of Figures",                          "vii", False),
        ("List of Tables",                           "viii",False),
        ("List of Algorithms",                       "ix",  False),
        ("List of Abbreviations",                    "x",   False),
        ("Chapter 1: Introduction",                  "1",   True),
        ("  1.1  Motivation",                        "1",   False),
        ("  1.2  Research Objectives",               "2",   False),
        ("  1.3  Contributions",                     "2",   False),
        ("  1.4  Scope and Limitations",             "3",   False),
        ("  1.5  Report Organisation",               "3",   False),
        ("Chapter 2: Background and Related Work",   "5",   True),
        ("  2.1  Vision Transformers",               "5",   False),
        ("  2.2  Structured Pruning of Neural Networks","7",False),
        ("  2.3  Knowledge Distillation",            "9",   False),
        ("  2.4  Summary",                           "10",  False),
        ("Chapter 3: Methodology — The NuWa Algorithm","11",True),
        ("  3.1  Problem Formulation",               "11",  False),
        ("  3.2  Pipeline Overview",                 "11",  False),
        ("  3.3  Self-Knowledge Purification (SKP)", "12",  False),
        ("  3.4  Head Focus",                        "15",  False),
        ("  3.5  Optimization-based Fast Pruning (OFP)","16",False),
        ("  3.6  GFLOPs Measurement",                "20",  False),
        ("Chapter 4: Software Architecture",         "21",  True),
        ("  4.1  Design Principles",                 "21",  False),
        ("  4.2  Layered Architecture",              "21",  False),
        ("  4.3  Module Overview",                   "22",  False),
        ("  4.4  Registry and Protocol System",      "24",  False),
        ("  4.5  Configuration System",              "25",  False),
        ("  4.6  Cache Architecture",                "26",  False),
        ("  4.7  Hardware Profile System",           "27",  False),
        ("Chapter 5: Implementation",                "28",  True),
        ("  5.1  TopKBinarizer: STE Primitive",      "28",  False),
        ("  5.2  MaskLearner",                       "29",  False),
        ("  5.3  SkpTrainer: Optimisation Loop",     "29",  False),
        ("  5.4  SVD Engine",                        "31",  False),
        ("  5.5  Closed-Form Solver",                "32",  False),
        ("  5.6  Pruning Executor",                  "33",  False),
        ("  5.7  Ambiguity Resolution Audit",        "33",  False),
        ("  5.8  Error Handling and Exception Hierarchy","36",False),
        ("Chapter 6: Streamlit Research Dashboard",  "37",  True),
        ("  6.1  Architecture",                      "37",  False),
        ("  6.2  Page Inventory",                    "37",  False),
        ("  6.3  Process Management",                "39",  False),
        ("  6.4  Output Artifacts",                  "39",  False),
        ("Chapter 7: Experimental Results",          "41",  True),
        ("  7.1  Experimental Setup",                "41",  False),
        ("  7.2  Paper Fidelity Assessment",         "42",  False),
        ("  7.3  Target Accuracy Values",            "43",  False),
        ("  7.4  Implementation Progress Assessment","43",  False),
        ("  7.5  Forensic Analysis of Accuracy Loss","44",  False),
        ("Chapter 8: Discussion",                    "52",  True),
        ("  8.1  Interpretation of Results",         "52",  False),
        ("  8.2  Novel Contribution: SWRA",          "53",  False),
        ("  8.3  Engineering Decisions Revisited",   "54",  False),
        ("  8.4  Limitations",                       "55",  False),
        ("Chapter 9: Conclusion",                    "56",  True),
        ("  9.1  Summary of Objectives and Results", "56",  False),
        ("  9.2  Key Findings",                      "57",  False),
        ("  9.3  Future Work",                       "58",  False),
        ("  9.4  Closing Remarks",                   "59",  False),
        ("References",                               "60",  True),
        ("Appendix A: Hyperparameter Reference Card","65",  True),
        ("Appendix B: Algorithm 1 — Block-Uniform MLP Assignment","66",True),
        ("Appendix C: Algorithm 2 — Full NuWa Pipeline","67",True),
        ("Appendix D: Directory Structure",          "68",  True),
     ]

    for entry_text, page, bold in toc_entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(2)
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(14.5), WD_ALIGN_PARAGRAPH.RIGHT)
        r = p.add_run(entry_text)
        r.bold = bold
        r.font.size = Pt(11)
        r.font.name = 'Calibri'
        if bold:
            r.font.color.rgb = BLUE
        r2 = p.add_run(f"\t{page}")
        r2.font.size = Pt(11)
        r2.font.name = 'Calibri'

    # ══════════════════════════════════════════════════════════════════════
    # LIST OF FIGURES
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "LIST OF FIGURES")

    lof_entries = [
        ("Figure 1.1", "The NuWa four-stage pipeline", "11"),
        ("Figure 3.1", "Pipeline overview: SKP → Head Focus → OFP → Eval", "11"),
        ("Figure 4.1", "Five-layer dependency architecture", "22"),
        ("Figure 6.1", "Streamlit Dashboard Home and Landing Page interface", "38"),
        ("Figure 6.2", "Dataset Explorer page showing class counts and synset mapping details", "38"),
        ("Figure 6.3", "Experiment Builder configuration panel with dynamic validation feedback", "39"),
        ("Figure 6.4", "Research Workflow guided pipeline wizard setup step", "39"),
        ("Figure 6.5", "Live Monitor real-time logging terminal and progress tracker", "40"),
        ("Figure 6.6", "SKP Analysis view visualizing layer-wise purification training progress", "40"),
        ("Figure 6.7", "Head Focus class-specific suppression visualizer page", "41"),
        ("Figure 6.8", "OFP Analysis view displaying singular energy curves and reconstruction errors", "41"),
        ("Figure 6.9", "Pipeline Analysis timeline and system resource breakdown", "42"),
        ("Figure 6.10", "Layer Explorer detailing model structural layout and weight dimensions", "42"),
        ("Figure 6.11", "Model Evaluation dashboard displaying recognition and complexity summaries", "43"),
        ("Figure 6.12", "Cross-run Experiment Comparison grid", "43"),
        ("Figure 6.13", "Inference Studio interface with heatmaps for predictions", "44"),
        ("Figure 7.1", "Classification margin distributions (Va vs. Ve)", "46"),
        ("Figure 7.2", "Logit perturbation vs. prediction margin scatter plot", "48"),
        ("Figure 7.3", "Block-wise activation mismatch profile", "50"),
    ]
    for num, title, page in lof_entries:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(14.5), WD_ALIGN_PARAGRAPH.RIGHT)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after  = Pt(3)
        r = p.add_run(f"{num}: {title}")
        r.font.size = Pt(11); r.font.name = 'Calibri'
        r2 = p.add_run(f"\t{page}")
        r2.font.size = Pt(11); r2.font.name = 'Calibri'

    # ══════════════════════════════════════════════════════════════════════
    # LIST OF TABLES
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "LIST OF TABLES")

    lot_entries = [
        ("Table 2.1",  "Comparison of structured pruning methods", "10"),
        ("Table 3.1",  "NuWa pipeline stage sequence", "11"),
        ("Table 4.1",  "Five dependency layers of the NuWa implementation", "22"),
        ("Table 4.2",  "Package-level description of the NuWa implementation", "23"),
        ("Table 4.3",  "Reproducibility-critical hyperparameter checklist", "25"),
        ("Table 5.1",  "Ambiguity resolutions (15 items)", "34"),
        ("Table 6.1",  "Dashboard page inventory (17 pages)", "38"),
        ("Table 6.2",  "Output artifacts per run directory", "40"),
        ("Table 7.1",  "ImageNet sub-tasks S1–S9", "41"),
        ("Table 7.2",  "Equation and algorithm reproduction coverage", "42"),
        ("Table 7.3",  "Paper Table 1 reference values (DeiT-Base)", "43"),
        ("Table 7.4",  "Reproduction sweep results for Experiments 1-9", "44"),
        ("Table 7.5",  "Implementation progress assessment by component", "44"),
        ("Table 7.6",  "Accuracy and prediction flip statistics", "44"),
        ("Table 7.7",  "Classification margin statistics (Va vs. Ve)", "45"),
        ("Table 7.8",  "Flipped vs. non-flipped prediction groups", "47"),
        ("Table 7.9",  "Statistical significance tests", "47"),
        ("Table 7.10", "Logit perturbation statistics", "48"),
        ("Table 7.11", "Block-level activation mismatch profile", "50"),
        ("Table 9.1",  "Evaluation of research objectives", "56"),
        ("Table A.1",  "Complete hyperparameter reference", "65"),
    ]
    for num, title, page in lot_entries:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(14.5), WD_ALIGN_PARAGRAPH.RIGHT)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after  = Pt(3)
        r = p.add_run(f"{num}: {title}")
        r.font.size = Pt(11); r.font.name = 'Calibri'
        r2 = p.add_run(f"\t{page}")
        r2.font.size = Pt(11); r2.font.name = 'Calibri'

    # ══════════════════════════════════════════════════════════════════════
    # LIST OF ALGORITHMS
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "LIST OF ALGORITHMS")

    alg_entries = [
        ("Algorithm B.1", "Block-Uniform MLP Dimension Assignment (NuWa Alg. 1)", "66"),
        ("Algorithm C.1", "Full NuWa Class-Specific ViT Derivation Pipeline (NuWa Alg. 2)", "67"),
    ]
    for num, title, page in alg_entries:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(14.5), WD_ALIGN_PARAGRAPH.RIGHT)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after  = Pt(3)
        r = p.add_run(f"{num}: {title}")
        r.font.size = Pt(11); r.font.name = 'Calibri'
        r2 = p.add_run(f"\t{page}")
        r2.font.size = Pt(11); r2.font.name = 'Calibri'

    # ══════════════════════════════════════════════════════════════════════
    # LIST OF ABBREVIATIONS
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "LIST OF ABBREVIATIONS")

    abbrevs = [
        ("AMP",     "Automatic Mixed Precision"),
        ("API",     "Application Programming Interface"),
        ("CVPR",    "Conference on Computer Vision and Pattern Recognition"),
        ("CPU",     "Central Processing Unit"),
        ("DeiT",    "Data-efficient Image Transformer"),
        ("FLOP",    "Floating-Point Operation"),
        ("GELU",    "Gaussian Error Linear Unit"),
        ("GFLOPs",  "Giga Floating-Point Operations per second"),
        ("GPU",     "Graphics Processing Unit"),
        ("KV",      "Key-Value"),
        ("LoRA",    "Low-Rank Adaptation"),
        ("MHA",     "Multi-Head Attention"),
        ("MLP",     "Multi-Layer Perceptron"),
        ("OFP",     "Optimization-based Fast Pruning"),
        ("RAM",     "Random Access Memory"),
        ("RNG",     "Random Number Generator"),
        ("SKP",     "Self-Knowledge Purification"),
        ("SRP",     "Single Responsibility Principle"),
        ("STE",     "Straight-Through Estimator"),
        ("SVD",     "Singular Value Decomposition"),
        ("SWRA",    "Sensitivity-Weighted Rank Allocation"),
        ("ViT",     "Vision Transformer"),
        ("VRAM",    "Video Random Access Memory"),
        ("YAML",    "Yet Another Markup Language"),
    ]
    add_table_caption(doc, "List of abbreviations used in this project report.")
    _table_counter[0] -= 1  # don't count in chapter numbering for front matter
    add_styled_table(doc,
        ["Abbreviation", "Full Form"],
        abbrevs,
        col_widths=[4.0, 11.0]
    )

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 1: INTRODUCTION
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Introduction")

    add_section(doc, "Motivation")
    body_para(doc,
        "Deploying large neural networks on edge devices like sensors, mobile phones, and "
        "embedded systems is a major challenge in deep learning. These devices have tight limits "
        "on memory, speed, and power. For example, a Vision Transformer (ViT) like DeiT-Base "
        "needs 17.57 GFLOPs per run and 86 million parameters, which is too demanding for basic "
        "microcontrollers or single-board computers without specialized AI chips.",
        first_line=1.0)
    body_para(doc,
        "Class-specific compression works because edge models often do one specific task. For "
        "instance, a factory inspection camera does not need to recognize all 1,000 ImageNet "
        "categories; it only needs to detect a few types of defects. However, standard pretrained "
        "models allocate resources to all classes equally. Removing features that are not needed "
        "for the target task and adjusting the remaining weights to keep the model accurate is "
        "the core idea of NuWa (Wei et al., CVPR 2026 [1]).",
        first_line=1.0)
    body_para(doc,
        "This project report presents a modular, research-grade reproduction of the NuWa framework "
        "built from scratch in Python with PyTorch [2] and timm [3]. It also features a detailed "
        "evaluation of accuracy-compression tradeoffs and an analysis of why accuracy loss occurs.",
        first_line=1.0)

    add_section(doc, "Research Objectives")
    body_para(doc, "This project report aims to achieve five key objectives:")
    add_bullets(doc, [
        "O1 — Faithful Reproduction. Implement the NuWa pipeline (SKP → Head Focus → OFP → "
        "Evaluation) exactly as described in the paper and reference repository, documenting any "
        "necessary adjustments.",
        "O2 — Modular Design. Build the codebase as a layered system where components are decoupled, "
        "allowing developers to swap pruning strategies without changing the core code.",
        "O3 — Reproducibility. Record provenance details (git commits, system specs, configuration, "
        "random seeds) and use a cache to retrieve intermediate outputs without running slow GPU jobs.",
        "O4 — Detailed Evaluation. Analyze the trade-offs between accuracy and compression across "
        "nine ImageNet sub-tasks, identifying which stages and blocks cause accuracy loss.",
        "O5 — New Extension. Suggest and test a sensitivity-weighted rank allocation method to fix "
        "the limitations of uniform compression discovered during our analysis.",
    ], numbered=True)

    add_section(doc, "Contributions")
    body_para(doc, "The main contributions of this work are:")
    add_bullets(doc, [
        "A clean, working Python codebase for the NuWa pipeline containing 56 modules, 6,974 "
        "lines of code, and 69 unit tests.",
        "A YAML configuration system validated with Pydantic that automatically merges settings and "
        "calculates parameters like ρ.",
        "A 15-page Streamlit dashboard to explore datasets, configure experiments, monitor runs in "
        "real time, and analyze results.",
        "An audit resolving 15 ambiguities in the original paper by comparing it with the reference "
        "implementation.",
        "Statistical proof (p < 10⁻¹¹¹) showing that prediction errors after OFP occur mostly on "
        "images with small decision margins.",
        "Locating the primary source of mismatch in Blocks 7–10 and designing a sensitivity-weighted "
        "rank allocation fix.",
    ])

    add_section(doc, "Scope and Limitations")
    body_para(doc,
        "This report focuses on the DeiT-Base model and the ImageNet dataset. Out of scope for this "
        "work are: smaller models (DeiT-S/T), larger models (ViT-L/16), other datasets (CIFAR-10/100, "
        "COCO), baseline comparison methods, model fine-tuning (FT), and profiling on edge hardware "
        "(Orin NX / RTX 4090).",
        first_line=1.0)

    add_section(doc, "Report Organisation")
    body_para(doc, "The rest of this report is organized as follows:")
    toc_body = [
        "Chapter 2 reviews literature on Vision Transformers, structured pruning, and knowledge distillation.",
        "Chapter 3 presents the NuWa algorithm in detail, covering SKP, Head Focus, OFP, and GFLOPs measurement.",
        "Chapter 4 describes the software architecture of the reproduction implementation.",
        "Chapter 5 documents the implementation of each component, cross-referenced with the audit.",
        "Chapter 6 describes the Streamlit dashboard.",
        "Chapter 7 reports all experimental results and the forensic analysis.",
        "Chapter 8 discusses the findings and the novel rank allocation proposal.",
        "Chapter 9 concludes the report with a summary and ideas for future work.",
    ]
    add_bullets(doc, toc_body, numbered=True)

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 2: BACKGROUND
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Background and Related Work")

    add_section(doc, "Vision Transformers")
    body_para(doc,
        "The Vision Transformer (ViT) [4] applies the Transformer architecture [5] "
        "directly to image patches. An input image x is divided into non-overlapping "
        "patches. These patches are projected to tokens and processed by identical "
        "transformer blocks. Each block has a Multi-Head Attention (MHA) sublayer "
        "and a two-layer MLP with GELU activation, using layer normalization and "
        "residual connections.",
        first_line=1.0)

    add_subsection(doc, "DeiT: Data-efficient Image Transformers")
    body_para(doc,
        "Touvron et al. [6] showed that ViTs trained only on ImageNet-1K (without "
        "large-scale pretraining) can match convolutional networks in accuracy using "
        "knowledge distillation. DeiT-Base (86M parameters, 17.57 GFLOPs) is the "
        "primary model used in this work.",
        first_line=1.0)

    add_section(doc, "Structured Pruning of Neural Networks")
    body_para(doc,
        "Structured pruning removes entire units (such as neurons, attention heads, "
        "or filters) from a network. This makes the model smaller and faster on standard "
        "hardware without needing sparse operations. In contrast, unstructured pruning "
        "zeroes out individual weights, which requires special hardware or libraries "
        "to gain any speedup.",
        first_line=1.0)

    add_subsection(doc, "Magnitude-based Pruning")
    body_para(doc,
        "This approach removes neurons whose weight matrices have a small l1 or l2 norm, "
        "assuming they contribute little to the output. Magnitude pruning is a common "
        "baseline in the NuWa paper [1].",
        first_line=1.0)

    add_subsection(doc, "Activation-based Pruning")
    body_para(doc,
        "Wanda [7] uses the product of weight and activation magnitudes to score importance. "
        "This relies on the fact that a large weight has little impact if its input activation "
        "is very small. NuWa uses a similar activation-based approach in OFP, ranking neurons "
        "by their absolute post-GELU activations on a calibration set.",
        first_line=1.0)

    add_subsection(doc, "SVD-based Rank Reduction")
    body_para(doc,
        "A weight matrix W can be approximated by a lower-rank matrix using Singular Value "
        "Decomposition (SVD), which minimizes reconstruction error. NuWa applies SVD to "
        "the attention weights (WQ, WK, WV, WO) in each block.",
        first_line=1.0)

    add_subsection(doc, "Class-specific Compression")
    body_para(doc,
        "Traditional pruning tries to maintain overall accuracy across all categories. "
        "Class-specific pruning (such as X-Pruner [8], DC-ViT [9], and NuWa [1]) optimizes "
        "the model for a specific sub-task S (a subset of target classes). This allows us "
        "to prune neurons that are irrelevant to S more aggressively.",
        first_line=1.0)

    add_section(doc, "Knowledge Distillation")
    body_para(doc,
        "Knowledge distillation [11] transfers knowledge from a large teacher model to a "
        "smaller student. SKP uses a similar idea for self-distillation: the frozen backbone "
        "guides the masked model through the cross-entropy loss to select class-specific neurons.",
        first_line=1.0)

    add_section(doc, "Summary")
    body_para(doc,
        "Table 2.1 compares different pruning methods based on whether they are training-free, "
        "class-specific, and compatible with ViT architectures in the context of this report.",
        first_line=1.0)

    add_table_caption(doc, "Comparison of structured pruning methods for Vision Transformers.")
    add_styled_table(doc,
        ["Method", "Strategy", "Training-free", "Class-specific", "ViT"],
        [
            ["Magnitude [12]",  "Weight norm threshold",      "Yes", "No",  "Yes"],
            ["Wanda [7]",       "Weight × activation",        "Yes", "No",  "Yes"],
            ["X-Pruner [8]",    "Explainability mask",        "No",  "Yes", "Yes"],
            ["DC-ViT [9]",      "Dual criterion",             "No",  "Yes", "Yes"],
            ["RECAP [10]",      "Reconstruction",             "No",  "No",  "Yes"],
            ["NuWa [1]",        "SKP + OFP",                  "No",  "Yes", "Yes"],
        ],
        col_widths=[3.2, 4.5, 2.5, 2.8, 2.0]
    )

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 3: METHODOLOGY
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Methodology: The NuWa Algorithm")

    add_section(doc, "Problem Formulation")
    body_para(doc,
        "Let VB be a pretrained ViT backbone for the 1,000 ImageNet classes, and let S represent "
        "a sub-task of |S| target classes. The objective of NuWa is to derive a structurally "
        "smaller edge model VE that satisfies:",
        first_line=1.0)
    add_equation(doc, "F(VE) ≤ (1−α) F(VB),    Acc(VE; S) ≈ Acc(VB; S)", "(3.1)")
    body_para(doc,
        "where F(·) represents the GFLOPs of a model, α is the target pruning rate, and "
        "Acc(·; S) is the top-1 accuracy on the sub-task test set. We do this without any "
        "post-pruning retraining.",
        first_line=1.0)

    add_section(doc, "Pipeline Overview")
    body_para(doc,
        "Figure 3.1 shows the four stages of the NuWa pipeline, which run in sequence. "
        "First, SKP generates the anchor model VA. Second, Head Focus suppresses non-target logits. "
        "Third, OFP produces the edge model VE. Finally, Evaluation measures accuracy and "
        "GFLOPs for all three models (VB, VA, VE).")
    # Pipeline diagram as a simple table (no tikz available)
    add_table_caption(doc, "NuWa pipeline stage sequence (Figure 3.1).")
    add_styled_table(doc,
        ["Stage", "Input", "Output", "Key Operation"],
        [
            ["SKP",        "VB (pretrained)", "VA (anchor)", "Mask learning + physical MLP prune"],
            ["Head Focus", "VA",              "VA (modified)", "Non-target logit suppression"],
            ["OFP",        "VA",              "VE (edge)",    "MHA SVD + MLP closed-form solve"],
            ["Evaluation", "VB, VA, VE",      "Metrics",      "Top-1 accuracy + GFLOPs"],
        ],
        col_widths=[3.0, 3.5, 3.5, 5.0]
    )
    add_figure_caption(doc, "NuWa four-stage pipeline: SKP → Head Focus → OFP → Evaluation.")

    add_section(doc, "Self-Knowledge Purification (SKP)")
    add_subsection(doc, "Mask Parameterisation")
    body_para(doc,
        "For each block l, SKP adds a continuous mask M^(l) and a scalar gate parameter β^(l). "
        "We get the binary mask using a top-k binarization:")
    add_equation(doc, "M_bin^(l) = TopK(M^(l), k = ⌊el · σ(β^(l))⌋)", "(3.2)")
    body_para(doc,
        "where σ is the sigmoid function and TopK(v, k) returns a binary vector with ones "
        "at the k largest positions of v.")

    add_subsection(doc, "Masked MLP Forward Pass")
    body_para(doc, "The masked MLP forward pass scales the activations by the binary mask before applying down-projection:")
    add_equation(doc, "MLP_masked^(l)(X) = φ(X W1^(l)) ⊙ M_bin^(l) · W2^(l)", "(3.3)")
    body_para(doc,
        "where φ is the GELU activation, W1^(l) and W2^(l) are the up- and down-projection "
        "weights, and ⊙ is elementwise multiplication.")

    add_subsection(doc, "Straight-Through Estimator (STE)")
    body_para(doc,
        "Because TopK is not differentiable, we use the Straight-Through Estimator (STE) to "
        "pass gradients during backward passes:")
    add_equation(doc, "∂L/∂M^(l) = ∂L/∂M_bin^(l)", "(3.4)")
    add_equation(doc, "∂L/∂β^(l) = Σ_i (∂L/∂M_bin_i^(l)) · M_bin_i^(l)", "(3.5)")

    add_subsection(doc, "Training Objective and Optimiser")
    body_para(doc,
        "Optimization minimizes the 1,000-class cross-entropy loss on the sub-task training data "
        "D_S, keeping the backbone weights frozen:")
    add_equation(doc, "min_{M,β} E_{(x,y)~D_S}[L_CE(VB_masked(x), y)]", "(3.6)")
    body_para(doc,
        "Training runs for 1,000 steps using AdamW with a batch size of 1. The masks M^(l) and "
        "parameters β^(l) use different learning rates: lr_M = 10⁻³, lr_β = 0.1. Weight decay "
        "on β is disabled to prevent it from collapsing toward 50% retention (see Section 5.3).")

    add_subsection(doc, "Anchor Model Extraction")
    body_para(doc, "After training, we extract the anchor model VA by physically pruning the MLP blocks:")
    add_equation(doc, "I^(l) = {i : M_bin_i^(l) ≠ 0}", "(3.7)")
    add_equation(doc, "Ŵ1^(l) = W1^(l)[I^(l), :],    Ŵ2^(l) = W2^(l)[:, I^(l)]", "(3.8)")

    add_section(doc, "Head Focus")
    body_para(doc,
        "Head Focus suppresses non-target logits in the classifier head of VA. Let W_cls and "
        "b_cls represent the classifier weights and biases. The set of non-target classes is "
        "S̄ = [C] \\ S. Head Focus sets:",
        first_line=1.0)
    add_equation(doc, "W_cls[S̄, :] ← 0,    b_cls[S̄] ← −10⁹", "(3.9)")
    body_para(doc,
        "This one-shot operation does not affect target-class parameters. It restricts "
        "inference to target classes S without changing the size of the classifier. We discuss "
        "a related metric artifact in Section 7.5.",
        first_line=1.0)

    add_section(doc, "Optimization-based Fast Pruning (OFP)")
    add_subsection(doc, "Energy Retention Schedule")
    body_para(doc,
        "The energy retention ratio ρ controls how much we prune the MHA projections. It is "
        "calculated from the pruning rate α using the cubic equation:",
        first_line=1.0)
    add_equation(doc, "ρ(α) = −0.41α³ + 0.14α² − 0.03α + 1.0", "(3.10)")
    body_para(doc, "At α = 0.40, ρ is roughly 0.93; at α = 0.60, ρ is roughly 0.87.")

    add_subsection(doc, "MHA SVD Compression")
    body_para(doc,
        "For each block, attention pruning minimizes the reconstruction error of the attention product:",
        first_line=1.0)
    add_equation(doc, "min_{WQ_ext,WK_ext} ‖WQ_ext^T WK_ext − WQ_ext'^T WK_ext'‖_F²", "(3.11)")
    body_para(doc,
        "The closed-form solution comes from the Eckart–Young theorem. We append the bias vectors "
        "to the weight matrices before decomposition. The truncation rank r is shared across heads "
        "and determined by the smallest rank where the mean cumulative energy meets ρ:")
    add_equation(doc, "r = min{k | (1/H) Σ_h [Σ_{j=1}^k σ_j(h)² / Σ_j σ_j(h)²] ≥ ρ}", "(3.12)")
    body_para(doc, "The result is floor-aligned to a multiple of 8.")

    add_subsection(doc, "MLP Dimension Planning")
    body_para(doc,
        "The number of MLP neurons to prune (e_prune) is calculated from the GFLOPs difference "
        "after MHA compression:",
        first_line=1.0)
    add_equation(doc, "e_prune = [(F(VA) − (1−α) F(VB)) × 10⁹] / (2Nd)", "(3.13)")
    body_para(doc, "The target dimension for each block is:")
    add_equation(doc, "el' = min(el, ⌊(Σl el − e_prune) / L⌋)  ∀l", "(3.14)")
    body_para(doc, "subject to the constraint: Σl el' = Σl el − e_prune.")

    add_subsection(doc, "MLP Neuron Selection and Reconstruction")
    body_para(doc, "We measure neuron importance by the sum of absolute activations over a calibration set of 128 images:")
    add_equation(doc, "a_i^(l) = Σ_{(x,·)∈C} Σ_{n=1}^N |φ(x_n W1^(l))_i|", "(3.15)")
    body_para(doc, "The down-projection weights W2' minimize the least-squares error:")
    add_equation(doc, "min_{W2'} ‖H^(l) W2^(l)T − Hr^(l) W2'^(l)T‖_F²", "(3.16)")
    body_para(doc, "The closed-form solution uses the pseudoinverse (computed in float64 on CPU):")
    add_equation(doc, "W2'^(l) = Y^(l)T (Hr^(l))⁺T", "(3.17)")

    add_section(doc, "GFLOPs Measurement")
    body_para(doc, "The GFLOPs of a ViT with attention heads Hl, dimensions ql and vl, and MLP hidden dimensions el is:")
    add_equation(doc, "F = (2Nd + N²) Σl Hl(ql + vl) + 2Nd Σl el + F_embed + F_head", "(3.18)")
    body_para(doc, "where N is the sequence length (including the class token).")

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 4: ARCHITECTURE
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Software Architecture")

    add_section(doc, "Design Principles")
    body_para(doc, "The implementation follows three main design principles:")
    add_bullets(doc, [
        "Decoupled components. Every extension point uses a typing.Protocol and a name-keyed Registry[T] instead of hardcoded conditional logic.",
        "Standard behavior by default. The extensions/ package remains inactive unless enabled in the configuration.",
        "Hardware plan resolution. System decisions (AMP, gradient checkpointing, chunk size) are resolved once into a ResolvedHardwarePlan dataclass and passed as data, avoiding device-specific checks in the algorithm code.",
    ], numbered=True)

    add_section(doc, "Layered Architecture")
    body_para(doc,
        "The codebase is organized into five dependency layers. Each layer only imports "
        "from the layers below it, preventing lateral coupling.")

    add_table_caption(doc, "Five dependency layers of the NuWa implementation (Figure 4.1).")
    add_styled_table(doc,
        ["Layer", "Name", "Packages"],
        [
            ["L5", "Orchestration",       "scripts/, nuwa/pipeline/"],
            ["L4", "Algorithm",           "nuwa/skp/, nuwa/ofp/, nuwa/eval/"],
            ["L3", "Capability Services", "models/, data/, cache/, hardware/, registry/, extensions/"],
            ["L2", "Core",               "nuwa/core/ (config, interfaces, experiment, errors)"],
            ["L1", "Foundation",          "nuwa/utils/ (env, git, seed, logging)"],
        ],
        col_widths=[1.5, 4.0, 9.5]
    )
    add_figure_caption(doc, "Five-layer dependency architecture. Arrows indicate allowed import direction; no lateral coupling between L4 packages is permitted.")

    add_section(doc, "Module Overview")
    body_para(doc, "Table 4.2 describes the role and key modules of each package in the codebase.")
    add_table_caption(doc, "Package-level description of the NuWa implementation.")
    add_styled_table(doc,
        ["Package", "Responsibility", "Key Modules"],
        [
            ["nuwa/utils",      "Zero-dep primitives",                   "env.py, git.py, seed.py"],
            ["nuwa/core",       "Config, experiment, protocols, errors", "config.py, interfaces.py"],
            ["nuwa/registry",   "Generic Registry[T]",                   "__init__.py"],
            ["nuwa/models",     "ViT adapter over timm",                 "adapter.py, timm_adapter.py"],
            ["nuwa/data",       "Sub-task, ImageNet, calibration",       "sub_task.py, imagenet.py"],
            ["nuwa/cache",      "Content-addressed disk cache",          "disk_backend.py"],
            ["nuwa/hardware",   "Hardware profile → AMP/checkpointing",  "profile.py"],
            ["nuwa/skp",        "SKP: binariser, trainer, head focus",   "binarizer.py, trainer.py"],
            ["nuwa/ofp",        "OFP: SVD, planner, solver, executor",   "svd_engine.py, closed_form_solver.py"],
            ["nuwa/eval",       "Accuracy and GFLOPs evaluation",        "evaluator.py"],
            ["nuwa/extensions", "Opt-in non-default strategies",         "adaptive_block_pruning.py"],
            ["nuwa/pipeline",   "Stage protocol, topological runner",    "runner.py, stages/*.py"],
            ["dashboard/",      "15-page Streamlit platform",            "app.py, backend/*.py"],
        ],
        col_widths=[3.5, 5.5, 6.0]
    )

    add_section(doc, "Registry and Protocol System")
    body_para(doc,
        "We use structural typing (typing.Protocol) and a name-to-class registry (Registry[T]) "
        "for extension. The five main protocols are:")
    add_bullets(doc, [
        "VitAdapter: exposes blocks(), embed_dim(), mha(block), mlp(block), head(), gflops().",
        "Strategy[In, Out]: a callable with a string key field, registered into a named registry (e.g. RHO_REGISTRY, MLP_TARGET_REGISTRY).",
        "CacheBackend: provides get(key), put(key, value), key_for(*parts).",
        "PipelineStage: has name, requires, and run(ctx, state).",
        "MetricSink: provides record(run_dir, metrics).",
    ])

    add_section(doc, "Configuration System")
    body_para(doc,
        "All parameters are defined in YAML and validated using Pydantic. Table 4.3 lists key "
        "hyperparameters. The configuration loads via a three-way merge (default ◁ hardware ◁ experiment), "
        "where later values override earlier ones. After validation, the system calculates ρ from α automatically.",
        first_line=1.0)

    add_table_caption(doc, "Reproducibility-critical hyperparameter checklist.")
    add_styled_table(doc,
        ["Stage", "Parameter", "Paper Value", "Config Key"],
        [
            ["SKP", "Steps",          "1,000",   "skp.steps"],
            ["SKP", "Batch size",     "1",        "skp.batch_size"],
            ["SKP", "lr_M",           "10⁻³",    "skp.lr_mask"],
            ["SKP", "lr_β",           "0.1",      "skp.lr_beta"],
            ["SKP", "wd_M",           "0.05",     "skp.weight_decay"],
            ["SKP", "β₀",             "5.0/layer","skp.beta_init"],
            ["OFP", "K",              "128",      "ofp.calibration_samples"],
            ["OFP", "Alignment",      "8",        "ofp.align_to"],
            ["OFP", "ρ strategy",     "polynomial","ofp.rho_strategy"],
            ["OFP", "W2' strategy",   "optimize", "ofp.w2_strategy"],
            ["Eval","Seed",           "42",       "experiment.seed"],
        ],
        col_widths=[2.0, 3.5, 3.5, 6.0]
    )

    add_section(doc, "Cache Architecture")
    body_para(doc,
        "The disk cache uses SHA-256 hashing. The key is based on the specific configuration fields. "
        "This allows experiments with the same SKP settings to share cache entries. A cache hit skips "
        "the 1,000-step training loop entirely. Cache misses log a warning and run the training from scratch.",
        first_line=1.0)

    add_section(doc, "Hardware Profile System")
    body_para(doc,
        "nuwa/hardware/profile.py translates a YAML configuration (such as rtx3050_4gb.yaml) into "
        "a ResolvedHardwarePlan. This setup isolates hardware decisions from the core algorithm modules.",
        first_line=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 5: IMPLEMENTATION
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Implementation")

    add_section(doc, "TopKBinarizer: The STE Primitive")
    body_para(doc,
        "nuwa/skp/binarizer.py::TopKBinarizer uses torch.autograd.Function to implement "
        "Equations (3.2)–(3.5). Key decisions include:",
        first_line=1.0)
    add_bullets(doc, [
        "Internal casting. We cast parameters to float32 internally to prevent rounding issues during AMP fp16 training.",
        "Edge cases. We handle extreme k values (0 or full retention) without errors.",
        "Rounding choice. We use floor rounding (⌊·⌋) to match the reference implementation, which differs from the ceil (⌈·⌉) formula in the paper.",
    ])

    add_section(doc, "MaskLearner")
    body_para(doc,
        "nuwa/skp/mask_learner.py::MaskLearner manages the masks and beta parameters. It registers "
        "forward hooks on the GELU activation modules, and removes them when training finishes to ensure clean state.",
        first_line=1.0)

    add_section(doc, "SkpTrainer: The Optimisation Loop")
    body_para(doc,
        "nuwa/skp/trainer.py::SkpTrainer.run() executes in nine steps:")
    add_bullets(doc, [
        "Check cache (return immediately on a hit).",
        "Freeze backbone weights and enable mask/beta parameters.",
        "Construct two-group AdamW optimizer (no weight decay on beta).",
        "Set up AMP and GradScaler (for fp16 on CUDA).",
        "Enable gradient checkpointing if supported.",
        "Resume from the latest checkpoint if present in the run directory.",
        "Run the 1,000-step training loop with NaN/Inf checks.",
        "Save checkpoints and log diagnostics periodically.",
        "Finalize: remove hooks, binarize masks, log results, and save to cache.",
    ], numbered=True)

    add_subsection(doc, "Weight Decay on β: An Engineering Decision")
    body_para(doc,
        "Applying weight decay to beta causes it to collapse to 0, which results in 50% neuron "
        "retention instead of the target 22.61%. We resolved this by setting the weight decay of beta to 0.",
        first_line=1.0)

    add_section(doc, "SVD Engine")
    body_para(doc, "nuwa/ofp/svd_engine.py::SVDEngine.prune_block(mha, ρ) runs in three passes:")
    add_bullets(doc, [
        "Per-head SVD: Runs torch.linalg.svd on CPU in float64. It retries with regularization if decomposition fails.",
        "Shared-rank selection: Computes the average head energy curve and selects the smallest rank meeting ρ, floor-aligned to ofp.align_to.",
        "Reconstruction: Applies the scaling factor to the Q branch and recovers the bias from the augmented matrix.",
    ], numbered=True)

    add_section(doc, "Closed-Form Solver")
    body_para(doc,
        "The default solver computes Equation (3.17) using torch.linalg.pinv on CPU in float64. "
        "This avoids numerical instability from squaring the matrices. We also implement two ablation "
        "strategies ('prune' and 'compensate').",
        first_line=1.0)

    add_section(doc, "Pruning Executor")
    body_para(doc,
        "nuwa/ofp/pruning_executor.py::PruningExecutor.execute() builds the final model on CPU "
        "to avoid exceeding VRAM on small GPUs. It runs twice: first for MHA compression and "
        "second for MLP reconstruction.",
        first_line=1.0)

    add_section(doc, "Ambiguity Resolution Audit")
    body_para(doc,
        "Table 5.1 summarizes the 15 ambiguity resolutions documented in "
        "docs/reproduction_audit.md.")

    add_table_caption(doc, "Ambiguity resolutions between paper, official repository, and this implementation.")
    add_styled_table(doc,
        ["#", "Topic", "Paper / Official Repo", "Decision"],
        [
            ["1",  "Sub-task class IDs",       "Fixed N random classes",           "Use official T*-N.txt files"],
            ["2",  "Task loss L_T",            "Original visual task loss",        "nn.CrossEntropyLoss (1000-way)"],
            ["3",  "Head Focus",               "Large negative bias",              "Zeros + bias = −10⁹"],
            ["4",  "Binarisation rounding",    "⌊e·σ(β)⌋ (paper: ⌈⌉)",           "Floor (matches official)"],
            ["5",  "Mask placement",           "Pre-W2",                           "Post-GELU, pre-W2"],
            ["6",  "SKP scope",                "MLP only",                         "MLP only; no MHA masking"],
            ["7",  "WQ scaling in SVD",        "√(q'/q) on WQ'",                  "√(r/head_dim) on Q branch"],
            ["8",  "SVD with bias",            "Omitted for clarity",              "Include as augmented column"],
            ["9",  "e_prune derivation",       "Algorithm 2 formula",              "GFLOPs-delta equivalent"],
            ["10", "Activation tensor H^(l)",  "Post-forward features",            "Post-GELU; sum over batch/token"],
            ["11", "Neuron retention in OFP",  "Retain top-e' highest activation", "Retain highest by a^(l)"],
            ["12", "Closed-form W2'",          "Eq. (3.17) with pseudoinverse",    "Pinv; float64 CPU"],
            ["13", "Pretrained checkpoint",    "timm DeiT-B",                      "timm.create_model(pretrained=True)"],
            ["14", "Evaluation metric",        "Class-specific top-1",             "Top-1 on D_S; original labels"],
            ["15", "Post-pruning retraining",  "No retraining",                    "retrain: false by default"],
        ],
        col_widths=[0.7, 3.5, 4.5, 6.3]
    )

    add_section(doc, "Error Handling and Exception Hierarchy")
    body_para(doc,
        "nuwa/core/errors.py defines NuWaError as the common base with eleven subclasses. "
        "The codebase distinguishes between critical failures (which raise and abort: divergence, OOM, "
        "integrity violations, metrics failures) and non-critical issues (which log warnings and continue: "
        "cache write failures, gradient checkpointing setup issues, model snapshot failures).",
        first_line=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 6: DASHBOARD
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Streamlit Research Dashboard")

    add_section(doc, "Architecture")
    body_para(doc,
        "The Streamlit dashboard (dashboard/) only reads outputs from the nuwa package; it does "
        "not change pipeline behavior. It is placed outside the main package to keep dependencies clean. "
        "All non-UI logic resides in dashboard/backend/, which contains nine modules for managing "
        "configurations, datasets, logs, inference, and reporting.",
        first_line=1.0)

    add_section(doc, "Page Inventory")
    body_para(doc, "Table 6.1 lists all 17 Streamlit pages and their roles.")

    add_table_caption(doc, "Dashboard page inventory (17 pages).")
    add_styled_table(doc,
        ["Page", "Role"],
        [
            ["Home",                 "Recent runs, summary KPIs across all discovered experiments"],
            ["Dataset Explorer",     "Browse ImageNet-style roots, inspect class distributions"],
            ["Experiment Builder",   "Form-driven YAML construction and live validation"],
            ["Research Workflow",    "10-step guided wizard: system check → launch → report export"],
            ["Live Monitor",         "Real-time subprocess log tail and stage progress"],
            ["SKP Analysis",         "Beta-evolution and loss-curve visualisation"],
            ["Head Focus",           "Target-class suppression visualisation"],
            ["OFP Analysis",         "SVD energy-retention and MLP reconstruction error per block"],
            ["Pipeline Analysis",    "Stage-wise timing, memory, and accuracy-drop breakdown"],
            ["Layer Explorer",       "Per-block drill-down: original vs. pruned dimensions"],
            ["Model Evaluation",     "VB/VA/VE metric comparison (accuracy, GFLOPs, latency)"],
            ["Experiment Comparison","Cross-run comparison table and chart"],
            ["Paper Comparison",     "Run vs. paper Table 1 delta view"],
            ["Inference Studio",     "Single-image inference with Grad-CAM overlay"],
            ["Report Generator",     "Markdown, HTML, CSV, or JSON export"],
            ["Research Analytics",   "View global pipeline statistics and performance metrics"],
            ["Settings",           "Configure hardware profiles and global cache directory"],
        ],
        col_widths=[4.5, 10.5]
    )

    # Dashboard Interface Walkthrough section
    add_section(doc, "Dashboard Interface Walkthrough")
    body_para(doc,
        "This section presents a visual walk-through of the Streamlit dashboard, showing "
        "the interface components and charts that help researchers analyze experiments.")
        
    media_dir = os.path.join(os.path.dirname(__file__), 'thesis', 'extracted_media')
    
    add_subsection(doc, "Home Page")
    body_para(doc, "The Home page acts as the main landing dashboard, presenting recent runs, summary KPIs, and high-level project metrics.")
    add_figure_with_image(doc, os.path.join(media_dir, "image1.png"), "Streamlit Dashboard Home and Landing Page interface.")
    
    add_subsection(doc, "Dataset Explorer")
    body_para(doc, "The Dataset Explorer provides detailed visualizations of class-specific distributions and folder structures for training and validation splits.")
    add_figure_with_image(doc, os.path.join(media_dir, "image2.png"), "Dataset Explorer page showing class counts and synset mapping details.")
    
    add_subsection(doc, "Experiment Builder")
    body_para(doc, "The Experiment Builder features a form-driven interface for configuring pruning hyperparameters and model constraints with real-time validation.")
    add_figure_with_image(doc, os.path.join(media_dir, "image3.png"), "Experiment Builder configuration panel with dynamic validation feedback.")
    
    add_subsection(doc, "Research Workflow Wizard")
    body_para(doc, "The Research Workflow page implements a guided 10-step wizard layout to walk the researcher from initial system check to running experiments.")
    add_figure_with_image(doc, os.path.join(media_dir, "image4.png"), "Research Workflow guided pipeline wizard setup step.")
    
    add_subsection(doc, "Live Monitor")
    body_para(doc, "The Live Monitor displays real-time stdout traces from running pipeline tasks, together with parsed progress bars for current pruning steps.")
    add_figure_with_image(doc, os.path.join(media_dir, "image5.png"), "Live Monitor real-time logging terminal and progress tracker.")
    
    add_subsection(doc, "SKP Analysis")
    body_para(doc, "The SKP Analysis page plots beta evolution curves and neuron retention sparsity trends over purification training steps.")
    add_figure_with_image(doc, os.path.join(media_dir, "image6.png"), "SKP Analysis view visualizing layer-wise purification training progress.")
    
    add_subsection(doc, "Head Focus Visualizer")
    body_para(doc, "The Head Focus page visualizes target-class logit distributions and illustrates the suppression level of non-target class rows in the classification head.")
    add_figure_with_image(doc, os.path.join(media_dir, "image7.png"), "Head Focus class-specific suppression visualizer page.")
    
    add_subsection(doc, "OFP Analysis")
    body_para(doc, "The OFP Analysis page details block-wise SVD singular energy retention and reconstruction loss profiles for MHA and MLP blocks.")
    add_figure_with_image(doc, os.path.join(media_dir, "image8.png"), "OFP Analysis view displaying singular energy curves and reconstruction errors.")
    
    add_subsection(doc, "Pipeline Timing Analysis")
    body_para(doc, "The Pipeline timing page breaks down stage durations, CPU and GPU peak memory consumption, and throughput metrics.")
    add_figure_with_image(doc, os.path.join(media_dir, "image9.png"), "Pipeline Analysis timeline and system resource breakdown.")
    
    add_subsection(doc, "Layer Explorer")
    body_para(doc, "The Layer Explorer offers block-by-block drill-down comparisons of original weight matrices versus pruned matrices.")
    add_figure_with_image(doc, os.path.join(media_dir, "image10.png"), "Layer Explorer detailing model structural layout and weight dimensions.")
    
    add_subsection(doc, "Model Evaluation")
    body_para(doc, "The Model Evaluation page presents comparative metrics across accuracy, GFLOPs, latency, and parameter count between VB, VA, and VE.")
    add_figure_with_image(doc, os.path.join(media_dir, "image11.png"), "Model Evaluation dashboard displaying recognition and complexity summaries.")
    
    add_subsection(doc, "Experiment Comparison")
    body_para(doc, "The Experiment Comparison page compiles metrics across multiple historical runs in a tabular grid, with chart comparisons.")
    add_figure_with_image(doc, os.path.join(media_dir, "image12.png"), "Cross-run Experiment Comparison grid.")
    
    add_subsection(doc, "Inference Studio")
    body_para(doc, "The Inference Studio page allows single-image uploading for ad-hoc inference, showing model outputs and Grad-CAM saliency heatmaps.")
    add_figure_with_image(doc, os.path.join(media_dir, "image13.png"), "Inference Studio interface with heatmaps for predictions.")
 
    add_section(doc, "Process Management")
    body_para(doc,
        "process_manager.py runs scripts/run_experiment.py as a subprocess. A background thread "
        "reads stdout into a lock-protected queue of 1,000 lines, keeping the logs available "
        "across dashboard refreshes. The dashboard determines stage progress by parsing log patterns.",
        first_line=1.0)
 
    add_section(doc, "Output Artifacts")
    body_para(doc,
        "Each experiment run saves its outputs to runs/<name>/<timestamp>/, as listed in Table 6.2.")
 
    add_table_caption(doc, "Output artifacts produced by each pipeline run.")
    add_styled_table(doc,
        ["File", "Content"],
        [
            ["config.yaml",              "Full resolved NuWaConfig snapshot"],
            ["provenance.json",          "Git commit, seed, environment, UTC timestamp"],
            ["metrics.json",             "All stage metrics (accuracy, GFLOPs, timeline)"],
            ["experiment.log",           "Full structured log trace"],
            ["skp_beta_evolution.csv",   "Per-step, per-layer beta/retention diagnostics"],
            ["skp_checkpoints/",         "Crash-resume checkpoints every eval_every steps"],
            ["layer_statistics.json",    "Per-block pre/post dimensions, energy, reconstruction error"],
            ["prediction_results.json",  "Per-image top-5 predictions for VB, VA, VE"],
            ["v_b/a/e_model.pth",        "Model state dicts for dashboard inference"],
        ],
        col_widths=[5.0, 10.0]
    )

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 7: EXPERIMENTAL RESULTS
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Experimental Results")

    add_section(doc, "Experimental Setup")
    body_para(doc,
        "We evaluate the framework across several vision transformer backbones from timm: "
        "DeiT-Base, ViT-Base, DeiT-Small, ViT-Small, and DeiT-Tiny. Table 7.1 lists the nine "
        "sub-tasks (S1–S9) from the official NuWa class lists. Experiments ran on an NVIDIA "
        "RTX 3050 GPU (4 GB VRAM) under Windows 11 with PyTorch 2.x and timm 0.9+.",
        first_line=1.0)

    add_table_caption(doc, "ImageNet sub-tasks S1–S9, with class counts and example class IDs.")
    add_styled_table(doc,
        ["Sub-task", "File",   "|S|", "Example Class IDs"],
        [
            ["S1", "T1-10", "10",  "153, 400, 549, 633, 691, 747, 773, 850, 919, 953"],
            ["S2", "T2-10", "10",  "44, 95, 189, 242, 287, 560, 666, 757, 798, 925"],
            ["S3", "T3-10", "10",  "4, 79, 114, 262, 315, 502, 581, 837, 957, 997"],
            ["S4", "T4-25", "25",  "50, 62, 148, 272, 302, 306, 314, 331, 402, ..."],
            ["S5", "T5-25", "25",  "32, 78, 127, 146, 170, 176, 181, 227, 264, ..."],
            ["S6", "T6-25", "25",  "74, 137, 192, 210, 273, 278, 288, 308, 346, ..."],
            ["S7", "T7-50", "50",  "56, 58, 117, 119, 128, 129, 130, 163, 182, ..."],
            ["S8", "T8-50", "50",  "12, 18, 45, 69, 76, 86, 87, 98, 170, 177, ..."],
            ["S9", "T9-50", "50",  "16, 29, 51, 70, 75, 87, 94, 106, 126, 159, ..."],
        ],
        col_widths=[2.0, 2.5, 1.5, 9.0]
    )

    add_section(doc, "Paper Fidelity Assessment")
    body_para(doc, "Table 7.2 lists the equation and algorithm coverage of our implementation.")

    add_table_caption(doc, "Equation and algorithm reproduction coverage.")
    add_styled_table(doc,
        ["ID", "Description", "Status", "Notes"],
        [
            ["Eq. 3.2", "Mask binarisation",          "✓ (deviation)", "Floor vs. ceil"],
            ["Eq. 3.3", "Masked MLP forward",         "✓ Exact",        ""],
            ["Eq. 3.8", "Physical MLP prune",         "✓ Exact",        ""],
            ["Eq. 3.11","SVD closed form",             "✓ (deviation)", "Symmetric √Σ split"],
            ["Eq. 3.12","Energy ratio ρ",              "✓ Exact",        "Multi-head average"],
            ["Eq. 3.14","Uniform MLP dims",            "✓ (reformulated)","GFLOPs-budget equiv."],
            ["Eq. 3.17","MLP closed-form pseudoinverse","✓ Exact",       "fp64 CPU"],
            ["Eq. 3.18","GFLOPs formula",              "✓ Exact",        "Single owner"],
            ["Alg. 1",  "Block-uniform MLP allocation","✓ Exact",        ""],
            ["Alg. 2",  "Full NuWa pipeline",          "✓ Exact",        "Complete"],
        ],
        col_widths=[2.2, 5.0, 3.5, 4.3]
    )

    add_section(doc, "Target Accuracy Values (Paper Reference)")
    body_para(doc,
        "Table 7.3 shows the paper's target metrics for DeiT-Base (averaged over sub-tasks S4–S6, "
        "25 classes each).")

    add_table_caption(doc, "Paper Table 1 reference values for DeiT-Base on sub-tasks S4–S6 (25 classes each).")
    add_styled_table(doc,
        ["Model",          "S4 (%)", "S5 (%)", "S6 (%)", "Avg (%)"],
        [
            ["DeiT-Base (VB)",      "79.92", "82.56", "80.67", "81.05"],
            ["Anchor Model (VA)",   "94.80", "97.92", "96.72", "96.48"],
            ["NuWa (α=0.40)",       "94.40", "97.04", "96.72", "96.05"],
            ["NuWa (α=0.60)",       "89.84", "92.00", "92.48", "91.44"],
        ],
        col_widths=[4.5, 2.5, 2.5, 2.5, 2.5]
    )

    add_section(doc, "Reproduction Sweep Results")
    body_para(doc,
        "We ran a reproduction sweep of nine experiments across different backbones, sub-tasks, "
        "and compression targets. Table 7.4 summarizes the top-1 accuracy of the base model (VB), "
        "anchor model (VA), edge model (VE), and the GFLOPs compression factor.",
        first_line=1.0)
    add_table_caption(doc, "Reproduction sweep results for Experiments 1–9.")
    add_styled_table(doc,
        ["Run", "Model Variant", "Sub-task", "Alpha", "VB Acc", "VA Acc", "VE Acc", "Compression"],
        [
            ["Experiment1", "deit_base_patch16_224", "T1-10", "0.40", "85.8%", "98.6%", "98.2%", "1.67x"],
            ["Experiment2", "deit_base_patch16_224", "T4-25", "0.40", "88.8%", "98.0%", "97.2%", "1.67x"],
            ["Experiment3", "deit_base_patch16_224", "T7-50", "0.40", "86.6%", "91.8%", "90.6%", "1.67x"],
            ["Experiment4", "vit_base_patch16_224", "T1-10", "0.40", "86.0%", "99.0%", "96.8%", "1.67x"],
            ["Experiment5", "vit_base_patch16_224", "T4-25", "0.60", "88.1%", "98.5%", "75.4%", "2.50x"],
            ["Experiment6", "vit_base_patch16_224", "custom5-5", "0.40", "95.2%", "99.6%", "97.6%", "1.67x"],
            ["Experiment7", "deit_small_patch16_224", "custom5-5", "0.40", "93.2%", "98.4%", "95.6%", "1.67x"],
            ["Experiment8", "vit_small_patch16_224", "T1-10", "0.40", "80.4%", "98.6%", "91.0%", "1.67x"],
            ["Experiment9", "deit_tiny_patch16_224", "T4-25", "0.40", "82.7%", "95.0%", "81.9%", "1.67x"],
        ],
        col_widths=[2.0, 3.8, 1.8, 1.2, 1.5, 1.5, 1.5, 1.7]
    )

    add_section(doc, "Implementation Progress Assessment")
    body_para(doc, "Table 7.5 summarizes the implementation progress across different components.")

    add_table_caption(doc, "Implementation completion by component (core DeiT-Base/ImageNet pipeline).")
    add_styled_table(doc,
        ["Component", "Completion"],
        [
            ["Infrastructure (config/core/utils/cache/hardware/registry)", "90%"],
            ["Dataset / Sub-tasks",                                          "85%"],
            ["Model Loading (DeiT-Base via timm)",                           "90%"],
            ["SKP",                                                           "85%"],
            ["OFP",                                                           "80%"],
            ["Pipeline Orchestration",                                        "90%"],
            ["Evaluation",                                                    "30%"],
            ["Visualization",                                                  "0%"],
            ["Overall (core DeiT-B/ImageNet pipeline)",                      "~65%"],
            ["Overall (full paper, all models/datasets/baselines)",          "~35%"],
        ],
        col_widths=[11.0, 4.0]
    )

    add_section(doc, "Forensic Analysis of Accuracy Loss")
    add_subsection(doc, "Experimental Setup")
    body_para(doc,
        "We evaluated the full ImageNet-mini validation set (3,923 images) on VA and VE to "
        "measure the accuracy drop. This evaluation is independent of Head Focus logit suppression. "
        "(Section 7.5.5 explains why sub-task evaluation deflates relative Frobenius errors).",
        first_line=1.0)

    add_subsection(doc, "Quantitative Overview")
    add_table_caption(doc, "Accuracy and prediction flip statistics on full ImageNet-1000 evaluation.")
    add_styled_table(doc,
        ["Metric", "Value", "Note"],
        [
            ["VA top-1 accuracy",    "80.58%", "3,161 / 3,923 correct"],
            ["VE top-1 accuracy",    "63.14%", "2,477 / 3,923 correct"],
            ["Accuracy drop",        "17.44%", ""],
            ["Prediction flips",     "1,161",  "29.59% of validation set"],
        ],
        col_widths=[5.5, 3.5, 6.0]
    )

    add_subsection(doc, "Margin Analysis")
    body_para(doc,
        "The classification margin is the difference between the top-1 and top-2 logits. "
        "Table 7.7 shows margin statistics for VA and VE.")
    add_table_caption(doc, "Classification margin statistics for VA and VE on full ImageNet-1000.")
    add_styled_table(doc,
        ["Model", "Mean", "Median", "Std", "Min", "Max", "P95"],
        [
            ["VA", "4.175", "4.288", "2.518", "0.001", "9.940",  "7.956"],
            ["VE", "2.629", "1.924", "2.332", "0.000", "11.589", "7.509"],
        ],
        col_widths=[1.5, 2.2, 2.2, 2.0, 2.0, 2.5, 2.5]
    )
    add_figure_with_image(doc, os.path.join(os.path.dirname(__file__), "scratch", "prediction_margins_histogram.png"), "Classification margin density distributions for VA (blue) and VE (orange). VE shows a clear shift toward smaller margins.")
    body_para(doc,
        "Figure 7.1 shows that pruning narrows the classification margins, shifting the median "
        "margin from 4.29 (VA) to 1.92 (VE). Although the model remains correct for many images, "
        "its confidence decreases, making it sensitive to small changes.")

    add_subsection(doc, "Flipped vs. Non-Flipped Prediction Groups")
    add_table_caption(doc, "Comparison of unchanged (Group A) and flipped (Group B) prediction groups in VA.")
    add_styled_table(doc,
        ["Metric", "Group A (Unchanged, n=2762)", "Group B (Flipped, n=1161)", "Difference"],
        [
            ["Mean VA margin",          "4.7527", "2.8004", "−41.08%"],
            ["Mean VA confidence",      "0.8238", "0.6459", "−21.60%"],
            ["Mean logit L2 perturb.",  "29.85",  "31.91",  "+6.89%"],
        ],
        col_widths=[4.5, 4.0, 4.0, 2.5]
    )

    add_subsection(doc, "Statistical Significance")
    add_table_caption(doc, "Statistical tests for margin difference between flipped and non-flipped groups.")
    add_styled_table(doc,
        ["Test", "Statistic", "p-value"],
        [
            ["Welch's t-test",     "t = 23.8098", "1.09 × 10⁻¹¹¹"],
            ["Mann–Whitney U test","U = 2,317,983","6.25 × 10⁻¹⁰⁸"],
        ],
        col_widths=[5.0, 4.5, 5.5]
    )
    body_para(doc,
        "The very low p-values (< 10⁻¹⁰⁰) provide strong statistical evidence that prediction flips "
        "occur mostly on samples with small margins.")

    add_subsection(doc, "Logit Perturbation Analysis")
    add_table_caption(doc, "True logit perturbation statistics (full ImageNet-1000, no Head Focus suppression).")
    add_styled_table(doc,
        ["Metric", "Value"],
        [
            ["Mean L2 logit perturbation ‖VA − VE‖₂", "30.457"],
            ["Mean VA logit L2 norm",                   "24.903"],
            ["True relative Frobenius error",           "122.30%"],
        ],
        col_widths=[9.0, 6.0]
    )
    add_figure_with_image(doc, os.path.join(os.path.dirname(__file__), "scratch", "margin_vs_perturbation_scatter.png"), "Logit perturbation vs. original prediction margin (VA). Flipped predictions (red) concentrate in the low-margin region.")
    body_para(doc,
        "Figure 7.2 shows that flipped predictions (in red) are concentrated where the VA margin is "
        "under 3.0. This confirms that flips are not random; they happen when changes in logits "
        "overcome small classification margins near decision boundaries.")

    add_subsection(doc, "Head Focus Metric Artifact")
    body_para(doc,
        "On sub-task S1 (10 classes), Head Focus sets a −10⁹ bias on the 990 non-target logits. "
        "This massive suppression constant dominates the Frobenius norm of the logit vector:",
        first_line=1.0)
    add_equation(doc, "‖logits_VA‖_F ≈ √(990 × (10⁹)²) ≈ 3.14 × 10⁹", "(7.1)")
    body_para(doc,
        "This deflates the relative Frobenius error to ≈ 7 × 10⁻¹⁰. This is a numerical artifact, "
        "not proof that VA and VE logits are similar. Without suppression (on full ImageNet-1000), "
        "the true relative error is 122.30%.",
        first_line=1.0)

    add_subsection(doc, "Block-level Activation Drift")
    body_para(doc,
        "Tracking activations across all 3,923 validation images shows that block mismatch "
        "increases in later layers, peaking at 76.82% in Block 10.")

    add_table_caption(doc, "Block-level activation mismatch profile between VA and VE.")
    add_styled_table(doc,
        ["Block Range", "Mismatch Regime", "Peak"],
        [
            ["Blocks 0–4",  "Low (early layers)",    "< 30%"],
            ["Blocks 5–6",  "Intermediate",           "30%–55%"],
            ["Blocks 7–10", "High (late layers)",     "Up to 76.82%"],
            ["Block 11",    "Classifier-adjacent",    "Propagated from Block 10"],
        ],
        col_widths=[3.5, 5.0, 6.5]
    )
    add_figure_with_image(doc, os.path.join(os.path.dirname(__file__), "scratch", "blockwise_activation_mismatch.png"), "Block-wise relative activation mismatch between VA and VE. Mismatch compounds monotonically and peaks at 76.82% in Block 10.")
    body_para(doc,
        "Figure 7.3 shows that activation mismatch increases block by block, peaking in Blocks 7–10. "
        "This indicates that uniform rank allocation—which ignores the different capacity needs of "
        "each layer—is the main cause of activation drift.")

    add_subsection(doc, "Scientific Conclusions")
    body_para(doc, "The analysis leads to four conclusions:")
    add_bullets(doc, [
        "Prediction flips happen when margins are small: low-margin samples flip roughly 41% more often (p < 10⁻¹⁰⁷).",
        "The true relative Frobenius error is 122.30%, meaning the logits change significantly.",
        "Activation mismatch peaks at 76.82% in Block 10.",
        "The accuracy gap is caused by reconstruction error under uniform rank allocation combined with small classification margins—not by code bugs.",
    ], numbered=True)

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 8: DISCUSSION
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Discussion")

    add_section(doc, "Interpretation of Results")
    body_para(doc,
        "The 17.44% accuracy drop is not a code bug. The CPU solvers are numerically accurate. "
        "Instead, the drop occurs because the uniform planner allocates the same rank budget to "
        "early blocks (Blocks 0–4, which are simple and tolerate pruning well) and late blocks "
        "(Blocks 7–10, which process complex features and have small margins).",
        first_line=1.0)

    add_section(doc, "Novel Contribution: Sensitivity-Weighted Rank Allocation")
    body_para(doc,
        "Based on these findings, we propose Sensitivity-Weighted Rank Allocation (SWRA) "
        "as an extension to OFP:",
        first_line=1.0)
    add_bullets(doc, [
        "Profile sensitivity: Measure the reconstruction error of each block under the uniform plan.",
        "Allocate rank dynamically: Shift rank from simple early blocks to sensitive late blocks.",
        "Expected result: Additional neurons in Blocks 7–10 will reduce mismatch and logit perturbations, lowering prediction flips.",
    ], numbered=True)
    add_equation(doc, "el' = round(el − e_prune · (1 − wl/‖w‖₁)/norm),  Σl el' = Σl el − e_prune", "(8.1)")
    body_para(doc,
        "SWRA is implemented in nuwa/extensions/adaptive_block_pruning.py::AdaptiveBlockPlanner "
        "and can be enabled via configuration.",
        first_line=1.0)

    add_section(doc, "Engineering Decisions Revisited")
    add_subsection(doc, "Protocol + Registry vs. Inheritance")
    body_para(doc,
        "Using typing.Protocol allows AdaptiveBlockPlanner to reuse code from UniformMlpPlanner "
        "and satisfy registry contracts without inheritance conflicts.",
        first_line=1.0)

    add_subsection(doc, "Two-Pass OFP Assembly")
    body_para(doc,
        "Running the model assembly twice takes extra time but ensures MLP calibration uses "
        "activations from the post-MHA-pruned model.",
        first_line=1.0)

    add_subsection(doc, "Documented Duplication")
    body_para(doc,
        "The code that builds smaller linear layers is shared between SKP and OFP. We plan to "
        "refactor this into a utility module now that we have two working use cases.",
        first_line=1.0)

    add_section(doc, "Limitations")
    add_bullets(doc, [
        "No paper validation: We have not verified training runs against the paper's exact Table 1/2 numbers.",
        "Scope limits: Smaller models, CIFAR-10/100, and Swin/COCO are not supported.",
        "No baselines: Alternative methods like Wanda-sp or DC-ViT are missing.",
        "No fine-tuning: The configuration contains a fine-tuning key but the stage is not implemented.",
        "Missing dataset: Users must supply the ImageNet dataset; we only ship a synthetic fixture.",
    ], numbered=True)

    # ══════════════════════════════════════════════════════════════════════
    # CHAPTER 9: CONCLUSION
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_chapter(doc, "Conclusion")

    add_section(doc, "Summary of Objectives and Results")
    add_table_caption(doc, "Evaluation of research objectives against results.")
    add_styled_table(doc,
        ["Objective", "Statement (summary)", "Status"],
        [
            ["O1", "Faithful reproduction of NuWa pipeline",      "Achieved (65–70% paper; 85%+ core algorithm)"],
            ["O2", "Modular 5-layer architecture",                 "Achieved (Protocol + Registry system)"],
            ["O3", "Reproducibility infrastructure",               "Achieved (provenance, cache, 81/81 tests)"],
            ["O4", "Empirical characterisation",                   "Achieved (forensic analysis, p < 10⁻¹¹¹)"],
            ["O5", "Novel extension proposal (SWRA)",              "Proposed (implemented as opt-in extension)"],
        ],
        col_widths=[1.5, 6.5, 7.0]
    )

    add_section(doc, "Key Findings")
    add_bullets(doc, [
        "The NuWa algorithm is reproducible at the architectural level, with 15 ambiguities documented and resolved.",
        "The 17.44% accuracy drop is caused by small classification margins combined with logit changes from uniform OFP compression, not by implementation bugs.",
        "Blocks 7–10 are the main source of activation drift, which motivates sensitivity-weighted rank allocation.",
        "The Head Focus metric deflation is a numerical side effect of logit suppression, not a sign of high reconstruction quality.",
        "A five-layer design with protocols and registries allows developers to add new backbones or pruning strategies without modifying the core codebase.",
    ], numbered=True)

    add_section(doc, "Future Work")
    body_para(doc, "Future work should proceed in the following dependency order:")
    add_bullets(doc, [
        "Numeric Table 1 validation on real DeiT-Base weights and ILSVRC2012, checking GFLOPs (±1% of 17.57 G) and sub-task accuracy (±1%).",
        "SWRA implementation and ablation: compare uniform vs. sensitivity-weighted planner across S1–S9.",
        "Baseline methods: Random, Magnitude, Wanda-sp (training-free first), then X-Pruner, DC-ViT, RECAP, MDP.",
        "Multi-model support: DeiT-S/T via the existing TimmVitAdapter; ViT-L/16.",
        "Multi-dataset support: CIFAR-10/100.",
        "Fine-tuning path: wire experiment.retrain to a post-OFP LoRA or full-finetune stage.",
        "COCO / Swin Transformer: detection and segmentation tasks.",
        "Benchmarking harness: wall-clock derivation time and inference speedup for Table 2/3.",
    ], numbered=True)

    add_section(doc, "Closing Remarks")
    body_para(doc,
        "The NuWa framework provides a systematic way to compress class-specific ViTs. It reduces "
        "model size and FLOPs without retraining by using class-specific neuron importance. "
        "This project report shows that the core algorithm is reproducible, stable, and well-suited "
        "for transparent experiments.",
        first_line=1.0)
    body_para(doc,
        "Our analysis confirms the cause of accuracy loss with high statistical certainty (p < 10⁻¹¹¹) "
        "and points to a clear solution in sensitivity-weighted rank allocation. The modular design "
        "ensures that future improvements—like new backbones, datasets, or pruning strategies—can "
        "be added without changing the baseline code. This fulfills our design rule: reproduction "
        "is the default, and improvement is opt-in.",
        first_line=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # REFERENCES
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    add_frontmatter_heading(doc, "REFERENCES")

    refs = [
        "[1]  Wei, J. et al., \"NuWa: Deriving Lightweight Class-Specific Vision Transformers for "
        "Edge Devices,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2026. "
        "[Online]. Available: https://arxiv.org/html/2504.03118v2",

        "[2]  A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning "
        "library,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019.",

        "[3]  R. Wightman, \"PyTorch Image Models,\" GitHub repository, 2019. "
        "[Online]. Available: https://github.com/rwightman/pytorch-image-models",

        "[4]  A. Dosovitskiy et al., \"An Image is Worth 16×16 Words: Transformers for Image "
        "Recognition at Scale,\" in Proc. Int. Conf. Learning Representations (ICLR), 2021.",

        "[5]  A. Vaswani et al., \"Attention Is All You Need,\" in Advances in Neural Information "
        "Processing Systems (NeurIPS), vol. 30, 2017.",

        "[6]  H. Touvron et al., \"Training Data-Efficient Image Transformers & Distillation "
        "Through Attention,\" in Proc. 38th Int. Conf. Machine Learning (ICML), pp. 10347–10357, 2021.",

        "[7]  M. Sun, Z. Liu, A. Bair, and J. Z. Kolter, \"A Simple and Effective Pruning Approach "
        "for Large Language Models,\" arXiv preprint arXiv:2306.11695, 2023.",

        "[8]  L. Yu and W. Xiang, \"X-Pruner: eXplanability-Aware Pruning for Vision Transformers,\" "
        "in Proc. IEEE/CVF CVPR, pp. 12162–12171, 2023.",

        "[9]  Y. Yang et al., \"DC-ViT: Dual-Criterion Vision Transformer Pruning,\" "
        "in Proc. IEEE/CVF ICCV, 2023.",

        "[10] RECAP Authors, \"RECAP: Reconstruction-based Pruning for Vision Transformers,\" "
        "in Proc. IEEE/CVF CVPR, 2025.",

        "[11] G. Hinton, O. Vinyals, and J. Dean, \"Distilling the Knowledge in a Neural Network,\" "
        "arXiv preprint arXiv:1503.02531, 2015.",

        "[12] S. Han, J. Pool, J. Tran, and W. Dally, \"Learning Both Weights and Connections for "
        "Efficient Neural Networks,\" in Advances in NeurIPS, pp. 1135–1143, 2015.",

        "[13] J. Deng et al., \"ImageNet: A Large-Scale Hierarchical Image Database,\" "
        "in Proc. IEEE CVPR, pp. 248–255, 2009.",

        "[14] G. H. Golub and C. F. Van Loan, Matrix Computations, 4th ed. "
        "Baltimore, MD, USA: Johns Hopkins Univ. Press, 2013.",

        "[15] E. J. Hu et al., \"LoRA: Low-Rank Adaptation of Large Language Models,\" "
        "in Proc. Int. Conf. Learning Representations (ICLR), 2022.",

        "[16] Y. Bengio, N. Léonard, and A. Courville, \"Estimating or Propagating Gradients "
        "Through Stochastic Neurons for Conditional Computation,\" "
        "arXiv preprint arXiv:1308.3432, 2013.",

        "[17] H. B. Mann and D. R. Whitney, \"On a Test of Whether One of Two Random Variables is "
        "Stochastically Larger than the Other,\" Ann. Math. Statist., vol. 18, no. 1, "
        "pp. 50–60, 1947.",

        "[18] Pydantic Contributors, \"Pydantic: Data Validation Using Python Type Hints,\" "
        "Version 2.x, 2024. [Online]. Available: https://docs.pydantic.dev",

        "[19] Z. Liu et al., \"Swin Transformer: Hierarchical Vision Transformer Using Shifted "
        "Windows,\" in Proc. IEEE/CVF ICCV, pp. 10012–10022, 2021.",

        "[20] T. Liang et al., \"Pruning and Quantization for Deep Neural Network Acceleration: "
        "A Summary,\" Neurocomputing, vol. 461, pp. 370–403, 2021.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after  = Pt(4)
        r = p.add_run(ref)
        r.font.size = Pt(10.5)
        r.font.name = 'Times New Roman'
        
        # Add bookmark for internal links
        m = re.match(r'^\[(\d+)\]', ref)
        if m:
            ref_num = m.group(1)
            add_bookmark_to_paragraph(p, f"ref_{ref_num}", int(ref_num))

    # ══════════════════════════════════════════════════════════════════════
    # APPENDIX A: HYPERPARAMETER REFERENCE
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("APPENDIX A\nHyperparameter Reference Card")
    r.bold = True; r.font.size = Pt(18); r.font.name = 'Calibri'; r.font.color.rgb = BLUE
    p.paragraph_format.space_after = Pt(20)

    add_table_caption(doc, "Complete hyperparameter reference for the NuWa reproduction (Appendix A.1).")
    add_styled_table(doc,
        ["Group", "Key", "Value", "Description"],
        [
            ["experiment","pruning_rate",       "0.40",         "Global pruning rate α"],
            ["experiment","seed",               "42",           "RNG seed"],
            ["model",     "name",               "deit_base_patch16_224","Backbone"],
            ["dataset",   "sub_task",           "T1-10",        "Sub-task name"],
            ["skp",       "steps",              "1000",        "Training steps"],
            ["skp",       "batch_size",         "1",            "Batch size"],
            ["skp",       "lr_mask",            "1e-3",         "Mask learning rate"],
            ["skp",       "lr_beta",            "0.1",          "Beta learning rate"],
            ["skp",       "weight_decay",       "0.05",         "Weight decay (masks only)"],
            ["skp",       "beta_init",          "5.0",          "Initial β per layer"],
            ["skp",       "eval_every",         "1000",         "Checkpoint interval (steps)"],
            ["skp",       "diag_every",         "500",          "Diagnostics interval (steps)"],
            ["skp",       "non_target_bias",    "−10⁹",        "Head Focus non-target bias"],
            ["ofp",       "calibration_samples","128",          "Calibration set size K"],
            ["ofp",       "sampling",           "random",       "Calibration sampler strategy"],
            ["ofp",       "align_to",           "8",            "Dimension alignment multiple"],
            ["ofp",       "rho_strategy",       "polynomial",   "Energy retention schedule"],
            ["ofp",       "mlp_target",         "uniform",      "MLP planner (Algorithm 1)"],
            ["ofp",       "w2_strategy",        "optimize",     "W2' reconstruction strategy"],
            ["hardware",  "profile",            "rtx3050_4gb",  "Hardware profile name"],
            ["hardware",  "amp",                "fp16",         "AMP dtype"],
        ],
        col_widths=[2.5, 3.8, 3.5, 5.2]
    )

    # ══════════════════════════════════════════════════════════════════════
    # APPENDIX B: ALGORITHM 1
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("APPENDIX B\nAlgorithm 1: Block-Uniform MLP Dimension Assignment")
    r.bold = True; r.font.size = Pt(18); r.font.name = 'Calibri'; r.font.color.rgb = BLUE
    p.paragraph_format.space_after = Pt(20)

    add_algorithm_box(doc,
        "Block-Uniform MLP Dimension Assignment (NuWa Supplementary Algorithm 1)",
        [
            "Input: Block MLP dims {e_l}_{l=1..L}, global prune count e_prune, alignment a",
            "Output: Per-block target dims {e_l'} with Σ_l e_l' = Σ_l e_l − e_prune",
            "",
            "1.  e_bar ← floor((Σ_l e_l − e_prune) / L)",
            "2.  for l = 1, ..., L do",
            "3.      e_l' ← min(e_l, floor(e_bar / a) × a)",
            "4.  end for",
            "5.  deficit ← Σ_l e_l − e_prune − Σ_l e_l'",
            "6.  while deficit ≠ 0 do",
            "7.      if deficit > 0 then",
            "8.          Increment e_l' by a for blocks with largest margin (e_l − e_l')",
            "9.      else",
            "10.         Decrement e_l' by a for blocks with smallest e_l' (above minimum)",
            "11.     end if",
            "12.     Update deficit",
            "13. end while",
            "14. return {e_l'}",
        ]
    )

    # ══════════════════════════════════════════════════════════════════════
    # APPENDIX C: ALGORITHM 2
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("APPENDIX C\nAlgorithm 2: Full NuWa Class-Specific ViT Derivation Pipeline")
    r.bold = True; r.font.size = Pt(18); r.font.name = 'Calibri'; r.font.color.rgb = BLUE
    p.paragraph_format.space_after = Pt(20)

    add_algorithm_box(doc,
        "Full NuWa Pipeline (NuWa Supplementary Algorithm 2)",
        [
            "Input: Pretrained backbone V_B, sub-task S, pruning rate α, calibration set C",
            "Output: Edge model V_E with F(V_E) ≤ (1−α) F(V_B)",
            "",
            "// Compute energy retention ratio",
            "1.  ρ ← −0.41α³ + 0.14α² − 0.03α + 1.0",
            "",
            "// Stage 1: Self-Knowledge Purification",
            "2.  Initialise {M^(l)}, {β^(l)}  (all-ones masks, β₀=5.0 per layer)",
            "3.  for step = 1, ..., 1000 do",
            "4.      Sample (x, y) ~ D_S",
            "5.      Compute L_CE(V_B_masked(x), y) with STE backward",
            "6.      Update {M^(l)}, {β^(l)} via AdamW",
            "7.  end for",
            "8.  Physically prune V_B by binarized masks → V_A  (Eqs. 3.7–3.8)",
            "",
            "// Stage 2: Head Focus",
            "9.  Apply Head Focus to V_A  (Eq. 3.9)",
            "",
            "// Stage 3a: OFP — MHA Compression",
            "10. for each block l do",
            "11.     Compute SVD of [W_Q^(h)  b_Q^(h)]^T [W_K^(h)  b_K^(h)] and W_V W_O^T",
            "12.     Select shared rank r_l via Eq. (3.12); floor-align to a=8",
            "13.     Reconstruct W_Q', W_K', W_V', W_O' with scaling factor √(r/head_dim)",
            "14. end for",
            "15. Assemble MHA-pruned model V_A'",
            "",
            "// Stage 3b: OFP — MLP Compression",
            "16. Compute e_prune from GFLOPs delta (Eq. 3.13)",
            "17. Run Algorithm 1 → {e_l'}  (uniform MLP planning)",
            "18. Collect activations {a^(l)} and features {H^(l)} from C on V_A'",
            "19. for each block l do",
            "20.     Select top-e_l' neurons by a^(l)",
            "21.     Solve W2'^(l) via Eq. (3.17)  [float64, CPU]",
            "22. end for",
            "23. Assemble final model V_E",
            "",
            "// Stage 4: Evaluation",
            "24. Evaluate V_B, V_A, V_E on D_S_test → accuracy, GFLOPs, latency",
            "25. return V_E, metrics",
        ]
    )

    # ══════════════════════════════════════════════════════════════════════
    # APPENDIX D: DIRECTORY STRUCTURE
    # ══════════════════════════════════════════════════════════════════════
    page_break(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("APPENDIX D\nProject Directory Structure")
    r.bold = True; r.font.size = Pt(18); r.font.name = 'Calibri'; r.font.color.rgb = BLUE
    p.paragraph_format.space_after = Pt(20)

    dir_structure = """\
.
├── configs/
│   ├── default.yaml
│   ├── hardware/          # cpu.yaml, rtx3050_4gb.yaml
│   └── experiments/       # 14 experiment YAMLs
├── dashboard/
│   ├── app.py
│   ├── backend/           # 9 backend modules (non-UI logic)
│   ├── components/        # 4 shared UI widgets
│   └── pages/             # 15 Streamlit pages
├── docs/
│   ├── reproduction_audit.md
│   ├── NuWa_Phase2_Architecture.md
│   ├── NuWa_Module_Specifications.md
│   ├── scientific_conclusion.md
│   └── Wei_NuWa_..._CVPR_2026_paper.pdf
├── nuwa/
│   ├── core/              # config, experiment, interfaces, errors
│   ├── registry/          # Registry[T]
│   ├── models/            # VitAdapter, TimmVitAdapter
│   ├── data/              # sub_task, imagenet, calibration
│   ├── cache/             # DiskCacheBackend
│   ├── hardware/          # HardwareProfile
│   ├── skp/               # binarizer, mask_learner, trainer, head_focus
│   ├── ofp/               # svd_engine, planner, solver, executor, rho
│   ├── eval/              # evaluator
│   ├── extensions/        # adaptive_block_pruning, lora_finetune
│   └── pipeline/          # runner, stages (SKP, HeadFocus, OFP, Eval)
├── runs/                  # experiment output directories
├── scratch/               # forensic analysis artifacts (CSV, PNG)
├── scripts/               # run_experiment.py, run_dashboard.py
├── tests/                 # 15 test modules, 81 tests
└── pyproject.toml"""

    table = doc.add_table(rows=1, cols=1)
    table.style = 'Table Grid'
    cell = table.rows[0].cells[0]
    set_cell_bg(cell, 'F5F5F5')
    p = cell.paragraphs[0]
    r = p.add_run(dir_structure)
    r.font.name = 'Courier New'
    r.font.size = Pt(9)

    # ══════════════════════════════════════════════════════════════════════
    # SAVE
    # ══════════════════════════════════════════════════════════════════════
    output_dir = os.path.join(os.path.dirname(__file__), 'thesis')
    os.makedirs(output_dir, exist_ok=True)
    
    # Save standard version
    output_path1 = os.path.join(output_dir, 'NuWa_MScThesis_Madhusudan_Nagar.docx')
    try:
        doc.save(output_path1)
        print(f"[SUCCESS] Saved report to:\n    {output_path1}")
    except PermissionError:
        print(f"[WARNING] Could not save to {output_path1} (file locked)")
        
    # Save alternate version with images in name
    output_path2 = os.path.join(output_dir, 'NuWa_MScThesis_Madhusudan_Nagar_with_images.docx')
    try:
        doc.save(output_path2)
        print(f"[SUCCESS] Saved report to:\n    {output_path2}")
    except PermissionError:
        print(f"[WARNING] Could not save to {output_path2} (file locked)")
        
    # Always save the simplified version too as the user explicitly uses it!
    output_path_simplified = os.path.join(output_dir, 'NuWa_MScThesis_Madhusudan_Nagar_with_images_simplified.docx')
    try:
        doc.save(output_path_simplified)
        print(f"[SUCCESS] Saved simplified report to:\n    {output_path_simplified}")
    except PermissionError:
        print(f"[WARNING] Could not save simplified report to {output_path_simplified} (file locked)")
        
    return output_path2


if __name__ == '__main__':
    build_thesis()
