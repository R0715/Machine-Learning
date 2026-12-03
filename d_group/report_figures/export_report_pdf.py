#!/usr/bin/env python3
"""
Export 《模型优化方法设计、演进心路历程与团队协作串联报告.md》 to a publication-grade PDF
with embedded 300-DPI charts, styled tables, running headers/footers, and clean Chinese typography.
"""

import os
import re
from xml.sax.saxutils import escape
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT, "模型优化方法设计_演进心路历程与团队协作串联报告.md")
PDF_PATH = os.path.join(ROOT, "模型优化方法设计_演进心路历程与团队协作串联报告.pdf")

# ---------------------------------------------------------------------------
# Register macOS Chinese Fonts (Regular + Bold)
# ---------------------------------------------------------------------------
def register_chinese_fonts():
    # Prefer Microsoft YaHei (Regular + Bold) from Office bundle, then macOS fallbacks
    reg_candidates = [
        ("/Applications/Microsoft Word.app/Contents/Resources/DFonts/msyh.ttc", 0),
        ("/Applications/Microsoft Excel.app/Contents/Resources/DFonts/msyh.ttc", 0),
        ("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyh.ttc", 0),
        ("/System/Library/Fonts/STHeiti Light.ttc", 0),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
    ]
    bold_candidates = [
        ("/Applications/Microsoft Word.app/Contents/Resources/DFonts/msyhbd.ttc", 0),
        ("/Applications/Microsoft Excel.app/Contents/Resources/DFonts/msyhbd.ttc", 0),
        ("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyhbd.ttc", 0),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
    ]

    reg_ok = False
    for path, idx in reg_candidates:
        if os.path.exists(path):
            try:
                if idx is not None:
                    pdfmetrics.registerFont(TTFont("CNReg", path, subfontIndex=idx))
                else:
                    pdfmetrics.registerFont(TTFont("CNReg", path))
                print(f"Registered regular font: {path} (idx={idx})")
                reg_ok = True
                break
            except Exception as e:
                print(f"Skip regular {path}: {e}")

    bold_ok = False
    for path, idx in bold_candidates:
        if os.path.exists(path):
            try:
                if idx is not None:
                    pdfmetrics.registerFont(TTFont("CNBold", path, subfontIndex=idx))
                else:
                    pdfmetrics.registerFont(TTFont("CNBold", path))
                print(f"Registered bold font: {path} (idx={idx})")
                bold_ok = True
                break
            except Exception as e:
                print(f"Skip bold {path}: {e}")

    if not reg_ok:
        raise RuntimeError("No usable Chinese font found on system.")
    if not bold_ok:
        pdfmetrics.registerFont(TTFont("CNBold", reg_candidates[-1][0]))

    registerFontFamily(
        "CNFont",
        normal="CNReg",
        bold="CNBold",
        italic="CNReg",
        boldItalic="CNBold",
    )

# ---------------------------------------------------------------------------
# Color Palette
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#1B365D")
BLUE = colors.HexColor("#2563EB")
TEAL = colors.HexColor("#0D9488")
SLATE = colors.HexColor("#475569")
DARK = colors.HexColor("#1F2328")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")
CALLOUT_BG = colors.HexColor("#EFF6FF")
CODE_BG = "#F1F5F9"

# ---------------------------------------------------------------------------
# Inline Markdown & Math -> ReportLab XML
# ---------------------------------------------------------------------------
def clean_math_expr(expr: str) -> str:
    """Convert inline LaTeX snippets into clean Unicode + <sup>/<sub> markup."""
    s = expr.strip()
    # Specific compound formulas in this report
    replacements = [
        (r"1/\sigma_t^2", "1/σ<sub>t</sub><sup>2</sup>"),
        (r"1/\hat{\sigma}_t^2", "1/σ<sub>t</sub><sup>2</sup>"),
        (r"w_t \propto 1/\hat{\sigma}_t^2", "w<sub>t</sub> ∝ 1/σ<sub>t</sub><sup>2</sup>"),
        (r"\binom{12}{6}=924", "C(12,6) = 924"),
        (r"\binom{12}{6} = 924", "C(12,6) = 924"),
        (r"\hat{r}_{\text{trade}}", "r<sub>trade</sub>"),
        (r"\hat{\sigma}_{60}^2", "σ<sub>60</sub><sup>2</sup>"),
        (r"\text{cost}(w \mid w_{\text{prev}})", "cost(w | w<sub>prev</sub>)"),
        (r"\text{median}(d^2)", "median(d<sup>2</sup>)"),
        (r"\hat{\sigma}_t", "σ<sub>t</sub>"),
        (r"N_{\text{eff}}", "N<sub>eff</sub>"),
        (r"h^*=756", "h* = 756"),
        (r"h \in \{252,504,756,1260\}", "h ∈ {252, 504, 756, 1260}"),
        (r"s \le t-2", "s ≤ t - 2"),
        (r"U(w) = ", "U(w) = "),
        (r"\approx", "≈"),
        (r"\%", "%"),
        (r"\cdot", "·"),
        (r"\to", "→"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\pm", "±"),
        (r"\times", "×"),
        (r"\propto", "∝"),
        (r"\in", "∈"),
        (r"\tau", "τ"),
        (r"\sigma", "σ"),
        (r"\mid", "|"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\sim", "~"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    # Generic simple subscripts/superscripts like w^2, 10^{-4}
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([0-9a-zA-Z\*])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([0-9a-zA-Z])", r"<sub>\1</sub>", s)
    return s

def md_inline_to_rl(text: str) -> str:
    """Convert inline markdown (**bold**, `code`, $math$, <br>) to ReportLab Paragraph XML."""
    # Split out <br> first using placeholder
    text = text.replace("<br>", "___BR___")

    # Extract $...$ math segments
    math_slots = []
    def _math_sub(m):
        math_slots.append(clean_math_expr(m.group(1)))
        return f"___MATH_{len(math_slots)-1}___"
    text = re.sub(r"\$([^$]+)\$", _math_sub, text)

    # Extract `code` segments
    code_slots = []
    def _code_sub(m):
        code_slots.append(escape(m.group(1)))
        return f"___CODE_{len(code_slots)-1}___"
    text = re.sub(r"`([^`]+)`", _code_sub, text)

    # Escape XML special chars in normal text
    text = escape(text)

    # Bold **...**
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)

    # Restore code spans
    for i, c in enumerate(code_slots):
        text = text.replace(
            f"___CODE_{i}___",
            f'<font name="CNReg" color="#0F172A" backColor="{CODE_BG}"> {c} </font>'
        )

    # Restore math spans
    for i, m in enumerate(math_slots):
        text = text.replace(f"___MATH_{i}___", f'<font name="CNReg" color="#1E3A8A">{m}</font>')

    # Restore <br/>
    text = text.replace("___BR___", "<br/>")
    return text

# ---------------------------------------------------------------------------
# Page Header & Footer
# ---------------------------------------------------------------------------
def draw_page_chrome(canvas, doc):
    canvas.saveState()
    w, h = A4
    page_num = canvas.getPageNumber()
    if page_num > 1:
        # Header
        canvas.setFont("CNReg", 7.8)
        canvas.setFillColor(SLATE)
        canvas.drawString(16 * mm, h - 11.5 * mm, "创业板指（399006）指数增强 · 模型优化方法设计、演进心路历程与团队协作串联报告")
        canvas.drawRightString(w - 16 * mm, h - 11.5 * mm, "仓库基线 d89378c")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(16 * mm, h - 13.5 * mm, w - 16 * mm, h - 13.5 * mm)

    # Footer on all pages (page number only)
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(16 * mm, 13.5 * mm, w - 16 * mm, 13.5 * mm)
    canvas.setFont("CNReg", 8.0)
    canvas.setFillColor(SLATE)
    canvas.drawRightString(w - 16 * mm, 9.5 * mm, f"第 {page_num} 页")
    canvas.restoreState()

# ---------------------------------------------------------------------------
# Build Styled Table
# ---------------------------------------------------------------------------
def build_table(rows_md, content_width, styles):
    """Build a ReportLab Table from parsed markdown table rows."""
    ncols = len(rows_md[0])
    # Compute heuristic column weights from stripped text length
    max_lens = [4] * ncols
    for r_idx, row in enumerate(rows_md):
        for c_idx, cell in enumerate(row):
            plain = re.sub(r"[*`$<>]", "", cell.replace("<br>", " "))
            # Treat CJK chars as ~1.7x width
            eff_len = sum(1.7 if ord(ch) > 127 else 1.0 for ch in plain)
            # Cap single cell influence for very long paragraphs
            eff_len = min(eff_len, 42 if ncols <= 5 else 24)
            if r_idx == 0:
                eff_len = max(eff_len, 7)
            max_lens[c_idx] = max(max_lens[c_idx], eff_len)

    total_w = sum(max_lens)
    col_widths = [content_width * (ml / total_w) for ml in max_lens]

    # Choose font size by column count so wide tables never look cramped
    if ncols >= 10:
        hdr_style = styles["tbl_hdr_xs"]
        cell_style = styles["tbl_cell_xs"]
    elif ncols >= 7:
        hdr_style = styles["tbl_hdr_sm"]
        cell_style = styles["tbl_cell_sm"]
    else:
        hdr_style = styles["tbl_hdr"]
        cell_style = styles["tbl_cell"]

    data = []
    for r_idx, row in enumerate(rows_md):
        st = hdr_style if r_idx == 0 else cell_style
        data.append([Paragraph(md_inline_to_rl(c), st) for c in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tstyle = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5 if ncols < 9 else 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5 if ncols < 9 else 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5 if ncols < 9 else 2.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5 if ncols < 9 else 2.8),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, NAVY),
    ]
    for r_idx in range(1, len(data)):
        if r_idx % 2 == 0:
            tstyle.append(("BACKGROUND", (0, r_idx), (-1, r_idx), LIGHT_BG))
    tbl.setStyle(TableStyle(tstyle))
    return tbl

# ---------------------------------------------------------------------------
# Main Markdown Parser -> Flowables
# ---------------------------------------------------------------------------
def build_pdf():
    register_chinese_fonts()

    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="创业板指（399006）指数增强：模型优化方法设计、演进心路历程与团队协作串联报告",
    )
    content_width = A4[0] - 32 * mm

    styles = {
        "title": ParagraphStyle(
            "TitleCN", fontName="CNBold", fontSize=17.5, leading=24,
            textColor=NAVY, alignment=TA_LEFT, spaceAfter=6
        ),
        "h2": ParagraphStyle(
            "H2CN", fontName="CNBold", fontSize=13.0, leading=18.5,
            textColor=NAVY, spaceBefore=13, spaceAfter=5, keepWithNext=True
        ),
        "h3": ParagraphStyle(
            "H3CN", fontName="CNBold", fontSize=10.8, leading=15.5,
            textColor=BLUE, spaceBefore=9, spaceAfter=4, keepWithNext=True
        ),
        "body": ParagraphStyle(
            "BodyCN", fontName="CNReg", fontSize=9.3, leading=14.8,
            textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=5
        ),
        "bullet": ParagraphStyle(
            "BulletCN", fontName="CNReg", fontSize=9.2, leading=14.4,
            textColor=DARK, leftIndent=13, firstLineIndent=-8, spaceAfter=3.5
        ),
        "subbullet": ParagraphStyle(
            "SubBulletCN", fontName="CNReg", fontSize=8.9, leading=13.8,
            textColor=DARK, leftIndent=24, firstLineIndent=-8, spaceAfter=2.5
        ),
        "callout": ParagraphStyle(
            "CalloutCN", fontName="CNReg", fontSize=8.8, leading=13.8,
            textColor=DARK, alignment=TA_LEFT
        ),
        "caption": ParagraphStyle(
            "CaptionCN", fontName="CNReg", fontSize=8.4, leading=12,
            textColor=SLATE, alignment=TA_CENTER, spaceBefore=3, spaceAfter=9
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr", fontName="CNBold", fontSize=8.3, leading=11.5,
            textColor=colors.white, alignment=TA_LEFT
        ),
        "tbl_cell": ParagraphStyle(
            "TblCell", fontName="CNReg", fontSize=8.0, leading=11.5,
            textColor=DARK, alignment=TA_LEFT
        ),
        "tbl_hdr_sm": ParagraphStyle(
            "TblHdrSm", fontName="CNBold", fontSize=7.4, leading=10.2,
            textColor=colors.white, alignment=TA_LEFT
        ),
        "tbl_cell_sm": ParagraphStyle(
            "TblCellSm", fontName="CNReg", fontSize=7.2, leading=10.2,
            textColor=DARK, alignment=TA_LEFT
        ),
        "tbl_hdr_xs": ParagraphStyle(
            "TblHdrXs", fontName="CNBold", fontSize=6.7, leading=9.2,
            textColor=colors.white, alignment=TA_LEFT
        ),
        "tbl_cell_xs": ParagraphStyle(
            "TblCellXs", fontName="CNReg", fontSize=6.6, leading=9.2,
            textColor=DARK, alignment=TA_LEFT
        ),
    }

    story = []
    fig_counter = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule ---
        if stripped == "---":
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceBefore=2, spaceAfter=6))
            i += 1
            continue

        # H1 Title
        if stripped.startswith("# "):
            title_txt = stripped[2:].strip()
            story.append(Paragraph(md_inline_to_rl(title_txt), styles["title"]))
            story.append(HRFlowable(width="100%", thickness=2.0, color=NAVY, spaceBefore=2, spaceAfter=8))
            i += 1
            continue

        # Blockquote callout (> ...)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_html = "<br/>".join(md_inline_to_rl(ql) for ql in q_lines if ql)
            box = Table([[Paragraph(q_html, styles["callout"])]], colWidths=[content_width])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), CALLOUT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]))
            story.append(box)
            story.append(Spacer(1, 7))
            continue

        # H2
        if stripped.startswith("## "):
            h2_txt = stripped[3:].strip()
            story.append(Paragraph(md_inline_to_rl(h2_txt), styles["h2"]))
            story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceBefore=0, spaceAfter=6))
            i += 1
            continue

        # H3
        if stripped.startswith("### "):
            h3_txt = stripped[4:].strip()
            story.append(Paragraph(md_inline_to_rl(h3_txt), styles["h3"]))
            i += 1
            continue

        # Image ![alt](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m_img:
            alt, rel_path = m_img.group(1), m_img.group(2)
            img_path = os.path.join(ROOT, rel_path)
            if os.path.exists(img_path):
                fig_counter += 1
                with PILImage.open(img_path) as im:
                    iw, ih = im.size
                target_w = content_width
                target_h = target_w * (ih / iw)
                # Cap height so tall figures always fit nicely on one page with caption
                max_h = 128 * mm
                if target_h > max_h:
                    target_h = max_h
                    target_w = target_h * (iw / ih)
                rl_img = Image(img_path, width=target_w, height=target_h)
                rl_img.hAlign = "CENTER"
                cap = Paragraph(f"图 {fig_counter}：{escape(alt)}", styles["caption"])
                story.append(Spacer(1, 4))
                story.append(KeepTogether([rl_img, cap]))
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            tbl_rows = []
            while i < n and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                tbl_rows.append(cells)
                i += 1
            # Remove separator row (index 1)
            if len(tbl_rows) >= 2:
                header_and_body = [tbl_rows[0]] + tbl_rows[2:]
                story.append(Spacer(1, 3))
                story.append(build_table(header_and_body, content_width, styles))
                story.append(Spacer(1, 7))
            continue

        # Sub-bullet (  - ...)
        if re.match(r"^\s{2,}-\s+", line):
            txt = re.sub(r"^\s+-\s+", "", line).strip()
            story.append(Paragraph(f"◦  {md_inline_to_rl(txt)}", styles["subbullet"]))
            i += 1
            continue

        # Bullet (- ...)
        if stripped.startswith("- "):
            txt = stripped[2:].strip()
            story.append(Paragraph(f"•  {md_inline_to_rl(txt)}", styles["bullet"]))
            i += 1
            continue

        # Numbered list (1. ...)
        m_num = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_num:
            num, txt = m_num.group(1), m_num.group(2)
            story.append(Paragraph(f"<b>{num}.</b>  {md_inline_to_rl(txt)}", styles["bullet"]))
            i += 1
            continue

        # Normal paragraph (merge contiguous text lines)
        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("|")
                or nxt.startswith("- ")
                or nxt.startswith("![")
                or nxt == "---"
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            p_lines.append(nxt)
            i += 1
        story.append(Paragraph(md_inline_to_rl(" ".join(p_lines)), styles["body"]))

    doc.build(story, onFirstPage=draw_page_chrome, onLaterPages=draw_page_chrome)
    print(f"PDF exported successfully: {PDF_PATH} ({os.path.getsize(PDF_PATH):,} bytes)")

if __name__ == "__main__":
    build_pdf()
