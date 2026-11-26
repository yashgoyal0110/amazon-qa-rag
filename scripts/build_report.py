"""Build the final report from one Markdown source into PDF (via headless Chrome) and DOCX (via python-docx).

    python scripts/build_report.py M6_Final_Delivery/Final_Report.md
"""
import base64
import re
import subprocess
import sys
from pathlib import Path

import markdown
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAVY = RGBColor(0x0F, 0x22, 0x33)
ACCENT = RGBColor(0x1F, 0x6F, 0xA8)

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
body { font: 10.5pt/1.5 "Helvetica Neue", Arial, sans-serif; color: #14212b; }
h1 { font-size: 20pt; color: #0f2233; margin: 0 0 4pt; }
h2 { font-size: 14.5pt; color: #0f2233; border-bottom: 2px solid #1f6fa8; padding-bottom: 3pt; margin: 22pt 0 8pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #1f6fa8; margin: 14pt 0 5pt; page-break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt; font-size: 9pt; page-break-inside: avoid; }
th { background: #0f2233; color: #fff; text-align: left; padding: 4pt 6pt; }
td { border-bottom: 1px solid #dfe5ea; padding: 3.5pt 6pt; vertical-align: top; }
tr:nth-child(even) td { background: #f6f8fa; }
img { display: block; max-width: 100%; max-height: 82mm; margin: 6pt auto 2pt; }
p.caption, p > em:only-child { display: block; text-align: center; color: #5d6b78; font-size: 8.8pt; }
code { font: 8.8pt Menlo, monospace; background: #eef1f4; padding: 0 3px; border-radius: 3px; }
pre { background: #0f2233; color: #d8e6f1; padding: 8pt 10pt; border-radius: 6px; font: 8.3pt/1.45 Menlo, monospace; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; color: inherit; padding: 0; }
blockquote { border-left: 4px solid #1f6fa8; background: #e6f0f8; margin: 8pt 0; padding: 6pt 12pt; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; page-break-after: always; }
.cover .kicker { color: #d9702a; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: 10pt; }
.cover h1 { font-size: 28pt; line-height: 1.15; margin: 10pt 0 14pt; }
.cover .rule { width: 70px; height: 5px; background: #d9702a; margin: 0 0 18pt; }
.cover .meta { color: #5d6b78; font-size: 11pt; line-height: 1.8; }
.pagebreak { page-break-after: always; }
"""


def md_to_html(md_text, base_dir):
    html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "attr_list", "md_in_html", "toc"])

    def embed(m):    # inline images so the PDF is self-contained
        src = m.group(1)
        path = (base_dir / src).resolve()
        if path.exists():
            return f'src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"'
        return m.group(0)
    return re.sub(r'src="([^"]+\.png)"', embed, html)


def build_pdf(md_path, pdf_path):
    html = md_to_html(md_path.read_text(), md_path.parent)
    html_path = md_path.with_suffix(".html")
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True)
    html_path.unlink()


# ---------------- DOCX ----------------

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(paragraph, text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1]); run.font.name = "Menlo"; run.font.size = Pt(9)
        elif part.startswith("*"):
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith("["):
            paragraph.add_run(re.match(r"\[([^\]]+)\]", part).group(1))
        else:
            paragraph.add_run(part)


def shade(cell, hex_color):
    tc = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tc.append(shd)


def build_docx(md_path, docx_path):
    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Cm(2)
        section.top_margin = section.bottom_margin = Cm(2)
    style = doc.styles["Normal"]; style.font.name = "Arial"; style.font.size = Pt(10.5)
    for level, size in ((1, 18), (2, 14), (3, 12)):
        h = doc.styles[f"Heading {level}"]; h.font.name = "Arial"; h.font.size = Pt(size)
        h.font.color.rgb = NAVY if level < 3 else ACCENT

    lines = md_path.read_text().splitlines()
    i = 0
    in_cover = False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith('<div class="cover"'):
            in_cover = True; i += 1; continue
        if in_cover:
            if stripped == "</div>":
                in_cover = False; doc.add_page_break()
            elif stripped:
                text = re.sub(r"<[^>]+>", "", stripped)
                if text:
                    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    run = p.add_run(text)
                    if stripped.startswith("<h1"):
                        run.bold = True; run.font.size = Pt(26); run.font.color.rgb = NAVY
                    elif 'class="kicker"' in stripped:
                        run.bold = True; run.font.color.rgb = RGBColor(0xD9, 0x70, 0x2A)
                    else:
                        run.font.size = Pt(11.5)
            i += 1; continue
        if stripped.startswith('<div class="pagebreak"'):
            doc.add_page_break(); i += 1; continue
        if not stripped or stripped.startswith("<"):
            i += 1; continue
        if stripped.startswith("```"):
            block = []; i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            p = doc.add_paragraph(); run = p.add_run("\n".join(block)); run.font.name = "Menlo"; run.font.size = Pt(8.5)
            i += 1; continue
        heading = re.match(r"^(#{1,3})\s+(.*)", stripped)
        if heading:
            doc.add_heading(re.sub(r"\{[^}]*\}", "", heading.group(2)).strip(), level=len(heading.group(1)))
            i += 1; continue
        image = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image:
            path = (md_path.parent / image.group(2)).resolve()
            if path.exists():
                doc.add_picture(str(path), width=Cm(15.5)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1; continue
        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            table = doc.add_table(rows=len(rows), cols=len(rows[0])); table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(rows):
                for c, text in enumerate(row[:len(rows[0])]):
                    cell = table.cell(r, c); cell.text = ""
                    para = cell.paragraphs[0]; add_inline(para, text)
                    for run in para.runs:
                        run.font.size = Pt(8.5)
                        if r == 0:
                            run.bold = True; run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    if r == 0:
                        shade(cell, "0F2233")
            doc.add_paragraph()
            continue
        if stripped.startswith(">"):
            p = doc.add_paragraph(); add_inline(p, stripped.lstrip("> ")); p.paragraph_format.left_indent = Cm(0.8)
            for run in p.runs: run.italic = True
            i += 1; continue
        bullet = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if bullet:
            style = "List Number" if bullet.group(2)[0].isdigit() else "List Bullet"
            p = doc.add_paragraph(style=style); add_inline(p, bullet.group(3))
            i += 1; continue
        # normal paragraph (join wrapped lines)
        para_lines = [stripped]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|```|>|\s*[-*]\s|\s*\d+\.\s|<)", lines[i]):
            para_lines.append(lines[i].strip()); i += 1
        text = " ".join(para_lines)
        p = doc.add_paragraph()
        if text.startswith("*") and text.endswith("*") and not text.startswith("**"):
            add_inline(p, text); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs: run.font.size = Pt(9); run.font.color.rgb = RGBColor(0x5D, 0x6B, 0x78)
        else:
            add_inline(p, text)
    doc.save(docx_path)


if __name__ == "__main__":
    md_path = Path(sys.argv[1]).resolve()
    build_pdf(md_path, md_path.with_suffix(".pdf"))
    build_docx(md_path, md_path.with_suffix(".docx"))
    print("built", md_path.with_suffix(".pdf").name, "and", md_path.with_suffix(".docx").name)
