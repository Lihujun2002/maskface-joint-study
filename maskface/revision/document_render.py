"""Office source and PDF from one report text, without controlling Word."""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

AUTHORS = ["丁涛　12026215136", "李虎军　12026215144", "周国勇　12026215222"]
TITLE = "口罩遮挡条件下的人脸识别与恢复联合方法研究"


def blocks(markdown):
    lines, i = markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("# "):
            continue
        if line.startswith("|"):
            rows = []
            while True:
                row = [x.strip() for x in line.strip("|").split("|")]
                if not all(re.fullmatch(r"[-:]+", x) for x in row):
                    rows.append(row)
                if i == len(lines) or not lines[i].strip().startswith("|"):
                    break
                line = lines[i].strip()
                i += 1
            if len({len(row) for row in rows}) != 1:
                raise ValueError("Inconsistent table column counts")
            yield "table", rows
        elif line.startswith("### "):
            yield "h2", line[4:]
        elif line.startswith("## "):
            yield "h1", line[3:]
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if match is None:
                raise ValueError("Invalid report figure reference")
            yield "figure", match.groups()
        else:
            yield "reference" if re.match(r"^\[\d+\]", line) else "body", line


def build_docx(markdown, directory):
    document = Document()
    section = document.sections[0]
    section.top_margin = section.bottom_margin = Cm(2.2)
    section.left_margin = section.right_margin = Cm(2.3)
    for name in ["Normal", "Title", "Heading 1", "Heading 2", "Caption"]:
        style = document.styles[name]
        style.font.name = "宋体" if name in {"Normal", "Caption"} else "微软雅黑"
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), style.font.name)
    normal = document.styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)
    document.styles["Heading 1"].font.size = Pt(16)
    document.styles["Heading 2"].font.size = Pt(13)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    document.add_paragraph("《模式识别技术》课程技术报告").alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("\n\n")
    title = document.add_paragraph(TITLE, "Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("A07 · 身份识别、图像恢复与属性联合实验").alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("\n\n")
    for text in AUTHORS + [datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y年%m月%d日")]:
        document.add_paragraph(text).alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()
    for kind, value in blocks(markdown):
        if kind in {"h1", "h2"}:
            document.add_heading(value, level=1 if kind == "h1" else 2)
        elif kind == "table":
            table = document.add_table(rows=1, cols=len(value[0]))
            table.style = "Light Shading Accent 1"
            for cell, text in zip(table.rows[0].cells, value[0]):
                cell.text = text
            header = OxmlElement("w:tblHeader")
            table.rows[0]._tr.get_or_add_trPr().append(header)
            for row in value[1:]:
                for cell, text in zip(table.add_row().cells, row):
                    cell.text = text
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.space_after = Pt(3)
                        for run in p.runs:
                            run.font.size = Pt(9)
            document.add_paragraph()
        elif kind == "figure":
            caption, relative = value
            path = directory / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            with PILImage.open(path) as picture:
                height_limit = 14.0 if path.name == 'verification_failures.png' else 19.0
                width = min(16.0, height_limit * picture.width / picture.height)
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(path), width=Cm(width))
            p.paragraph_format.keep_with_next = True
            document.add_paragraph(caption, "Caption").alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            p = document.add_paragraph(value)
            if kind == "reference":
                p.paragraph_format.line_spacing = 1.1
                for run in p.runs:
                    run.font.size = Pt(9)
            else:
                p.paragraph_format.first_line_indent = Pt(22)
    document.core_properties.title = TITLE
    document.core_properties.author = "丁涛；李虎军；周国勇"
    document.save(directory / "技术报告.docx")


def build_pdf(markdown, directory):
    font_dir = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("A07Song", str(font_dir / "simsun.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("A07Hei", str(font_dir / "msyh.ttc"), subfontIndex=0))
    styles = {
        "body": ParagraphStyle("body",fontName="A07Song",fontSize=11,leading=17,alignment=TA_JUSTIFY,firstLineIndent=22,spaceAfter=7,wordWrap="CJK"),
        "h1": ParagraphStyle("h1",fontName="A07Hei",fontSize=15,leading=22,spaceBefore=12,spaceAfter=8,keepWithNext=True),
        "h2": ParagraphStyle("h2",fontName="A07Hei",fontSize=12,leading=19,spaceBefore=9,spaceAfter=7,keepWithNext=True),
        "reference": ParagraphStyle("reference",fontName="A07Song",fontSize=9,leading=13,spaceAfter=6,wordWrap="CJK"),
        "table": ParagraphStyle("table",fontName="A07Song",fontSize=8.5,leading=12,wordWrap="CJK"),
        "caption": ParagraphStyle("caption",fontName="A07Song",fontSize=9,leading=13,alignment=TA_CENTER,spaceAfter=9,wordWrap="CJK"),
        "cover": ParagraphStyle("cover",fontName="A07Hei",fontSize=23,leading=36,alignment=TA_CENTER),
        "center": ParagraphStyle("center",fontName="A07Song",fontSize=12,leading=23,alignment=TA_CENTER)}
    story = [Spacer(1, 22*mm),Paragraph("《模式识别技术》课程技术报告",styles["center"]),Spacer(1,25*mm),
             Paragraph("口罩遮挡条件下的人脸识别<br/>与恢复联合方法研究",styles["cover"]),Spacer(1,12*mm),
             Paragraph("A07 · 身份识别、图像恢复与属性联合实验",styles["center"]),Spacer(1,28*mm)]
    for text in AUTHORS + [datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y年%m月%d日")]:
        story.append(Paragraph(html.escape(text),styles["center"]))
    story.append(PageBreak())
    width = A4[0] - 46*mm
    for kind, value in blocks(markdown):
        if kind == "table":
            columns = len(value[0])
            first = .32 if columns == 2 else .18
            widths = [width*first] + [width*(1-first)/(columns-1)]*(columns-1)
            data = [[Paragraph(html.escape(x),styles["table"]) for x in row] for row in value]
            item = Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
            item.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8f0f5")),
                ("LINEABOVE",(0,0),(-1,0),.7,colors.HexColor("#54758b")),
                ("LINEBELOW",(0,0),(-1,0),.5,colors.HexColor("#54758b")),
                ("LINEBELOW",(0,-1),(-1,-1),.7,colors.HexColor("#54758b")),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),4),
                ("BOTTOMPADDING",(0,0),(-1,-1),4),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f7f9fb")])]))
            story.extend([item,Spacer(1,8)])
        elif kind == "figure":
            caption, relative = value
            path = directory / relative
            with PILImage.open(path) as picture:
                ratio = picture.height / picture.width
            height_limit = 140*mm if path.name == 'verification_failures.png' else 180*mm
            image_width = min(width, height_limit/ratio)
            preceding_headings = []
            while story and isinstance(story[-1], Paragraph) and story[-1].style.name in {'h1', 'h2'}:
                preceding_headings.insert(0, story.pop())
            story.append(KeepTogether([*preceding_headings,
                                       Image(str(path),width=image_width,height=image_width*ratio),
                                       Paragraph(html.escape(caption),styles["caption"])]))
        else:
            story.append(Paragraph(html.escape(value),styles[kind]))

    def footer(canvas, doc):
        canvas.setFont("A07Song",9)
        canvas.drawCentredString(A4[0]/2,12*mm,str(doc.page))

    SimpleDocTemplate(str(directory/"技术报告.pdf"),pagesize=A4,rightMargin=23*mm,leftMargin=23*mm,
                      topMargin=20*mm,bottomMargin=20*mm,title=TITLE,author="；".join(AUTHORS)).build(story,onFirstPage=footer,onLaterPages=footer)
