"""PDF export from the same report source, with embedded Windows Chinese fonts."""
from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from maskface.common import json_dump


def fonts():
    folder = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("ReportSong", str(folder / "simsun.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("ReportHei", str(folder / "msyh.ttc"), subfontIndex=0))
    pdfmetrics.registerFontFamily("ReportSong", normal="ReportSong", bold="ReportHei", italic="ReportSong", boldItalic="ReportHei")


def build_pdf(markdown, directory, subtitle="A07 · 完整实验与交付版"):
    fonts()
    width, height = A4
    available = width - 47 * mm
    styles = {
        "body": ParagraphStyle("body", fontName="ReportSong", fontSize=11, leading=17,
                               alignment=TA_JUSTIFY, firstLineIndent=22, spaceAfter=7, wordWrap="CJK"),
        "h1": ParagraphStyle("h1", fontName="ReportHei", fontSize=15, leading=22,
                             spaceBefore=14, spaceAfter=9, keepWithNext=True, textColor=colors.HexColor("#193B50")),
        "h2": ParagraphStyle("h2", fontName="ReportHei", fontSize=12, leading=19,
                             spaceBefore=11, spaceAfter=7, keepWithNext=True, textColor=colors.HexColor("#193B50")),
        "table": ParagraphStyle("table", fontName="ReportSong", fontSize=9, leading=13, wordWrap="CJK"),
        "caption": ParagraphStyle("caption", fontName="ReportSong", fontSize=9, leading=13, alignment=TA_CENTER, spaceAfter=8),
        "reference": ParagraphStyle("reference", fontName="ReportSong", fontSize=9, leading=13,
                                    alignment=TA_LEFT, wordWrap="CJK", spaceAfter=7),
        "cover": ParagraphStyle("cover", fontName="ReportHei", fontSize=22, leading=34, alignment=TA_CENTER,
                                textColor=colors.HexColor("#193B50")),
        "center": ParagraphStyle("center", fontName="ReportSong", fontSize=12, leading=22, alignment=TA_CENTER)
    }
    story = [Spacer(1, 22 * mm), Paragraph("《模式识别技术》课程技术报告", styles["center"]), Spacer(1, 25 * mm),
             Paragraph("口罩遮挡条件下的人脸识别<br/>与恢复联合方法研究", styles["cover"]), Spacer(1, 12 * mm),
             Paragraph(html.escape(subtitle), styles["center"]), Spacer(1, 31 * mm)]
    for text in ["丁涛　12026215136", "李虎军　12026215144", "周国勇　12026215222", "2026年11月27日"]:
        story.append(Paragraph(text, styles["center"]))
    story.append(PageBreak())
    lines, index = markdown.splitlines(), 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("|"):
            data = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                parts = [x.strip() for x in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-:]+", x) for x in parts):
                    data.append([Paragraph(html.escape(x), styles["table"]) for x in parts])
                index += 1
            n = len(data[0])
            first = .32 if n == 2 else .10 if n == 6 else .25
            widths = [available * first] + [available * (1 - first) / (n - 1)] * (n - 1)
            tab = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            tab.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1F5")),
                ("LINEABOVE", (0, 0), (-1, 0), .8, colors.HexColor("#54758B")),
                ("LINEBELOW", (0, 0), (-1, 0), .5, colors.HexColor("#54758B")),
                ("LINEBELOW", (0, -1), (-1, -1), .7, colors.HexColor("#54758B")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")])]))
            story.extend([tab, Spacer(1, 8)])
            continue
        match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
        if match:
            path = directory / match.group(2)
            if path.exists():
                from PIL import Image as PILImage
                with PILImage.open(path) as picture:
                    ratio = picture.height / picture.width
                image_width = min(available, 175 * mm / ratio)
                story.append(KeepTogether([Image(str(path), width=image_width, height=image_width * ratio),
                                           Spacer(1, 4), Paragraph(html.escape(match.group(1)), styles["caption"])]))
        elif re.match(r"表\d+\s", line):
            table_caption = ParagraphStyle("table_caption", parent=styles["caption"], keepWithNext=True)
            story.append(Paragraph(html.escape(line), table_caption))
        elif line.startswith("## "):
            story.append(Paragraph(html.escape(line[3:]), styles["h2"]))
        elif line.startswith("# "):
            if line == "# 参考文献":
                story.append(PageBreak())
            story.append(Paragraph(html.escape(line[2:]), styles["h1"]))
        else:
            style = styles["reference"] if line.startswith("[") else styles["body"]
            story.append(Paragraph(html.escape(line), style))
        index += 1

    def page_decoration(canvas, doc):
        canvas.setCreator("A07 reproducible report builder / ReportLab 4.4.5")
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("ReportSong", 8)
        canvas.setFillColor(colors.HexColor("#536A78"))
        canvas.drawString(25 * mm, height - 14 * mm, "A07　口罩遮挡条件下的人脸识别与恢复联合方法研究")
        canvas.drawCentredString(width / 2, 12 * mm, str(doc.page))
        canvas.restoreState()

    document = SimpleDocTemplate(str(directory / "技术报告.pdf"), pagesize=A4, leftMargin=25 * mm,
                                 rightMargin=22 * mm, topMargin=23 * mm, bottomMargin=21 * mm,
                                 title="口罩遮挡条件下的人脸识别与恢复联合方法研究", author="丁涛，李虎军，周国勇")
    document.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    json_dump(directory / "PDF生成说明.json", {"source": "技术报告.md; same source used for DOCX",
              "renderer": "ReportLab 4.4.5", "fonts": "Embedded subsets of SimSun and Microsoft YaHei from local Windows fonts",
              "reason": "Native Word automation did not return during the local preflight; its task-owned process was stopped. PDF is typeset from the common source rather than claimed to be a Word export."})
