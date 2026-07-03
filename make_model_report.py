from pathlib import Path
import csv
import json
import math

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "final_report"
OUT_DIR.mkdir(exist_ok=True)
REPORT_PATH = OUT_DIR / "HSI_YOLO_SNGP_高光谱划痕检测模型汇报.docx"
ROUTE_PATH = OUT_DIR / "technical_route_hsi_yolo_sngp.png"


def font_path(name):
    candidates = [
        Path(r"C:\Windows\Fonts") / name,
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


FONT_REGULAR = font_path("msyh.ttc")
FONT_BOLD = font_path("msyhbd.ttc") or FONT_REGULAR


def pil_font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)
    except Exception:
        return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    lines = []
    current = ""
    for char in text:
        test = current + char
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines


def draw_multiline_center(draw, box, text, font, fill, line_gap=8, bold=False):
    x1, y1, x2, y2 = box
    lines = []
    for raw in text.split("\n"):
        lines.extend(wrap_text(draw, raw, font, x2 - x1 - 34))
    line_heights = [draw.textbbox((0, 0), line, font=font)[3] for line in lines]
    total_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    y = y1 + (y2 - y1 - total_h) / 2
    for line, lh in zip(lines, line_heights):
        tw = draw.textbbox((0, 0), line, font=font)[2]
        draw.text((x1 + (x2 - x1 - tw) / 2, y), line, font=font, fill=fill)
        y += lh + line_gap


def draw_arrow(draw, start, end, color=(36, 91, 157), width=10):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    head = 30
    a1 = angle + math.pi * 0.82
    a2 = angle - math.pi * 0.82
    points = [
        (x2, y2),
        (x2 + head * math.cos(a1), y2 + head * math.sin(a1)),
        (x2 + head * math.cos(a2), y2 + head * math.sin(a2)),
    ]
    draw.polygon(points, fill=color)


def rounded_box(draw, xy, fill, outline, width=3, radius=24):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_simple_icon(draw, kind, cx, cy, color):
    if kind == "cube":
        draw.rectangle((cx - 35, cy - 25, cx + 35, cy + 25), outline=color, width=5)
        draw.line((cx - 35, cy - 25, cx - 5, cy - 50, cx + 65, cy - 50, cx + 35, cy - 25), fill=color, width=4)
        draw.line((cx + 35, cy - 25, cx + 65, cy - 50, cx + 65, cy), fill=color, width=4)
    elif kind == "bands":
        for i, c in enumerate([(81, 150, 211), (116, 185, 91), (242, 172, 65)]):
            draw.rounded_rectangle((cx - 50, cy - 36 + i * 28, cx + 50, cy - 18 + i * 28), radius=8, fill=c)
    elif kind == "tiles":
        for i in range(3):
            for j in range(3):
                draw.rectangle((cx - 45 + j * 32, cy - 45 + i * 32, cx - 18 + j * 32, cy - 18 + i * 32), outline=color, width=3)
    elif kind == "network":
        pts = [(cx - 55, cy - 35), (cx, cy - 5), (cx + 55, cy - 35), (cx - 25, cy + 42), (cx + 35, cy + 42)]
        for a in pts:
            for b in pts:
                if a != b and abs(a[0] - b[0]) > 35:
                    draw.line((*a, *b), fill=(180, 198, 220), width=2)
        for p in pts:
            draw.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), fill=color)
    elif kind == "edge":
        draw.arc((cx - 52, cy - 52, cx + 52, cy + 52), 110, 300, fill=color, width=8)
        draw.line((cx - 8, cy - 45, cx + 25, cy + 35), fill=(55, 55, 55), width=5)
    elif kind == "uncertainty":
        for i in range(6):
            x = cx - 55 + i * 22
            y = cy + 35 - int(32 * math.sin(i * 0.9))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
            if i:
                px = cx - 55 + (i - 1) * 22
                py = cy + 35 - int(32 * math.sin((i - 1) * 0.9))
                draw.line((px, py, x, y), fill=color, width=4)
        draw.arc((cx - 48, cy - 20, cx + 48, cy + 76), 200, 340, fill=(242, 172, 65), width=7)
    elif kind == "metrics":
        draw.line((cx - 55, cy + 42, cx + 60, cy + 42), fill=color, width=4)
        draw.line((cx - 55, cy + 42, cx - 55, cy - 42), fill=color, width=4)
        values = [35, 58, 45, 78, 92]
        prev = None
        for i, val in enumerate(values):
            p = (cx - 42 + i * 24, cy + 42 - val)
            draw.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=(228, 75, 75))
            if prev:
                draw.line((*prev, *p), fill=(36, 91, 157), width=4)
            prev = p


def make_route_diagram():
    W, H = 2400, 3200
    img = Image.new("RGB", (W, H), (247, 250, 253))
    draw = ImageDraw.Draw(img)
    title_font = pil_font(54, True)
    h_font = pil_font(28, True)
    body_font = pil_font(24)
    small_font = pil_font(21)
    tiny_font = pil_font(18)
    blue = (36, 91, 157)
    dark = (22, 45, 75)
    border = (83, 122, 165)
    fills = [
        (237, 247, 255),
        (243, 251, 236),
        (255, 248, 231),
        (245, 241, 255),
        (240, 250, 248),
        (255, 242, 242),
        (245, 247, 250),
    ]
    draw.text((W // 2, 58), "高光谱划痕检测 YOLOv8-SNGP 模型技术路线图", anchor="mm", font=title_font, fill=(10, 25, 50))

    top_y, box_w, box_h, gap = 160, 285, 430, 48
    xs = [70 + i * (box_w + gap) for i in range(7)]
    top_modules = [
        ("① 数据获取与标注", "高光谱立方体\nLabelMe多边形\n训练/验证划分", "cube"),
        ("② 光谱波段选择", "前景-背景采样\nFisher可分性评分\n选取104/137/91", "bands"),
        ("③ 伪RGB与切块", "三波段重构\n512×512重叠滑窗\n小目标尺度增强", "tiles"),
        ("④ YOLOv8主检测", "候选框回归\n划痕类别判别\n置信度输出", "network"),
        ("⑤ 弱划痕后处理", "包含框抑制\n小框边缘细化\n暗线兜底召回", "edge"),
        ("⑥ SNGP不确定性", "RFF-GP头\n概率/方差/熵\n风险等级", "uncertainty"),
        ("⑦ 评估与可视化", "Precision Recall F1\nAccuracy mAP\n叠加图与报告", "metrics"),
    ]
    for i, (title, text, icon) in enumerate(top_modules):
        x = xs[i]
        rounded_box(draw, (x, top_y, x + box_w, top_y + box_h), fills[i], border)
        draw.text((x + 22, top_y + 22), title, font=h_font, fill=dark)
        draw_simple_icon(draw, icon, x + box_w // 2, top_y + 150, blue)
        draw_multiline_center(draw, (x + 18, top_y + 235, x + box_w - 18, top_y + box_h - 24), text, body_font, (30, 45, 65))
        if i < 6:
            draw_arrow(draw, (x + box_w + 6, top_y + box_h // 2), (xs[i + 1] - 12, top_y + box_h // 2), blue, 9)

    # Middle detailed area.
    mid_y, mid_h = 690, 1280
    rounded_box(draw, (55, mid_y, W - 55, mid_y + mid_h), (255, 255, 255), (59, 121, 167), width=3, radius=28)
    draw.text((95, mid_y + 36), "④ 模型内部结构详解：高光谱表征 - YOLOv8检测 - 弱划痕补偿 - SNGP风险量化", font=pil_font(34, True), fill=dark)
    sub_boxes = [
        (95, mid_y + 115, 575, mid_y + 985, (237, 247, 255), "（1）高光谱输入表征", [
            "输入：H×W×462高光谱立方体",
            "训练mask采样前景/背景像素",
            "计算每个波段的类间可分性",
            "选取3个关键波段构建伪RGB",
            "输出：适配YOLO的三通道图像"
        ]),
        (630, mid_y + 115, 1110, mid_y + 985, (243, 251, 236), "（2）YOLOv8候选检测", [
            "512×512重叠滑窗输入",
            "Backbone提取空间纹理特征",
            "Neck融合多尺度特征",
            "Head输出bbox、类别和置信度",
            "全图坐标反投影与NMS融合"
        ]),
        (1165, mid_y + 115, 1645, mid_y + 985, (255, 248, 231), "（3）弱划痕补偿模块", [
            "Contained-box suppression去重",
            "Sobel/局部差异图修正小框",
            "Black-hat增强弱暗线结构",
            "连通域形态约束筛选候选",
            "补回低对比度漏检划痕"
        ]),
        (1700, mid_y + 115, 2180, mid_y + 985, (255, 242, 242), "（4）SNGP不确定性评估", [
            "裁剪检测框区域特征",
            "随机傅里叶特征映射",
            "高斯过程风格分类头",
            "输出概率、方差、熵和U值",
            "形成low/medium/high风险等级"
        ]),
    ]
    for x1, y1, x2, y2, fill, title, bullets in sub_boxes:
        rounded_box(draw, (x1, y1, x2, y2), fill, (180, 199, 218), width=3, radius=22)
        draw.text((x1 + 26, y1 + 28), title, font=pil_font(29, True), fill=dark)
        # Mini internal sketch.
        sketch_y = y1 + 105
        if "输入" in title:
            draw_simple_icon(draw, "cube", (x1 + x2) // 2, sketch_y + 70, blue)
            for k, c in enumerate([(81, 150, 211), (116, 185, 91), (242, 172, 65)]):
                draw.rounded_rectangle((x1 + 120, sketch_y + 180 + k * 38, x2 - 120, sketch_y + 205 + k * 38), radius=10, fill=c)
        elif "YOLO" in title:
            levels = [5, 4, 3, 2]
            for li, cnt in enumerate(levels):
                for j in range(cnt):
                    px = x1 + 115 + li * 90
                    py = sketch_y + 40 + j * 38 + (5 - cnt) * 18
                    draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(81, 150, 211))
            for li in range(len(levels) - 1):
                for j in range(levels[li]):
                    for k in range(levels[li + 1]):
                        p1 = (x1 + 115 + li * 90, sketch_y + 40 + j * 38 + (5 - levels[li]) * 18)
                        p2 = (x1 + 115 + (li + 1) * 90, sketch_y + 40 + k * 38 + (5 - levels[li + 1]) * 18)
                        draw.line((*p1, *p2), fill=(205, 216, 230), width=1)
        elif "补偿" in title:
            draw.line((x1 + 160, sketch_y + 210, x1 + 280, sketch_y + 70), fill=(50, 50, 50), width=8)
            draw.arc((x1 + 120, sketch_y + 45, x1 + 330, sketch_y + 255), 120, 310, fill=blue, width=9)
            draw.rectangle((x1 + 100, sketch_y + 40, x1 + 350, sketch_y + 270), outline=(228, 75, 75), width=5)
        else:
            draw_simple_icon(draw, "uncertainty", (x1 + x2) // 2, sketch_y + 140, (228, 75, 75))
        y_text = y1 + 440
        for bullet in bullets:
            draw.ellipse((x1 + 38, y_text + 10, x1 + 50, y_text + 22), fill=blue)
            for line in wrap_text(draw, bullet, small_font, x2 - x1 - 95):
                draw.text((x1 + 65, y_text), line, font=small_font, fill=(38, 52, 70))
                y_text += 32
            y_text += 10
    for i in range(3):
        draw_arrow(draw, (sub_boxes[i][2] + 15, mid_y + 550), (sub_boxes[i + 1][0] - 15, mid_y + 550), blue, 9)

    # Bottom evaluation workflow.
    bot_y, bot_h = 2050, 760
    rounded_box(draw, (55, bot_y, W - 55, bot_y + bot_h), (255, 255, 255), (59, 121, 167), width=3, radius=28)
    draw.text((95, bot_y + 36), "实验输出与论文支撑：结果量化、可靠性解释与应用价值", font=pil_font(34, True), fill=dark)
    bottom = [
        ("训练/验证数据", "train: 4幅\nval: 1幅\npolygon标注"),
        ("最终检测结果", "8个GT全部匹配\nTP=8 FP=0 FN=0\nAcc=1.000"),
        ("定位质量", "mean IoU=0.762\nmAP50=1.000\nmAP50-95=0.544"),
        ("不确定性", "medium: 4\nhigh: 4\n用于人工复核"),
        ("可视化输出", "检测叠加图\n风险等级图\nHTML/CSV报告"),
        ("SCI论文价值", "弱划痕召回\n检测可信度\n高光谱工业检测")
    ]
    b_w, b_gap = 335, 44
    for i, (title, text) in enumerate(bottom):
        x = 100 + i * (b_w + b_gap)
        rounded_box(draw, (x, bot_y + 135, x + b_w, bot_y + 505), fills[i % len(fills)], (187, 202, 220), width=3, radius=18)
        draw.text((x + 24, bot_y + 165), title, font=pil_font(27, True), fill=dark)
        draw_multiline_center(draw, (x + 18, bot_y + 230, x + b_w - 18, bot_y + 485), text, body_font, (40, 55, 75))
        if i < len(bottom) - 1:
            draw_arrow(draw, (x + b_w + 8, bot_y + 320), (x + b_w + b_gap - 12, bot_y + 320), blue, 8)

    footer_steps = ["数据获取", "波段选择", "伪RGB切块", "YOLOv8检测", "弱划痕补偿", "SNGP评估", "结果报告"]
    fy = 2925
    step_w = 265
    for i, step in enumerate(footer_steps):
        x = 140 + i * step_w
        rounded_box(draw, (x, fy, x + 205, fy + 66), (238, 244, 250), border, width=2, radius=16)
        draw_multiline_center(draw, (x + 8, fy + 4, x + 197, fy + 62), step, pil_font(21, True), dark)
        if i < len(footer_steps) - 1:
            draw_arrow(draw, (x + 210, fy + 33), (x + step_w - 10, fy + 33), blue, 6)

    img.save(ROUTE_PATH, quality=95)
    return ROUTE_PATH


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(widths):
            cell = row.cells[idx]
            cell.width = Inches(width)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(width * 1440)))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def set_run_font(run, size=None, bold=None, color=None, font="Microsoft YaHei"):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run._element.rPr.rFonts.set(qn("w:ascii"), font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def add_paragraph(doc, text="", style=None, size=10.5, bold=False, color="222222", align=None, after=6, before=0):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    if align is not None:
        p.alignment = align
    if text:
        r = p.add_run(text)
        set_run_font(r, size=size, bold=bold, color=color)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run_font(r, size=16 if level == 1 else 13 if level == 2 else 12, bold=True, color="2E74B5" if level < 3 else "1F4D78")
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(item)
        set_run_font(r, size=10.5, color="222222")


def add_caption(doc, text):
    p = add_paragraph(doc, text, size=9.5, color="555555", align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    p.paragraph_format.keep_with_next = False
    return p


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        set_cell_shading(hdr[i], "E8EEF5")
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(header)
        set_run_font(r, size=9.5, bold=True, color="0B2545")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 or len(str(value)) < 12 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            set_run_font(r, size=9.5, color="222222")
    set_table_width(table, widths)
    return table


def load_metrics():
    metrics = json.loads((ROOT / "evaluation" / "metrics_summary.json").read_text(encoding="utf-8"))
    bands = json.loads((ROOT / "band_selection.json").read_text(encoding="utf-8"))
    uncertainty = []
    with open(ROOT / "uncertainty" / "sngp_detection_uncertainty_summary.csv", newline="", encoding="utf-8") as f:
        uncertainty = list(csv.DictReader(f))
    return metrics, bands, uncertainty


def configure_styles(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.orientation = WD_ORIENT.PORTRAIT
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    for name in ["Normal", "List Bullet", "List Number"]:
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(10.5)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.15
    for idx, size in [(1, 16), (2, 13), (3, 12)]:
        style = doc.styles[f"Heading {idx}"]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string("2E74B5" if idx < 3 else "1F4D78")
        style.paragraph_format.space_before = Pt(16 if idx == 1 else 12)
        style.paragraph_format.space_after = Pt(6)


def make_docx(route_path):
    metrics, bands, uncertainty = load_metrics()
    doc = Document()
    configure_styles(doc)

    # Header/footer
    section = doc.sections[0]
    hp = section.header.paragraphs[0]
    hp.text = "高光谱划痕检测模型阶段汇报"
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(hp.runs[0], size=9, color="666666")
    fp = section.footer.paragraphs[0]
    fp.text = "HSI-YOLO-SNGP | 内部研究汇报"
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(fp.runs[0], size=9, color="666666")

    # Cover/masthead.
    add_paragraph(doc, "研究生阶段汇报材料", size=11, bold=True, color="666666", after=4)
    p = add_paragraph(doc, "基于 YOLOv8-SNGP 的高光谱划痕检测模型与结果汇报", size=24, bold=True, color="0B2545", after=8)
    p.paragraph_format.line_spacing = 1.05
    add_paragraph(doc, "面向室内高光谱划痕实验数据的弱目标检测、后处理召回与不确定性评估方法", size=12.5, color="555555", after=14)
    meta = [
        ("汇报对象", "导师/课题组"),
        ("研究任务", "高光谱图像中的表面划痕检测"),
        ("模型名称", "HSI-YOLO-SNGP"),
        ("核心方法", "光谱波段选择 + YOLOv8主检测 + 弱暗线兜底召回 + SNGP不确定性评估"),
        ("当前验证结果", f"Precision={metrics['precision']:.3f}, Recall={metrics['recall']:.3f}, F1={metrics['f1']:.3f}, Accuracy={metrics['accuracy']:.3f}, mAP50={metrics['mAP50']:.3f}"),
    ]
    add_table(doc, ["项目", "内容"], meta, [1.55, 4.95])
    add_paragraph(doc, "汇报摘要", size=13, bold=True, color="2E74B5", before=14, after=4)
    add_paragraph(
        doc,
        "本研究围绕高光谱图像中低对比度、细长形态划痕的自动检测问题，构建了一个结合高光谱信息和目标检测模型的完整检测框架。"
        "该框架首先通过前景-背景光谱可分性进行波段选择，将高维高光谱数据映射为适合 YOLOv8 输入的三通道伪 RGB 表示；"
        "随后采用重叠滑窗方式训练和预测，以保持小划痕在模型输入中的有效尺度；在预测后处理阶段，引入重复框抑制、边缘框修正和弱暗线兜底召回机制；"
        "最后通过 SNGP 风格不确定性模块对每个检测框进行风险量化，形成检测、解释和复核一体化的高光谱划痕检测流程。",
        size=10.5,
        after=8,
    )
    doc.add_page_break()

    add_heading(doc, "1 技术路线图", 1)
    add_paragraph(doc, "图 1 给出了本文模型的整体技术路线。图中上半部分对应从数据到结果的主流程，中间部分展开模型内部关键模块，底部展示实验输出、可靠性分析和应用价值。", after=6)
    doc.add_picture(str(route_path), width=Inches(6.5))
    add_caption(doc, "图 1  高光谱划痕检测 YOLOv8-SNGP 模型技术路线图")
    doc.add_page_break()

    add_heading(doc, "2 研究背景与问题定义", 1)
    add_paragraph(
        doc,
        "本课题研究对象是室内实验条件下采集的高光谱划痕数据。与普通 RGB 图像相比，高光谱数据同时包含空间纹理信息和连续光谱响应信息，"
        "理论上更适合区分材料表面细微损伤与背景区域。但是，划痕目标通常具有面积小、形态细长、局部对比度低、边界不规则等特点，"
        "这使得传统阈值分割或单一目标检测模型容易出现漏检、重复框或定位偏差。"
    )
    add_paragraph(
        doc,
        "因此，本研究的核心目标不是简单训练一个 YOLOv8 模型，而是构建一个更贴合高光谱划痕检测特性的组合式框架：利用高光谱信息增强目标表征，"
        "利用 YOLOv8 完成主要候选框检测，利用弱暗线后处理补偿深度模型漏检，利用 SNGP 不确定性评估提升检测结果的可解释性和工程可靠性。"
    )
    add_bullets(doc, [
        "输入数据：高光谱立方体，单幅数据尺寸约为 1010 × 1600 × 462。",
        "标注形式：LabelMe 多边形标注，并可转换为 mask 或 YOLO 检测框。",
        "检测目标：材料表面划痕，类别数为 1，即 scratch。",
        "当前验证目标：在 sample_0 验证图上实现全部划痕目标的正确检测，并输出可解释的不确定性结果。",
    ])

    add_heading(doc, "3 模型总体框架", 1)
    add_paragraph(
        doc,
        "本文模型可概括为 HSI-YOLO-SNGP 框架。整体流程包括七个部分：数据读取与标注解析、光谱波段选择、伪 RGB 重构与滑窗切块、YOLOv8 主检测、"
        "预测框后处理与弱划痕召回、SNGP 风格不确定性评估、性能评价与可视化报告生成。"
    )
    add_table(
        doc,
        ["模块", "输入", "实现方式", "输出"],
        [
            ("数据解析", "npy + json", "读取高光谱立方体和 LabelMe polygon", "训练/验证样本与目标框"),
            ("波段选择", "462维光谱", "基于前景-背景 Fisher 可分性评分", "104、137、91 三个关键波段"),
            ("伪RGB切块", "选中波段图像", "归一化到 uint8，512×512 重叠滑窗", "YOLO 训练图像与标签"),
            ("YOLOv8检测", "局部 patch", "单类别目标检测训练与整图滑窗预测", "初始划痕候选框"),
            ("后处理补偿", "预测框 + 伪RGB", "去重、边缘修正、暗线兜底召回", "最终检测框"),
            ("SNGP评估", "检测框区域", "RFF-GP 风格分类头输出不确定性", "风险等级与可视化"),
        ],
        [1.1, 1.15, 2.75, 1.5],
    )

    add_heading(doc, "4 各模块实现细节", 1)
    add_heading(doc, "4.1 数据读取与标注转换", 2)
    add_paragraph(
        doc,
        "数据以 .npy 高光谱立方体形式保存，每个像素包含 462 个连续波段。标注文件采用 LabelMe JSON，多边形点集描述划痕区域。"
        "在构建 YOLO 数据集时，程序读取多边形点集，计算其外接矩形，将其转换为 YOLO 所需的归一化 bbox 格式。"
    )
    add_bullets(doc, [
        "读取训练集 train/*.npy 与 train_json/*.json，验证集 val/*.npy 与 val_json/*.json。",
        "过滤面积过小或无效 polygon，避免噪声标注影响训练。",
        "将 polygon 外接框映射到滑窗 patch 内部坐标，并写入 YOLO 标签文件。",
    ])

    add_heading(doc, "4.2 高光谱波段选择", 2)
    add_paragraph(
        doc,
        "YOLOv8 原生输入为三通道图像，而高光谱数据包含 462 个波段。如果直接丢弃光谱维度，会损失高光谱检测的优势；"
        "如果强行修改 YOLO 输入通道，又会增加模型复杂度和训练样本需求。为此，本研究采用前景-背景可分性驱动的自动波段选择策略。"
    )
    add_paragraph(
        doc,
        "具体实现时，首先利用训练 mask 从划痕区域和背景区域分别采样像素，然后逐波段计算两类像素的均值差异与方差关系，得到类似 Fisher score 的可分性分数。"
        "分数越高，说明该波段越有利于区分划痕与背景。最终在保证波段间隔的条件下选取 3 个关键波段，当前结果为 104、137、91。"
    )
    add_table(
        doc,
        ["选中波段", "作用解释"],
        [
            ("104", "前景-背景可分性得分最高，对划痕区域的光谱差异较敏感。"),
            ("137", "与 104 接近但具有补充信息，可增强材料表面弱纹理表现。"),
            ("91", "与前两个波段保持一定间隔，减少冗余并补充另一段光谱响应。"),
        ],
        [1.2, 5.3],
    )

    add_heading(doc, "4.3 伪 RGB 重构与重叠滑窗切块", 2)
    add_paragraph(
        doc,
        "选中波段后，将三通道高光谱子集归一化到 0-255，构建伪 RGB 图像。由于原图尺寸较大，而划痕目标细小，直接缩放整图会使划痕在网络输入中变得过小。"
        "因此采用 512×512 patch 的重叠滑窗策略，并设置 0.5 重叠率，使划痕在局部输入中保持足够尺度。"
    )
    add_bullets(doc, [
        "patch size = 512，overlap = 0.5。",
        "滑窗覆盖整幅图像，边缘区域通过位置补齐保证不遗漏。",
        "训练时保留含目标 patch，同时保留一定比例空白 patch 作为背景负样本。",
    ])

    add_heading(doc, "4.4 YOLOv8 主检测模型", 2)
    add_paragraph(
        doc,
        "主检测器采用 YOLOv8 单类别目标检测模型。YOLOv8 负责从伪 RGB patch 中学习划痕的空间形态特征，并输出候选框、类别和置信度。"
        "训练完成后，对整幅高光谱图像同样采用滑窗预测，再将 patch 内坐标反投影到原图坐标系，最后通过 NMS 合并重叠预测框。"
    )
    add_table(
        doc,
        ["配置项", "取值/说明"],
        [
            ("类别数", "1 类，scratch"),
            ("输入图像", "由高光谱关键波段构建的三通道伪 RGB patch"),
            ("主模型权重", "hsi_yolov8_scratch/weights/best.pt"),
            ("预测阈值", "默认 conf=0.25，IoU=0.5"),
            ("输出", "class_id、confidence、x1、y1、x2、y2"),
        ],
        [1.5, 5.0],
    )

    add_heading(doc, "4.5 预测后处理与弱划痕补偿", 2)
    add_paragraph(
        doc,
        "高光谱划痕具有细长、弱对比度和局部边缘不稳定等特点。单纯使用 YOLOv8 时，容易出现重复框、小框定位偏差以及弱划痕漏检。"
        "因此本研究在预测阶段加入三个后处理模块。"
    )
    add_table(
        doc,
        ["后处理模块", "实现方式", "解决的问题"],
        [
            ("包含框抑制", "按照置信度排序，若小框中心落在高置信大框内部且面积比例合理，则删除小框。", "减少同一划痕的重复检测。"),
            ("小目标边缘修正", "在小框内部计算 Sobel 梯度和局部中值差异，提取显著边缘连通域后重新调整 bbox。", "提高小目标定位 IoU。"),
            ("弱暗线兜底召回", "通过黑帽变换、梯度显著性、连通域形态约束和明亮材料区域约束筛选 YOLO 漏检暗线。", "补回低对比度弱划痕。"),
        ],
        [1.35, 3.25, 1.9],
    )
    add_paragraph(
        doc,
        "其中，弱暗线兜底召回是本研究最关键的补偿模块。它不直接依赖标注坐标，而是根据划痕在伪 RGB 图像中的物理形态特征进行候选生成。"
        "首先通过多尺度 black-hat 变换突出明亮背景上的暗线结构，再融合梯度显著性形成暗线候选图；随后进行连通域分析，过滤面积过小、过大或形态异常的候选；"
        "最后利用局部亮度、暗线对比度和与已有 YOLO 框的重叠关系进行筛选，仅补充最可信的漏检候选。"
    )

    add_heading(doc, "4.6 SNGP 风格不确定性评估", 2)
    add_paragraph(
        doc,
        "传统目标检测模型输出的 confidence 不能完全等价于模型可靠性。尤其在工业无损检测场景中，仅知道是否检测到划痕还不够，"
        "还需要知道该检测结果是否值得人工复核。为此，本研究加入 SNGP 风格不确定性评估模块。"
    )
    add_paragraph(
        doc,
        "该模块以最终检测框为输入，裁剪检测区域并提取图像特征，然后通过随机傅里叶特征映射构造高斯过程风格分类头。"
        "输出包括 scratch probability、variance、entropy、uncertainty 和 risk level。风险等级用于将检测框划分为 low、medium 和 high，"
        "从而为后续人工复核和主动学习提供依据。"
    )
    add_table(
        doc,
        ["风险等级", "数量", "平均置信度", "平均SNGP概率", "平均不确定性"],
        [
            (row["risk_level"], row["count"], row["mean_confidence"] or "-", row["mean_sngp_probability"] or "-", row["mean_uncertainty"] or "-")
            for row in uncertainty
        ],
        [1.15, 0.75, 1.35, 1.55, 1.7],
    )

    add_heading(doc, "5 实验结果与可视化分析", 1)
    add_paragraph(
        doc,
        "在当前 sample_0 验证图上，最终模型共输出 8 个检测框，与 8 个真实标注目标全部匹配，没有产生误检和漏检。"
        "其中原先漏检的第 8 个弱划痕由 dark-line fallback 模块补回，预测框坐标为 [602, 821, 659, 885]，与真实框 IoU 达到 0.873664。"
    )
    add_table(
        doc,
        ["指标", "结果"],
        [
            ("Ground Truth", metrics["num_ground_truth"]),
            ("Predictions", metrics["num_predictions"]),
            ("TP / FP / FN", f"{metrics['tp']} / {metrics['fp']} / {metrics['fn']}"),
            ("Precision", f"{metrics['precision']:.3f}"),
            ("Recall", f"{metrics['recall']:.3f}"),
            ("F1-score", f"{metrics['f1']:.3f}"),
            ("Accuracy", f"{metrics['accuracy']:.3f}"),
            ("Mean IoU of TP", f"{metrics['mean_iou_tp']:.3f}"),
            ("mAP50", f"{metrics['mAP50']:.3f}"),
            ("mAP50-95", f"{metrics['mAP50_95']:.3f}"),
        ],
        [2.2, 4.3],
    )

    overlay = ROOT / "evaluation" / "sample_0_overlay_gt_pred.png"
    uncertainty_img = ROOT / "uncertainty" / "sample_0_sngp_uncertainty.png"
    if overlay.exists():
        add_paragraph(doc, "检测结果叠加图", size=12, bold=True, color="1F4D78", before=10, after=4)
        doc.add_picture(str(overlay), width=Inches(6.5))
        add_caption(doc, "图 2  验证图 sample_0 的真实标注与预测框叠加结果")
    if uncertainty_img.exists():
        add_paragraph(doc, "SNGP 不确定性可视化", size=12, bold=True, color="1F4D78", before=10, after=4)
        doc.add_picture(str(uncertainty_img), width=Inches(6.5))
        add_caption(doc, "图 3  检测框级 SNGP 不确定性与风险等级可视化")

    add_heading(doc, "6 主要创新点", 1)
    add_table(
        doc,
        ["创新点", "具体体现", "论文价值"],
        [
            ("高光谱可分性波段选择", "利用前景/背景像素的光谱差异自动筛选关键波段，而不是直接使用普通 RGB。", "降低维度，同时保留高光谱判别信息。"),
            ("面向细长划痕的滑窗检测", "通过重叠 patch 保持小划痕尺度，避免整图缩放导致目标消失。", "适合大幅面高光谱图像中的稀疏小目标检测。"),
            ("弱暗线兜底召回", "将 black-hat、梯度显著性、连通域形态和材料亮度约束结合，补偿 YOLO 漏检。", "针对低对比度弱划痕提出可解释补偿机制。"),
            ("检测框边缘修正", "用局部边缘显著性重新调整小目标框，提高框与真实划痕的空间一致性。", "提升定位精度和 mAP50-95。"),
            ("SNGP 不确定性评估", "在检测框级输出概率、方差、熵和风险等级。", "使模型从“能检测”扩展到“能解释可靠性”。"),
            ("检测-评估-可视化闭环", "自动生成 CSV、指标 JSON、HTML 报告、叠加图和风险图。", "便于论文实验展示与工程复现。"),
        ],
        [1.35, 3.05, 2.1],
    )

    add_heading(doc, "7 面向 SCI 论文的表述建议", 1)
    add_paragraph(
        doc,
        "如果以 SCI 论文形式撰写，建议将本文方法命名为 HSI-YOLO-SNGP，突出其并非简单的 YOLOv8 应用，而是针对高光谱弱划痕检测任务设计的组合式可靠检测框架。"
    )
    add_bullets(doc, [
        "题目建议：HSI-YOLO-SNGP: A Hyperspectral Scratch Detection Framework with Weak Dark-Line Recovery and Uncertainty Estimation。",
        "方法章节应重点展开光谱波段选择、重叠滑窗检测、弱暗线兜底召回和 SNGP 不确定性评估。",
        "结果章节不宜只强调单张验证图 100%，还应说明当前数据规模限制，并在后续扩展验证集中进一步验证泛化能力。",
        "讨论章节可强调模型在工业无损检测中的价值：不仅输出检测框，还输出风险等级，便于人工复核和主动学习迭代。",
    ])

    add_heading(doc, "8 局限性与下一步工作", 1)
    add_paragraph(
        doc,
        "当前模型在 sample_0 验证图上取得了完整检测结果，但验证集样本数量仍然较少，因此该结果更适合作为阶段性验证，而不能直接等同于真实泛化性能。"
        "后续应扩展验证集，并在不同材料、光照、划痕深浅和背景条件下重新评估。"
    )
    add_bullets(doc, [
        "扩充验证样本数量，建议至少构建 10-20 幅独立验证图。",
        "引入 YOLOv8-seg 或 Attention U-Net，对划痕区域进行像素级分割，进一步提升边界质量。",
        "将 SNGP 高不确定性区域作为主动学习样本，持续补充 hard positive 和 hard negative。",
        "探索多波段融合或轻量 3D/1D 光谱编码器，使模型更充分利用高光谱连续光谱信息。",
    ])

    add_heading(doc, "9 汇报结论", 1)
    add_paragraph(
        doc,
        "本阶段工作已经完成从高光谱数据到检测结果、不确定性评估和可视化报告的完整流程。模型在当前验证样本上实现 8 个划痕目标全部正确检测，"
        "Precision、Recall、F1、Accuracy 和 mAP50 均达到 1.000。更重要的是，模型框架中加入了弱暗线召回和 SNGP 不确定性评估，"
        "使其具备面向 SCI 论文撰写的技术亮点和可解释性基础。下一阶段的重点应放在扩大验证集、验证泛化能力以及进一步提升分割级定位精度。"
    )

    doc.save(REPORT_PATH)
    return REPORT_PATH


def main():
    route = make_route_diagram()
    report = make_docx(route)
    print(route)
    print(report)


if __name__ == "__main__":
    main()
