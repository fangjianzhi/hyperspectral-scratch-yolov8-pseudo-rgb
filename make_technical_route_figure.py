from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
OUT_PATH = OUT_DIR / "technical_route_pseudo_rgb_yolov8.png"

W, H = 3200, 1900
BG = "#F7F9FC"
INK = "#172033"
MUTED = "#536176"
LINE = "#AAB6C5"
BLUE = "#DDEEFF"
GREEN = "#E4F4E8"
YELLOW = "#FFF2CF"
ORANGE = "#FFE5D2"
PURPLE = "#EAE3F8"
RED = "#FBE1E4"
CYAN = "#DDF3F4"
NAVY = "#275D8C"


def font(size, bold=False):
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size=size)


F_TITLE = font(66, True)
F_SUBTITLE = font(28)
F_CARD_TITLE = font(31, True)
F_BODY = font(25)
F_SMALL = font(21)
F_SECTION = font(36, True)
F_METRIC = font(27, True)


def rounded(draw, box, fill, outline="#9AA9BB", radius=24, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered(draw, xy, text, fnt, fill=INK):
    draw.text(xy, text, font=fnt, fill=fill, anchor="mm")


def lines(draw, x, y, values, fnt=F_BODY, fill=INK, gap=43, bullet=True):
    for i, value in enumerate(values):
        prefix = "• " if bullet else ""
        draw.text((x, y + i * gap), prefix + value, font=fnt, fill=fill)


def arrow(draw, x1, y1, x2, y2, fill=NAVY, width=9):
    draw.line((x1, y1, x2, y2), fill=fill, width=width)
    length = 24
    if abs(x2 - x1) >= abs(y2 - y1):
        sign = 1 if x2 > x1 else -1
        points = [(x2, y2), (x2 - sign * length, y2 - 15), (x2 - sign * length, y2 + 15)]
    else:
        sign = 1 if y2 > y1 else -1
        points = [(x2, y2), (x2 - 15, y2 - sign * length), (x2 + 15, y2 - sign * length)]
    draw.polygon(points, fill=fill)


def card(draw, x, y, w, h, number, title, items, fill):
    rounded(draw, (x, y, x + w, y + h), fill)
    draw.ellipse((x + 22, y + 20, x + 72, y + 70), fill="#FFFFFF", outline=NAVY, width=3)
    centered(draw, (x + 47, y + 45), str(number), font(24, True), NAVY)
    centered(draw, (x + w / 2 + 18, y + 49), title, F_CARD_TITLE)
    draw.line((x + 22, y + 87, x + w - 22, y + 87), fill="#B7C4D2", width=2)
    lines(draw, x + 31, y + 112, items, F_SMALL, gap=38)


def mini_cube(draw, x, y):
    for offset, color in [(24, "#9DC4E6"), (12, "#72A7D4"), (0, "#4D8CC2")]:
        draw.polygon([(x + offset, y), (x + 110 + offset, y + 30),
                      (x + 110 + offset, y + 105), (x + offset, y + 75)],
                     fill=color, outline="#356C9B")
    for i in range(5):
        draw.line((x + 10 + i * 20, y + 4, x + 10 + i * 20, y + 78), fill="#DDEEFF", width=2)


def section_header(draw, x, y, number, title, color):
    draw.ellipse((x, y, x + 54, y + 54), fill=color, outline=NAVY, width=3)
    centered(draw, (x + 27, y + 27), number, font(25, True), NAVY)
    draw.text((x + 72, y + 4), title, font=F_SECTION, fill=INK)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)

    centered(draw, (W / 2, 78), "基于光谱判别选波与 YOLOv8-SNGP 的高光谱划痕检测技术路线", F_TITLE)
    centered(draw, (W / 2, 142), "Pseudo-RGB hyperspectral scratch detection: data → spectral projection → detection → uncertainty", F_SUBTITLE, MUTED)
    draw.line((95, 188, W - 95, 188), fill=NAVY, width=5)

    # Top-level pipeline
    y, h, w, gap = 235, 410, 405, 38
    xs = [80 + i * (w + gap) for i in range(7)]
    cards = [
        ("数据获取", ["高光谱立方体 .npy", "1010×1600×462", "训练4景 / 验证1景", "LabelMe多边形标注"], BLUE),
        ("数据预处理", ["异常值与尺寸检查", "划痕掩膜生成", "前景/背景光谱采样", "训练与验证按整景划分"], GREEN),
        ("判别波段选择", ["Fisher可分性评分", "最小波段间隔约束", "选择 104/137/91", "保留关键光谱差异"], YELLOW),
        ("伪RGB重构", ["逐波段1%–99%拉伸", "三波段映射为RGB", "512×512重叠切片", "重叠率50%"], ORANGE),
        ("YOLOv8检测", ["C2f + SPPF主干", "PAN-FPN多尺度融合", "Anchor-free检测头", "AdamW + CIoU/DFL"], PURPLE),
        ("划痕感知后处理", ["包含框抑制", "小框边缘精修", "弱暗线候选恢复", "整景坐标重建 + NMS"], RED),
        ("评估与可信输出", ["Precision/Recall/F1", "Accuracy/mAP/IoU", "SNGP不确定性", "叠加图与目标图册"], CYAN),
    ]
    for i, (title, items, fill) in enumerate(cards):
        card(draw, xs[i], y, w, h, i + 1, title, items, fill)
        if i < len(cards) - 1:
            arrow(draw, xs[i] + w + 6, y + h / 2, xs[i + 1] - 8, y + h / 2)

    # Detailed lower panel
    panel_y, panel_h = 700, 760
    rounded(draw, (70, panel_y, W - 70, panel_y + panel_h), "#FFFFFF", outline="#8798AD", radius=28, width=4)
    draw.line((1040, panel_y + 25, 1040, panel_y + panel_h - 25), fill="#B8C3D0", width=3)
    draw.line((2180, panel_y + 25, 2180, panel_y + panel_h - 25), fill="#B8C3D0", width=3)

    # Spectral branch
    section_header(draw, 105, 735, "A", "光谱特征构建", "#CFE6FB")
    mini_cube(draw, 145, 835)
    draw.text((320, 830), "输入光谱向量", font=F_CARD_TITLE, fill=INK)
    draw.text((320, 878), "X: H x W x 462", font=font(29, True), fill=NAVY)
    arrow(draw, 500, 930, 660, 930)
    rounded(draw, (660, 820, 990, 1045), YELLOW, radius=18)
    centered(draw, (825, 860), "Fisher评分", F_CARD_TITLE)
    centered(draw, (825, 920), "J(k) = (mu_s - mu_b)^2", font(25, True), NAVY)
    centered(draw, (825, 964), "────────────", F_SMALL, NAVY)
    centered(draw, (825, 1004), "var_s + var_b + eps", font(25, True), NAVY)
    rounded(draw, (130, 1090, 990, 1385), "#F7FBFF", radius=18)
    draw.text((165, 1120), "波段选择策略", font=F_CARD_TITLE, fill=INK)
    lines(draw, 170, 1172, [
        "划痕/背景各采样 24,000 个像素", "按 J(k) 降序并施加最小间隔", "输出波段：[104, 137, 91]",
        "仅三通道进入YOLO；其余波段用于筛选",
    ], F_BODY, gap=48)

    # Model branch
    section_header(draw, 1080, 735, "B", "检测网络与整景推理", "#E6DCF7")
    stages = [
        (1100, 835, 210, 150, ORANGE, "伪RGB切片", "3×512×512"),
        (1360, 835, 235, 150, BLUE, "Backbone", "Conv+C2f+SPPF"),
        (1645, 835, 220, 150, GREEN, "Neck", "PAN-FPN"),
        (1915, 835, 220, 150, PURPLE, "Detect", "P3/P4/P5"),
    ]
    for i, (x0, y0, ww, hh, fill, title, subtitle) in enumerate(stages):
        rounded(draw, (x0, y0, x0 + ww, y0 + hh), fill, radius=18)
        centered(draw, (x0 + ww / 2, y0 + 55), title, F_CARD_TITLE)
        centered(draw, (x0 + ww / 2, y0 + 108), subtitle, F_SMALL, MUTED)
        if i < len(stages) - 1:
            arrow(draw, x0 + ww + 8, y0 + hh / 2, stages[i + 1][0] - 10, y0 + hh / 2)
    draw.text((1110, 1040), "多尺度检测结果", font=F_CARD_TITLE, fill=INK)
    arrow(draw, 1370, 1070, 1510, 1070)
    rounded(draw, (1510, 1020, 2115, 1150), RED, radius=18)
    centered(draw, (1812, 1055), "划痕几何与灰度先验", F_CARD_TITLE)
    centered(draw, (1812, 1103), "包含框抑制 → 边缘精修 → 暗线恢复", F_SMALL, MUTED)
    arrow(draw, 1812, 1160, 1812, 1220)
    rounded(draw, (1120, 1220, 2115, 1390), "#F7FBFF", radius=18)
    centered(draw, (1618, 1260), "重叠窗口坐标回映射与全局NMS", F_CARD_TITLE)
    centered(draw, (1618, 1312), "局部框 (x₁,y₁,x₂,y₂) → 原始整景坐标", F_BODY, NAVY)
    centered(draw, (1618, 1355), "输出：划痕位置、置信度、可视化叠加图", F_BODY, MUTED)

    # Uncertainty and metrics
    section_header(draw, 2220, 735, "C", "SNGP不确定性与性能评估", "#D8F0EF")
    rounded(draw, (2240, 820, 3100, 1035), CYAN, radius=18)
    draw.text((2275, 850), "后验不确定性分支", font=F_CARD_TITLE, fill=INK)
    lines(draw, 2280, 902, [
        "检测统计特征 → 随机傅里叶特征(RFF)", "高斯过程式输出 → 概率与方差", "低/中/高不确定性分级与可靠性分析",
    ], F_BODY, gap=42)
    rounded(draw, (2240, 1065, 3100, 1390), "#F8FAFD", radius=18)
    draw.text((2275, 1095), "当前验证样本结果（n=1整景）", font=F_CARD_TITLE, fill=INK)
    metrics = [
        ("Precision", "1.000"), ("Recall", "1.000"), ("F1", "1.000"),
        ("Accuracy", "1.000"), ("mIoU", "0.762"), ("mAP50-95", "0.544"),
    ]
    for idx, (name, value) in enumerate(metrics):
        col, row = idx % 3, idx // 3
        x0, y0 = 2275 + col * 270, 1160 + row * 92
        rounded(draw, (x0, y0, x0 + 240, y0 + 72), "#FFFFFF", outline="#B6C3D1", radius=12, width=2)
        draw.text((x0 + 15, y0 + 12), name, font=F_SMALL, fill=MUTED)
        draw.text((x0 + 225, y0 + 11), value, font=F_METRIC, fill=NAVY, anchor="ra")
    centered(draw, (2670, 1360), "注：100%为当前单幅验证整景结果，不等同于跨样本泛化性能", F_SMALL, "#A33A45")

    # Innovation ribbon
    rounded(draw, (70, 1510, W - 70, 1810), "#FFFFFF", outline=NAVY, radius=25, width=4)
    centered(draw, (W / 2, 1555), "面向高光谱表面划痕检测的关键创新点", F_SECTION)
    innovations = [
        ("01", "光谱判别驱动", "利用划痕/背景Fisher可分性自动选波，\n替代经验式RGB组合。", BLUE),
        ("02", "小目标保持", "重叠切片与PAN-FPN协同，\n保持细长弱划痕的空间尺度。", GREEN),
        ("03", "领域后处理", "融合包含关系、边缘与暗线先验，\n针对低对比划痕减少漏检。", RED),
        ("04", "可信检测", "将SNGP式后验不确定性关联到检测框，\n同时报告性能与风险。", CYAN),
    ]
    box_w = 700
    for i, (num, title, desc, fill) in enumerate(innovations):
        x0 = 105 + i * 765
        rounded(draw, (x0, 1610, x0 + box_w, 1770), fill, radius=18)
        draw.ellipse((x0 + 22, 1640, x0 + 90, 1708), fill="#FFFFFF", outline=NAVY, width=3)
        centered(draw, (x0 + 56, 1674), num, F_SMALL, NAVY)
        draw.text((x0 + 112, 1632), title, font=F_CARD_TITLE, fill=INK)
        draw.multiline_text((x0 + 112, 1680), desc, font=F_SMALL, fill=MUTED, spacing=8)

    centered(draw, (W / 2, 1850), "图：高光谱选波伪RGB输入版本（与462波段直接输入版本区分）", F_SMALL, MUTED)
    image.save(OUT_PATH, dpi=(300, 300), quality=96)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
