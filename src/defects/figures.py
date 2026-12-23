"""仅从首轮汇总的总体计数生成两张脱敏 SVG，不读取判读明细。"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from .pilot import LABELS, TITLES, kappa, percent

INK, MUTED, RULE = "#18332f", "#47625b", "#d5dfda"
GREEN, ORANGE, BROWN = "#12634f", "#ffdbb5", "#793410"
WIDTH = 1120


def text(svg, x, y, value, size=20, fill=INK, weight=400, anchor="start"):
    node = ET.SubElement(svg, "text", {
        "x": f"{x:g}", "y": f"{y:g}", "font-size": str(size), "fill": fill,
        "font-weight": str(weight), "text-anchor": anchor,
    })
    node.text = str(value)


def box(svg, x, y, w, h, color, radius=0):
    ET.SubElement(svg, "rect", {
        "x": f"{x:g}", "y": f"{y:g}", "width": f"{w:g}", "height": f"{h:g}",
        "fill": color, "rx": str(radius),
    })


def canvas(title, subtitle, height, stats):
    svg = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg", "width": str(WIDTH), "height": str(height),
        "viewBox": f"0 0 {WIDTH} {height}", "role": "img", "aria-labelledby": "heading",
        "font-family": "Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif",
    })
    ET.SubElement(svg, "title", {"id": "heading"}).text = title
    box(svg, 0, 0, WIDTH, height, "#ffffff")
    text(svg, 44, 56, title, 32, weight=700)
    text(svg, 44, 94, subtitle, 19, MUTED)
    for x, label, color in [(870, "一致", GREEN), (982, "分歧", ORANGE)]:
        box(svg, x, 36, 25, 19, color, 4)
        text(svg, x+37, 53, label, 19, weight=600)
    box(svg, 44, 117, WIDTH-88, 1, RULE)
    box(svg, 0, height-65, WIDTH, 65, "#eff5f1")
    n = stats["independent"]["pairs"]
    note = (f"双方均确认独立判读的配对有 {n} 张。" if n else "无可确认的双人独立配对，独立一致率为 NA。")
    text(svg, 44, height-26, "统计包含辅助判读及来源未确认的记录。" + note, 19, MUTED)
    return svg


def agreement_chart(stats):
    n = stats["images"]
    svg = canvas("首轮主标与复标的一致性",
                 f"共 {n} 张照片。每项只纳入双方判断明确的照片，κ 使用未加权 Cohen’s κ。", 506, stats)
    for i, field in enumerate(LABELS):
        s = stats[field]
        y = 149 + 152*i
        text(svg, 44, y+22, TITLES[field], 24, weight=600)
        text(svg, 44, y+68, percent(s["rate"]), 37, GREEN, 700)
        text(svg, 44, y+103, "κ = " + kappa(s["kappa"]), 21, MUTED)
        x, width = 248, WIDTH-44-248
        box(svg, x, y, width, 59, "#edf1ef")
        if s["valid"]:
            for key, color, ink in [("agree", GREEN, "#ffffff"), ("disagree", ORANGE, BROWN)]:
                size = width*s[key]/s["valid"]
                box(svg, x, y, size, 59, color)
                if size >= 100:
                    text(svg, x+size/2, y+38, f"{s[key]} 张", 24, ink, 700, "middle")
                x += size
        else:
            text(svg, x+width/2, y+38, "无有效配对", 22, MUTED, 500, "middle")
        text(svg, 248, y+99, f"有效 {s['valid']} / {n} 张（{percent(s['valid']/n)}）", 19, MUTED)
        text(svg, 550, y+99, f"缺标 {s['missing']} 张　待复核 {s['pending']} 张", 19, MUTED)
        text(svg, WIDTH-44, y+99, "期望一致率 " + percent(s["expected"]), 19, MUTED, anchor="end")
    box(svg, 44, 276, WIDTH-88, 1, RULE)
    return svg


def confusion_chart(stats):
    svg = canvas("首轮判读混淆矩阵",
                 "行是主标，列是复标。单元格为照片张数，主对角线表示一致。缺标和待复核按项排除。", 554, stats)
    box(svg, WIDTH/2, 142, 1, 319, RULE)
    for i, (field, labels) in enumerate(LABELS.items()):
        s = stats[field]
        m = s["matrix"]
        x, y, w, h = 139+531*i, 224, 318/len(labels), 183/len(labels)
        text(svg, x-95, 162, TITLES[field], 24, weight=600)
        text(svg, x+389, 162, f"一致 {s['agree']} / {s['valid']} 张", 19, MUTED, anchor="end")
        text(svg, x-13, y-16, "主 / 复", 19, MUTED, anchor="end")
        text(svg, x+362, y-16, "合计", 19, MUTED, anchor="middle")
        text(svg, x-13, y+223, "合计", 19, MUTED, anchor="end")
        for j, label in enumerate(labels):
            cx, cy = x+w*(j+.5), y+h*(j+.5)
            text(svg, cx, y-16, label, 20, anchor="middle")
            text(svg, x-13, cy+7, label, 20, anchor="end")
            text(svg, x+362, cy+7, sum(m[label].values()), 20, MUTED, 600, "middle")
            text(svg, cx, y+223, sum(m[r][label] for r in labels), 20, MUTED, 600, "middle")
            for k, other in enumerate(labels):
                bg, fg = (GREEN, "#ffffff") if j == k else (ORANGE, BROWN)
                box(svg, x+k*w+2, y+j*h+2, w-4, h-4, bg, 6)
                text(svg, x+w*(k+.5), cy+9, m[label][other], 26, fg, 700, "middle")
        text(svg, x+362, y+223, s["valid"], 21, INK, 700, "middle")
    return svg


def generate(stats, out):
    n = stats["images"]
    if type(n) is not int or n <= 0 or type(stats["independent"]["pairs"]) is not int:
        raise ValueError("首轮汇总张数无效")
    for field, labels in LABELS.items():
        s = stats[field]
        m = s["matrix"]
        counts = [m[a][b] for a in labels for b in labels]
        counts_to_check = counts + [s[k] for k in ("valid", "agree", "disagree", "missing", "pending")]
        if (any(type(v) is not int or v < 0 for v in counts_to_check)
                or sum(counts) != s["valid"] or sum(m[a][a] for a in labels) != s["agree"]
                or s["agree"] + s["disagree"] != s["valid"]
                or s["valid"] + s["missing"] + s["pending"] != n):
            raise ValueError("矩阵与汇总计数不符")
    out.mkdir(parents=True, exist_ok=True)
    for name, svg in [("agreement", agreement_chart(stats)), ("confusion_matrix", confusion_chart(stats))]:
        ET.indent(svg)
        (out / (name + ".svg")).write_text(ET.tostring(svg, encoding="unicode") + "\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path, help="pilot.py 生成的 summary.json")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    generate(json.loads(args.summary.read_text(encoding="utf-8-sig")), args.out)


if __name__ == "__main__":
    main()
