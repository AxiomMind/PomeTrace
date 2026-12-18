"""以周次检索的聚合计数生成 SVG，不嵌入图片、路径或逐样本结果。"""
import json

from .history import ROOT


def render(probe):
    grid = probe["confusion"]
    correct, n = probe["correct"], probe["n"]
    swaps = grid[0][1] + grid[1][0]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="586" '
             'viewBox="0 0 900 586" role="img" aria-labelledby="title">',
             '<title id="title">四项气象特征逐树留出的周次检索混淆矩阵</title>',
             '<rect width="900" height="586" fill="#f8faf9"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, text, size=15, color="#183e3b", weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    label(32, 43, "仅凭天气，能认出哪一周？", 26, weight=700)
    label(32, 74, "行表示实际拍摄周，列表示检索周。格内为照片数，空白格为零。", 16)
    label(60, 115, "周", 14, anchor="middle")
    for i in range(10):
        label(110 + i*48, 115, f"{i+1:02}", anchor="middle")
        label(60, 153 + i*42, f"{i+1:02}", anchor="middle")
        for j, count in enumerate(grid[i]):
            color = "#e9efed" if not count else "#11675d" if i == j else "#ffd2a4"
            x, y = 88 + j*48, 129 + i*42
            parts.append(f'<rect x="{x}" y="{y}" width="44" height="38" rx="4" fill="{color}"/>')
            if count:
                label(x+22, y+25, count, 16, "#ffffff" if i == j else "#783508", 600, "middle")
    label(610, 151, "周次命中率", 17, weight=600)
    label(607, 207, f"{correct/n:.2%}", 48, "#11675d", 700)
    label(610, 239, f"命中 {correct:,} / {n:,} 张", 17)
    label(610, 279, f"多数周基线  {probe['baseline_accuracy']:.2%}", 16)
    label(610, 353, f"误判 {n-correct} 张", 21, "#92450e", 700)
    label(610, 388, f"其中 {swaps} 张在第 1、2 周之间", 16)
    label(610, 416, "互相混淆。", 16)
    label(610, 490, "附件 1  ·  第 1 至 10 周", 15, "#476864")
    label(610, 519, "逐树留出  ·  未使用病害标签", 15, "#476864")
    return "\n".join(parts + ["</g></svg>"])


if __name__ == "__main__":
    data = json.loads((ROOT / "local/week_probe.json").read_text(encoding="utf-8"))
    (ROOT / "local/week_confusion.svg").write_text(render(data["results"][0]), encoding="utf-8")
