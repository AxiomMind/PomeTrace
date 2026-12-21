"""Export an internal D2 per-horizon table and training curves from a scored run."""
import argparse
import csv
import html
import json
from pathlib import Path
import re
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "local/d2/runs"


def export(folder):
    scores = json.loads((folder / "scores.json").read_text())
    cfg = json.loads((folder / "config.json").read_text())
    label = "SYNTHETIC TEST ONLY" if scores["mode"] == "smoke" else "Reviewed labels"
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        table = csv.writer(stream)
        table.writerow(["mode", "fold", "seed", "variant", "horizon", "n", "missing",
                        "healthy", "onset", "advanced", "macro_f1", "onset_recall", "stage_mae"])
        for key, entries in scores["results"].items():
            for item in entries:
                m = [item[k] for k in ("macro_f1", "onset_recall", "stage_mae")]
                table.writerow([label, *key.split("/"), item["horizon"], item["n"], item["missing"],
                                *item["support"], *("NA" if v is None else v for v in m)])
    curves = {}
    for path in sorted(folder.glob("fold*/seed*/*/loss.json")):
        runs = curves.setdefault(path.parent.name, [])
        runs.append([row["loss"] for row in json.loads(path.read_text())])
    if not curves:
        return
    height = 102 + 152*((len(curves)+1)//2)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{height}">',
           '<rect width="100%" height="100%" fill="#f6f8fc"/>',
           '<g font-family="Arial,sans-serif" fill="#143048">',
           '<text x="30" y="36" font-size="22" font-weight="bold">D2 / Training loss by epoch</text>',
           f'<text x="30" y="65" font-size="15" fill="#b44027">{label} | '
           f'{len(cfg["folds"])} folds x {len(cfg["seeds"])} seeds | '
           'Thin lines: runs, bold: mean. Loss terms vary by model.</text>']
    for i, (variant, runs) in enumerate(sorted(curves.items())):
        left, top = 30+(i%2)*460, 85+(i//2)*152
        low, high = min(map(min, runs)), max(map(max, runs))
        svg.extend([f'<g transform="translate({left} {top})">',
                    '<rect width="426" height="140" rx="10" fill="white"/>',
                    f'<text x="16" y="24" font-size="15">{html.escape(variant)}</text>'])
        avg = [mean(a) for a in zip(*runs)]
        for j, seq in enumerate(runs+[avg]):
            coords = [(74+320*n/max(1,len(seq)-1), 102-58*(v-low)/max(1e-8,high-low))
                      for n,v in enumerate(seq)]
            points = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
            width, color = (3, "#006f67") if j==len(runs) else (1, "#c6dbea")
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" fill="none"/>')
            if len(seq)==1:
                svg.append(f'<circle cx="74" cy="{coords[0][1]}" r="3" fill="{color}"/>')
        for x,y,text in [(12,47,f"{high:.4f}"), (12,106,f"{low:.4f}"),
                         (70,126,"Epoch 1"), (324,126,f"Epoch {len(avg)}")]:
            svg.append(f'<text x="{x}" y="{y}" font-size="12">{text}</text>')
        svg.append("</g>")
    (folder / "loss.svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True)
    args = cli.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        cli.error("Invalid run ID")
    export(BASE / args.run)
