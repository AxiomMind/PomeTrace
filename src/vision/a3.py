"""A3 simulated delivery rehearsal. No model, photos or label files are read."""
import json
import re
from pathlib import Path

from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[2]
GROUPS = json.loads((ROOT / "protocol/folds.json").read_bytes())
FOLD = {tree: i for i, group in enumerate(GROUPS, 1) for tree in group}
STAGES = ("健康期", "初发期", "发病期")
FLAGS = ("low_visibility", "small_lesion", "color_change", "scratch")


def mock():
    sources, rows = [], []
    for i in range(2659):
        tree, week = i % 10 + 1, i // 270 + 1
        key = (f"week_{week:02}", f"{tree}_{i // 10 % 27 + 1}")
        excluded = i >= 2656
        sources.append(dict(key=key, exclusion="模拟损坏，未恢复" if excluded else ""))
        if excluded:
            continue
        truth = (i // 10) % 3
        auto = (truth + 1) % 3 if i % 11 == 0 else truth
        revise = auto != truth and i % 2 == 0
        rows.append(dict(key=key, tree=tree, fold=FOLD[tree], cutoff=week,
                         truth=truth, auto=auto, review=truth if revise else None,
                         reason="模拟复核" if revise else "",
                         **{flag: i % k == 0 for flag, k in zip(FLAGS, (7, 13, 17, 5))}))
    return sources, rows


def validate(sources, rows):
    keys = set()
    expected = set()
    for source in sources:
        week, fruit = key = source["key"]
        if (not re.fullmatch(r"week_(0[1-9]|10)", week)
                or not re.fullmatch(r"([1-9]|10)_[1-9][0-9]*", fruit)
                or key in keys):
            raise ValueError("invalid or duplicate source")
        keys.add(key)
        if source["exclusion"] == "":
            expected.add(key)
        elif not source["exclusion"].strip():
            raise ValueError("missing exclusion reason")
    if len(keys) != 2659 or len(expected) != 2656:
        raise ValueError("unexpected mock scope")
    for r in rows:
        week, fruit = key = r["key"]
        tree = int(fruit.split("_")[0])
        if (key not in expected or r["tree"] != tree or r["fold"] != FOLD[tree]
                or r["cutoff"] != int(week[-2:])
                or any(type(r[k]) is not int for k in ("tree", "fold", "cutoff"))
                or any(type(r[k]) is not bool for k in FLAGS)):
            raise ValueError("scope mismatch")
        expected.remove(key)
        stages = [r["truth"], r["auto"]]
        if r["review"] is not None:
            if not r["reason"].strip():
                raise ValueError("missing review reason")
            stages.append(r["review"])
        if any(type(s) is not int or s not in range(3) for s in stages):
            raise ValueError("invalid stage")
    if expected:
        raise ValueError("missing predictions")


def score(rows):
    matrix = [[0]*3 for _ in STAGES]
    for r in rows:
        matrix[r["truth"]][r["auto"]] += 1
    counts = list(map(sum, matrix))
    f1 = [2*matrix[i][i]/(n + sum(row[i] for row in matrix)) if n else None
          for i, n in enumerate(counts)]
    n = len(rows)
    return dict(n=n, counts=counts, confusion=matrix, f1=f1,
                macro_f1=sum(f1)/3 if all(counts) else None,
                onset_recall=matrix[1][1]/counts[1] if counts[1] else None,
                mae=sum(abs(r["truth"]-r["auto"]) for r in rows)/n if n else None)


def scratch_errors(rows):
    result = {}
    for name, healthy in [("scratch_only_fp", True), ("mixed_fn", False)]:
        subset = [r for r in rows if r["scratch"] and (r["truth"] == 0) == healthy]
        errors = sum((r["auto"] != 0) == healthy for r in subset)
        result[name] = dict(n=len(subset), errors=errors,
                            rate=errors/len(subset) if subset else None)
    return result


def chart(matrix):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 380 270">',
             '<text x="10" y="20">MOCK | truth (rows) vs auto (columns)</text>']
    for i, row in enumerate(matrix):
        parts.append(f'<text x="20" y="{95+i*65}">{i}</text>')
        parts.append(f'<text x="{90+i*105}" y="48">{i}</text>')
        for j, count in enumerate(row):
            x, y = 45+j*105, 57+i*65
            opacity = count/max(1, sum(row))
            parts.append(f'<rect x="{x}" y="{y}" width="103" height="63" '
                         f'fill="#4cbab6" fill-opacity="{opacity}"/>')
            parts.append(f'<text x="{x+35}" y="{y+38}">{count}</text>')
    return "\n".join(parts + ["</svg>"])


def export(sources, rows, directory):
    validate(sources, rows)
    directory.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.active.title = "模拟数据"
    book.active.append(["周数", "果实编号", "果实阶段"])
    for r in rows:
        final = r["auto"] if r["review"] is None else r["review"]
        book.active.append([*r["key"], STAGES[final]])
    book.save(directory / "mock-result1.xlsx")
    audit = dict(rows=rows, exclusions=[s for s in sources if s["exclusion"]],
                 errors=[r["key"] for r in rows if r["truth"] != r["auto"]])
    stats = dict(mock=True, excluded=len(audit["exclusions"]), overall=score(rows),
                 scratch=scratch_errors(rows),
                 folds={i: score([r for r in rows if r["fold"] == i]) for i in range(1, 6)},
                 trees={i: score([r for r in rows if r["tree"] == i]) for i in FOLD},
                 groups={k: score([r for r in rows if r[k]]) for k in FLAGS})
    for name, data in [("audit", audit), ("summary", stats)]:
        (directory / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    (directory / "confusion.svg").write_text(chart(stats["overall"]["confusion"]), encoding="utf8")
    return stats


if __name__ == "__main__":
    print(export(*mock(), ROOT / "local/a3-mock")["overall"])
