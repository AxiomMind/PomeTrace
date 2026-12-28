"""B3 checks and private pending handoff. No training, workbook generation, or approvals."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import re

if __package__:
    from . import b3
else:
    import b3

ROOT = Path(__file__).resolve().parents[2]
check = b3.require
SEEDS = (17, 29, 43)
FLAGS = {"no_residual": (False, True), "no_scratch": (True, False), "full": (True, True)}
FILES = ("labels_template.jsonl", "folds.json", "issues.jsonl")
CONTROL = ("training_keys_sha256", "a2_sha256", "common_config_sha256")
KEYS = ("fruit_id", "week", "fold", "stage", "scratch")


def digest(data):
    return sha256(data).hexdigest()


def reject_number(s):
    raise ValueError(f"非法数字 {s}")


def read_json(raw):
    return json.loads(raw, object_pairs_hook=b3.unique, parse_constant=reject_number)


def checked(raw, pin):
    check(digest(raw) == pin, "原始字节摘要不符")
    return read_json(raw)


def rows_sha(rows):
    """Canonical per-fold predictions or full truth, invariant to input order."""
    data = [[r[k] for k in KEYS] for r in sorted(rows, key=b3.key)]
    return digest(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def protocol(root=ROOT):
    directory = root / "protocol"
    data = {f: (directory / f).read_bytes() for f in FILES}
    groups = read_json(data["folds.json"])
    b3.validate_folds(groups)
    keys = set(b3.index(read_json(line) for line in data[FILES[0]].splitlines()))
    issues = [read_json(line) for line in data["issues.jsonl"].splitlines()]
    damaged = [b3.key(r) for r in issues if r["issue"].startswith("解码失败")]
    check(len(keys) == 2656 and len(damaged) == len(set(damaged)) == 3
          and keys.isdisjoint(damaged), "可读范围或解码失败范围与本轮冻结不符")
    return keys, groups, set(damaged), {k: digest(v) for k, v in data.items()}


def approved(d, schema, purpose):
    check(d.get("schema") == schema and d.get("purpose") == purpose
          and d.get("approved") is True and d.get("synthetic") is False, "未核准、模拟或用途错误")
    if purpose == "evaluation":
        b3.check_evaluation_flags(d)


def seed_plan(seeds):
    """Only the pinned manifest may select one seed. Missing files never select it."""
    check(isinstance(seeds, (tuple, list)) and len(seeds) in (1, len(SEEDS))
          and all(type(s) is int and s in SEEDS for s in seeds)
          and len(set(seeds)) == len(seeds), "须明确指定一个有效模型种子或完整三种子")
    return tuple(seeds)


def validate_cards(cards, docs, groups, *, seeds=SEEDS):
    """Require every declared seed to cover all five folds and three variants."""
    todo = set(product(seed_plan(seeds), range(1, 6), FLAGS))
    check(isinstance(cards, list) and len(cards) == len(todo), f"需要 {len(todo)} 条运行记录")
    bases, residuals = {}, {}
    for row in cards:
        b3.check_evaluation_flags(row)
        seed, f, v = row["seed"], row["fold"], row["variant"]
        check(type(seed) is type(f) is int and isinstance(v, str)
              and (seed, f, v) in todo, "重复或非法种子、折、对照")
        todo.remove((seed, f, v))
        check(row["residual"] is FLAGS[v][0] and row["scratch_supervision"] is FLAGS[v][1],
              "消融开关与组名不符")
        check(row["threshold_source"] == "inner_train"
              and type(row["last_fit_week"]) is int and 1 <= row["last_fit_week"] <= 10,
              "须在训练折内部定阈值，建模周不得超过第十周")
        trees = row["training_trees"]
        check(isinstance(trees, list) and trees and all(type(t) is int for t in trees)
              and len(trees) == len(set(trees))
              and set(trees) <= set(range(1, 11)) - set(groups[f-1]), "训练树为空、越界、重复或含留出树")
        for name in CONTROL + (("b2_sha256",) if row["residual"] else ()):
            check(isinstance(row[name], str) and re.fullmatch(r"[a-f0-9]{64}", row[name]),
                  "上游摘要格式错误")
        base = (sorted(trees), row["last_fit_week"], *(row[k] for k in CONTROL))
        check(bases.setdefault(f, base) == base, "同折各组或各种子的训练键、配置或 A2 版本不同")
        if row["residual"]:
            # The approved normal bank is sampled once per fold, not per model seed.
            check(residuals.setdefault(f, row["b2_sha256"]) == row["b2_sha256"],
                  "同折跨组或跨模型种子使用了不同残差")
            if "bank_seed" in row:
                check(type(row["bank_seed"]) is int and row["bank_seed"] == 29, "正常库种子须为 29")
        else:
            check(row["b2_sha256"] is None, "去残差组仍绑定残差")
        rows = [r for r in docs[seed]["predictions"][v] if r["fold"] == f]
        check(rows, f"五折消融不能有空折，种子 {seed} 第 {f} 折 {v} 缺预测")
        check(rows_sha(rows) == row["predictions_sha256"], "折内预测与运行记录不匹配")


def stage_stats(pairs):
    labels = []
    for s in range(3):
        n = sum(y["stage"] == s for y, _ in pairs)
        pred = sum(p["stage"] == s for _, p in pairs)
        tp = sum(y["stage"] == p["stage"] == s for y, p in pairs)
        labels.append(dict(support=n, predicted=pred, tp=tp, f1=2*tp/(n+pred) if n else None))
    return dict(classes=labels, macro_f1=(sum(c["f1"] for c in labels) / 3
                                        if all(c["support"] for c in labels) else None),
                mae=sum(abs(y["stage"]-p["stage"]) for y, p in pairs) / len(pairs) if pairs else None)


def metric_values(metrics):
    scratch = metrics["scratch"]
    return dict(macro_f1=metrics["macro_f1"], mae=metrics["mae"],
                **{f"scratch_{k}": scratch[k]["value"] if scratch else None
                   for k in ("precision", "recall", "f1", "miss_on_mixed")},
                either_missed_on_mixed=scratch["either_missed_on_mixed"]["value"] if scratch else None,
                **{x: metrics[x]["value"] for x in
                   ("disease_fp_on_pure", "disease_miss_on_mixed", "early_recall")})


def differences(full, baseline):
    a, b = metric_values(full), metric_values(baseline)
    return {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in a}


def score_seed(doc, allowed, groups):
    result = b3.compare(doc["truth"], doc["predictions"], allowed, groups)
    truth = b3.index(doc["truth"])
    views = {"pooled": list(truth)}
    for f, trees in enumerate(groups, 1):
        views[f"fold_{f}"] = [k for k in truth if truth[k]["fold"] == f]
        for t in trees:
            views[f"tree_{t}"] = [k for k in truth if k[0].startswith(f"{t}_")]
    preds = {v: b3.index(doc["predictions"][v]) for v in FLAGS}
    out = {}
    for name, keys in views.items():
        metrics = {}
        for v in FLAGS:
            pairs = [(truth[k], preds[v][k]) for k in keys]
            if name == "pooled":
                score = result[v]["pooled"]
            elif name.startswith("fold_"):
                score = result[v]["by_fold"][name[5:]]
            else:
                score = b3.score(pairs, v != "no_scratch")
            metrics[v] = {**score, **stage_stats(pairs)}
        delta = {v: differences(metrics["full"], metrics[v]) for v in FLAGS if v != "full"}
        out[name] = dict(metrics=metrics, full_minus=delta)
    return out


def bundle(rows, docs, truth_pin, scope, *, seeds=SEEDS):
    allowed, groups, _, pins = scope
    seeds = seed_plan(seeds)
    check(set(docs) == set(seeds), "种子文件与声明不符")
    for seed, d in docs.items():
        b3.check_evaluation_flags(d)
        check(type(d["seed"]) is int and d["seed"] == seed, "种子文件错配")
        check(d["protocol_sha256"] == pins[FILES[0]] and d["folds_sha256"] == pins[FILES[1]],
              "协议或划分版本不匹配")
        check(rows_sha(d["truth"]) == truth_pin, "审定真值或评分子集不匹配")
    validate_cards(rows, docs, groups, seeds=seeds)
    return {s: score_seed(docs[s], allowed, groups) for s in seeds}


def paired_summary(by_seed):
    """Summarize validated seed panels, never counting a fruit-week three times."""
    check(set(by_seed) == set(SEEDS), "种子不全")

    def summarize(rows):
        out = {}
        for name in rows[0]:
            values = [r[name] for r in rows if r[name] is not None]
            complete = len(values) == len(SEEDS)
            out[name] = dict(defined_seeds=len(values),
                             mean=sum(values) / len(SEEDS) if complete else None,
                             minimum=min(values) if complete else None,
                             maximum=max(values) if complete else None)
        return out

    views = {}
    for view in by_seed[SEEDS[0]]:
        panels = [by_seed[s][view] for s in SEEDS]
        counts = {p["metrics"][v]["n"] for p in panels for v in FLAGS}
        check(len(counts) == 1, "各组或种子样本量不一致")
        metrics = {v: summarize([metric_values(p["metrics"][v]) for p in panels]) for v in FLAGS}
        delta = {v: summarize([p["full_minus"][v] for p in panels]) for v in FLAGS if v != "full"}
        views[view] = dict(n=counts.pop(), metrics=metrics, full_minus=delta)
    return views


def evaluate(path, pin, scope):
    manifest = checked(path.read_bytes(), pin)
    approved(manifest, "b3-paired-v1", "evaluation")
    seeds = seed_plan(manifest.get("seeds", SEEDS))
    files = manifest["inputs_sha256"]
    check(isinstance(files, dict) and set(files) == {str(s) for s in seeds}, "种子文件与声明不符")
    docs = {}
    for s in seeds:
        raw = path.with_name(f"evaluation-{s}.json").read_bytes()
        docs[s] = checked(raw, files[str(s)])
        approved(docs[s], "b3-v1", "evaluation")
    return bundle(manifest["runs"], docs, manifest["truth_sha256"], scope, seeds=seeds)


def sheet(raw, header, *, formal=False):
    return b3.read_sheet(BytesIO(raw), header, formal=formal)


def b2_scratch(source, pin, scope):
    """Read A3's independently pinned B2 input, before any stage decision or workbook."""
    return b3.b2_table(checked(source.read_bytes(), pin), scope[0])


def a3_scratch(manifest, pin, source, scope, *, b2=None, result1=None):
    """Run on A's side after approval. Never return row data or replace A3's release checks."""
    allowed, _, _, pins = scope
    grant = checked(manifest.read_bytes(), pin)
    approved(grant, "a3-delivery-v1", "task1_delivery")
    b3.check_delivery_flags(grant)
    check(all(grant[name] == pins[name] for name in (FILES[0], FILES[2])), "A3 协议版本不符")
    for k in ("a2_sha256", "b2_sha256"):
        check(isinstance(grant.get(k), str) and re.fullmatch("[0-9a-f]{64}", grant[k]),
              "A3 缺少上游版本")
    table = b3.scratch_table(checked(source.read_bytes(), grant["decisions_sha256"]), allowed)
    for row in table.values():
        b3.check_delivery_flags(row)
    check(all(r.get("approved") is True and r.get("synthetic") is False
              and "input_max_week" in r for r in table.values()), "A3 决策未核准或缺少最晚依据周")
    result = dict(coverage=len(table), a3_scratch_sha256=b3.scratch_sha256(table))
    if b2 is not None:
        upstream = b2_scratch(b2, grant["b2_sha256"], scope)
        check(all(row["scratch"] == upstream[k]["scratch"]
                  and row["input_max_week"] >= upstream[k]["input_max_week"]
                  for k, row in table.items()), "A3 与 B2 的划痕或最晚依据周不一致")
        result["b2_sha256"] = grant["b2_sha256"]
    if result1 is not None:
        check(b2 is not None, "核对成表时须传入 A3 使用的 B2 原件")
        raw = result1.read_bytes()
        stages = sheet(raw, (*b3.COLUMNS, "果实阶段"), formal=True)
        check(stages.keys() == allowed, "任务一范围错误")
        corrections = 0
        for k, row in table.items():
            auto, review = row.get("auto"), row.get("review")
            check(type(auto) is int and auto in range(3) and "review" in row
                  and (review is None or (type(review) is int and review in range(3)
                       and isinstance(row.get("reason"), str) and row["reason"].strip())),
                  "A3 分期或修订依据无效")
            check(stages[k] == b3.STAGES[auto if review is None else review], "任务一与审定阶段不符")
            corrections += int(review is not None and auto != review)
        receipt = dict(rows=len(table), sha256=digest(raw), decisions_sha256=grant["decisions_sha256"],
                       a2_sha256=grant["a2_sha256"], b2_sha256=grant["b2_sha256"],
                       approval_sha256=pin, corrections=corrections)
        result.update(protocol_sha256=pins[FILES[0]], issues_sha256=pins[FILES[2]], receipt=receipt)
    return result


def prepare_delivery(b2, receipt, proof, result1, out, scope):
    """Retain original bytes so an independent reviewer can approve the exact payload."""
    allowed, _, _, pins = scope
    raw = result1.read_bytes()
    stages = sheet(raw, (*b3.COLUMNS, "果实阶段"), formal=True)
    check(stages.keys() == allowed and all(s in b3.STAGES for s in stages.values()), "任务一范围或阶段错误")
    data = dict(schema=b3.DELIVERY_V2, purpose="delivery", approved=False, synthetic=False,
                protocol_sha256=pins[FILES[0]], issues_sha256=pins[FILES[2]],
                result1_sha256=digest(raw), sources={})
    for name, (path, pin) in (("b2", b2), ("a3_receipt", receipt), ("a3_check", proof)):
        payload = Path(path).read_bytes()
        check(digest(payload) == pin, f"{name} 独立摘要不符")
        data["sources"][name] = payload.decode("utf-8")
        data[name+"_sha256"] = pin
    report = read_json(data["sources"]["a3_check"])
    check(isinstance(report, dict), "A3 核对结果无效")
    data["a3_scratch_sha256"] = report.get("a3_scratch_sha256")
    table = b3.delivery_table(data, allowed, pins[FILES[2]])
    check(out.suffix == ".json" and not out.is_symlink(), "须指定独立 JSON 文件")
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with open(out, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(encoded)
    return dict(approved=False, coverage=len(table), sha256=digest(encoded))


def crosscheck(data, scope, a_raw, b_raw):
    allowed, _, damaged, pins = scope
    check(data.get("protocol_sha256") == pins[FILES[0]] and digest(a_raw) == data.get("result1_sha256"),
          "A 表或交付协议版本不符")
    recovered = data.get("recovered", [])
    check(isinstance(recovered, list), "恢复项必须为数组")
    if recovered:
        extra = set(b3.index(recovered))
        check(extra <= damaged and data["issues_sha256"] == pins[FILES[2]], "恢复项或来源错误")
        allowed = allowed | extra
    formal = data.get("approved") is True
    a = sheet(a_raw, (*b3.COLUMNS, "果实阶段"), formal=formal)
    b = sheet(b_raw, b3.COLUMNS, formal=formal)
    target = b3.delivery_table(data, allowed, pins[FILES[2]])
    receipt = b3.scratch_receipt(data, target)
    check(set(a) == allowed and all(s in b3.STAGES for s in a.values()),
          "任务一或划痕源记录未完全覆盖，或有未决阶段")
    positive = {k for k, r in target.items() if r["scratch"]}
    check(set(b) == positive, "任务四与核准阳性不一致，需核对混合病例、漏项及误增")
    counts = {}
    for stage in b3.STAGES:
        keys = {k for k, s in a.items() if s == stage}
        counts[stage] = dict(positive=len(keys & positive), negative=len(keys - positive))
    pure = counts[b3.STAGES[0]]["positive"]
    return dict(coverage=len(a), positive=len(b), mixed=len(b)-pure, pure=pure, by_stage=counts,
                recovered=len(recovered), result1_sha256=digest(a_raw), result4_sha256=digest(b_raw),
                **receipt)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    upstream = modes.add_parser("b2-scratch", help="核对交给 A3 的 B2 全范围划痕文件")
    upstream.add_argument("source", type=Path)
    upstream.add_argument("sha256")
    modes.add_parser("status")
    a3 = modes.add_parser("a3-scratch", help="A 端从核准的任务一决策计算完整划痕清单摘要")
    a3.add_argument("approval", type=Path)
    a3.add_argument("sha256")
    a3.add_argument("decisions", type=Path)
    a3.add_argument("--b2", type=Path, help="与 A3 许可所绑定的 B2 文件逐键对照")
    a3.add_argument("--result1", type=Path, help="逐键核对实际任务一表，供准备交付清单")
    draft = modes.add_parser("prepare-delivery", help="生成待审清单，不签发或写入工作簿")
    for name in ("b2", "receipt", "check"):
        draft.add_argument("--"+name, nargs=2, metavar=("PATH", "SHA256"), required=True)
    draft.add_argument("--result1", type=Path, required=True)
    draft.add_argument("--out", type=Path, required=True)
    for purpose in ("evaluation", "delivery"):
        sub = modes.add_parser(purpose)
        sub.add_argument("input", type=Path)
        sub.add_argument("sha256")
        if purpose == "delivery":
            sub.add_argument("result1", type=Path)
            sub.add_argument("result4", type=Path)
        else:
            sub.add_argument("--summary", action="store_true", help="保留明细，另报单种子总体或三种子配对汇总")
    args = cli.parse_args()
    scope = protocol()
    if args.mode == "status":
        keys, groups, damaged, pins = scope
        return dict(mode="protocol-only", keys=len(keys), fruits=len({f for f, _ in keys}),
                    folds=[sum(int(f.split("_")[0]) in g for f, _ in keys) for g in groups],
                    decode_failures=len(damaged), sha256=pins)
    if args.mode == "b2-scratch":
        table = b2_scratch(args.source, args.sha256, scope)
        return dict(coverage=len(table), b2_sha256=args.sha256, scratch_sha256=b3.scratch_sha256(table))
    if args.mode == "a3-scratch":
        return a3_scratch(args.approval, args.sha256, args.decisions, scope, b2=args.b2, result1=args.result1)
    if args.mode == "prepare-delivery":
        return prepare_delivery(args.b2, args.receipt, args.check, args.result1, args.out, scope)
    if args.mode == "evaluation":
        scores = evaluate(args.input, args.sha256, scope)
        if not args.summary:
            return scores
        if len(scores) == 1:
            seed, panels = next(iter(scores.items()))
            pooled = panels["pooled"]
            summary = dict(mode="single_seed", seed=seed, n=pooled["metrics"]["full"]["n"],
                           metrics={v: metric_values(m) for v, m in pooled["metrics"].items()},
                           full_minus=pooled["full_minus"])
        else:
            summary = paired_summary(scores)
        return dict(by_seed=scores, summary=summary)
    d = checked(args.input.read_bytes(), args.sha256)
    approved(d, b3.DELIVERY_V2 if d.get("schema") == b3.DELIVERY_V2 else "b3-v1", "delivery")
    return crosscheck(d, scope, args.result1.read_bytes(), args.result4.read_bytes())


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2, allow_nan=False))
