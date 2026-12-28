"""B3 offline comparison and gated task-4 workbook delivery. No training."""
import argparse
import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook, load_workbook

VARIANTS = ("no_residual", "no_scratch", "full")
STAGES = ("健康期", "初发期", "发病期")
COLUMNS = ("周数", "果实编号")
DELIVERY_V2 = "b3-delivery-v2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "JSON 字段重复")
    return obj


def key(row):
    fruit, week = row["fruit_id"], row["week"]
    require(isinstance(fruit, str) and re.fullmatch(r"(10|[1-9])_[1-9]\d*", fruit, re.ASCII)
            and isinstance(week, str) and re.fullmatch(r"week_(0[1-9]|1[0-4])", week),
            "果实或周次格式错误")
    return fruit, week


def index(rows):
    table = {}
    for row in rows:
        k = key(row)
        require(k not in table, "重复果周")
        table[k] = row
    require(table, "空样本范围")
    return table


def score(pairs, has_scratch):
    """Pairs contain adjudicated truth and one variant's predictions for identical keys."""
    def ratio(n, d):
        return dict(numerator=n, denominator=d, value=n / d if d else None)

    pure = [p for y, p in pairs if y["scratch"] and y["stage"] == 0]
    mixed = [p for y, p in pairs if y["scratch"] and y["stage"] > 0]
    early = [p for y, p in pairs if y["stage"] == 1]
    out = dict(n=len(pairs), disease_fp_on_pure=ratio(sum(p["stage"] > 0 for p in pure), len(pure)),
               disease_miss_on_mixed=ratio(sum(p["stage"] == 0 for p in mixed), len(mixed)),
               early_recall=ratio(sum(p["stage"] == 1 for p in early), len(early)))
    if not has_scratch:
        return dict(out, scratch=None)
    tp = sum(y["scratch"] == p["scratch"] == 1 for y, p in pairs)
    fp = sum(y["scratch"] < p["scratch"] for y, p in pairs)
    fn = sum(y["scratch"] > p["scratch"] for y, p in pairs)
    out["scratch"] = dict(
        tp=tp, fp=fp, fn=fn, tn=len(pairs)-tp-fp-fn,
        precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
        f1=ratio(2*tp, 2*tp + fp + fn),
        miss_on_mixed=ratio(sum(p["scratch"] == 0 for p in mixed), len(mixed)),
        either_missed_on_mixed=ratio(sum(not p["scratch"] or not p["stage"] for p in mixed), len(mixed)))
    return out


def validate_folds(groups):
    require(isinstance(groups, list) and len(groups) == 5
            and all(isinstance(g, list) and len(g) == 2 for g in groups)
            and all(type(t) is int for g in groups for t in g)
            and sorted(sum(groups, [])) == list(range(1, 11)), "五折异常")


def check_evaluation_flags(record):
    """Never let an enclosing approval override an explicit restriction."""
    require(record.get("synthetic", False) is False
            and record.get("example_only", False) is False
            and record.get("status") not in ("review", "pending", "review_only", "planning_only")
            and all(record.get(field, True) is True
                    for field in ("approved", "scoring_allowed", "evaluation_allowed", "time_verified")),
            "模拟或缺少审定授权的输入禁止评分")


def check_input_week(row, week):
    if "input_max_week" in row:
        require(type(row["input_max_week"]) is int and 1 <= row["input_max_week"] <= int(week[-2:]),
                "最晚依据周无效")


def validate_keys(table, allowed, groups):
    require(table.keys() <= allowed, "协议外果周")
    for (fid, _), r in table.items():
        check_evaluation_flags(r)
        f = r["fold"]
        require(type(f) is int and 1 <= f <= len(groups) and int(fid.split("_")[0]) in groups[f-1],
                "果树与留出折不符")
        require(type(r["stage"]) is int and r["stage"] in range(3), "病害阶段未定或非法")


def compare(truth, predictions, allowed, groups):
    require(set(predictions) == set(VARIANTS), "必须提供三组消融")
    target = index(truth)
    validate_keys(target, allowed, groups)
    for r in target.values():
        require(r.get("reviewed") is True and r.get("evaluation_allowed") is True
                and type(r["scratch"]) is int and r["scratch"] in (0, 1),
                "评估真值缺失或未经审定授权")
    result = {}
    for name in VARIANTS:
        pred = index(predictions[name])
        require(pred.keys() == target.keys(), "预测与审定集合不完全相同")
        validate_keys(pred, allowed, groups)
        active = name != "no_scratch"
        for (_, week), row in pred.items():
            check_input_week(row, week)
            value = row["scratch"]
            if active:
                require(type(value) is int and value in (0, 1), "缺划痕输出或值非法")
            else:
                require(value is None, "无划痕监督组须显式以 null 标记无划痕输出")
        pairs = [(r, pred[k]) for k, r in target.items()]
        result[name] = dict(pooled=score(pairs, active), by_fold={
            str(f): score([(y, p) for y, p in pairs if y["fold"] == f], active)
            for f in range(1, len(groups)+1)})
    return result


def read_sheet(source, header, *, formal=False):
    """Check all stored rows, including those beyond the declared worksheet dimensions."""
    book = load_workbook(source, read_only=True, data_only=False)
    try:
        require(len(book.sheetnames) == len(book.worksheets) == 1
                and book.active is not None and book.active.sheet_state == "visible", "须为单一可见工作表")
        if formal:
            title = book.active.title.casefold()
            require(not any(tag in title for tag in ("模拟", "禁止交付", "mock", "synthetic")),
                    "正式交付不能使用明确标注为模拟或禁止交付的工作表")
        book.active.reset_dimensions()
        it = book.active.values
        require(next(it, None) == header, "表头或列数不符")
        result = {}
        for row in it:
            require(len(row) == len(header), "数据列数越界或缺失")
            k = key(dict(week=row[0], fruit_id=row[1]))
            require(k not in result, "工作簿果周重复")
            result[k] = row[2] if len(header) == 3 else True
        return result
    finally:
        book.close()


def scratch_table(rows, allowed):
    table = index(rows)
    require(table.keys() == allowed, "提交前需覆盖全部可读果周，缺失不能视作阴性")
    for (_, week), r in table.items():
        require(type(r.get("scratch")) is int and r["scratch"] in (0, 1), "非明确划痕结果")
        check_input_week(r, week)
    return table


def scratch_sha256(table):
    """Digest a checked full table, including explicit negatives. Sort both keys as strings."""
    rows = sorted([w, f, r["scratch"]] for (f, w), r in table.items())
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def check_delivery_flags(record):
    """Legacy decisions can omit flags. Explicit restrictions always take precedence."""
    require(record.get("synthetic", False) is False
            and record.get("example_only", False) is False
            and record.get("status") not in ("review", "pending", "review_only", "planning_only")
            and all(record.get(k, True) is True
                    for k in ("approved", "reviewed", "delivery_allowed", "time_verified")),
            "交付件包含未核准、未复核、模拟或禁止交付的记录")


def b2_table(records, allowed):
    require(isinstance(records, list) and all(isinstance(r, dict) for r in records),
            "B2 上游文件须为逐果周数组")
    table = scratch_table(records, allowed)
    for row in table.values():
        check_delivery_flags(row)
        require(row.get("status") == "ready" and row.get("delivery_allowed") is True
                and row.get("time_verified") is True and row.get("synthetic") is False
                and "input_max_week" in row, "B2 缺少正式状态、交付许可或时序依据")
    return table


def delivery_table(data, allowed, issues_pin):
    """Bind the exact three UTF-8 sources again at both publication and readback."""
    if data.get("schema") != DELIVERY_V2:
        require(not {"sources", "a3_check_sha256", "a3_receipt_sha256"}.intersection(data)
                and "rows" in data, "交付版本与来源不符")
        return scratch_table(data["rows"], allowed)
    sources = data.get("sources")
    require(isinstance(sources, dict) and set(sources) == {"b2", "a3_receipt", "a3_check"}
            and "rows" not in data and not data.get("recovered")
            and data.get("issues_sha256") == issues_pin, "交付来源或协议不完整")

    def source(name):
        text = sources[name]
        require(isinstance(text, str) and hashlib.sha256(text.encode()).hexdigest() == data.get(name+"_sha256"),
                f"{name} 交付来源摘要不符")
        return json.loads(text, object_pairs_hook=unique)

    table = b2_table(source("b2"), allowed)
    receipt, proof = source("a3_receipt"), source("a3_check")
    require(isinstance(receipt, dict) and isinstance(proof, dict), "A3 回执格式错误")
    check_delivery_flags(receipt)
    check_delivery_flags(proof)
    require(type(receipt.get("rows")) is int and type(proof.get("coverage")) is int
            and receipt["rows"] == proof["coverage"] == len(table)
            and type(receipt.get("corrections")) is int and 0 <= receipt["corrections"] <= len(table)
            and all(isinstance(receipt.get(k), str) and re.fullmatch("[0-9a-f]{64}", receipt[k]) for k in
                    ("a2_sha256", "decisions_sha256", "approval_sha256"))
            and receipt.get("sha256") == data["result1_sha256"]
            and receipt.get("b2_sha256") == proof.get("b2_sha256") == data["b2_sha256"]
            and proof.get("protocol_sha256") == data["protocol_sha256"]
            and proof.get("issues_sha256") == issues_pin
            and proof.get("a3_scratch_sha256") == data.get("a3_scratch_sha256") == scratch_sha256(table)
            and json.dumps(receipt, sort_keys=True) == json.dumps(proof.get("receipt"), sort_keys=True),
            "A3 导出回执、逐键核对、划痕原件或成表不一致")
    return table


def scratch_receipt(data, table):
    """Task 1's three columns alone do not encode the A3 scratch decisions."""
    if data.get("approved") is True:
        for record in (data, *table.values(), *data.get("recovered", [])):
            check_delivery_flags(record)
    pin = scratch_sha256(table)
    supplied = "a3_scratch_sha256" in data
    if supplied:
        require(data["a3_scratch_sha256"] == pin, "任务一与任务四划痕逐键摘要不符")
    return dict(scratch_sha256=pin, a3_scratch_checked=supplied)


def build_workbook(rows, allowed, stage_file=None, *, formal=False):
    table = scratch_table(rows, allowed)
    return _workbook(table, stage_file, formal)


def _workbook(table, stage_file, formal):
    positives = {k for k, r in table.items() if r["scratch"]}
    mixed = None
    if stage_file is not None:
        stages = read_sheet(stage_file, COLUMNS + ("果实阶段",), formal=formal)
        require(stages.keys() == table.keys() and all(s in STAGES for s in stages.values()),
                "任务一范围或阶段错误")
        mixed = sum(stages[k] != STAGES[0] for k in positives)
    book = Workbook()
    ws = book.active
    ws.title = "result4"
    ws.append(COLUMNS)
    for fruit, week in sorted(positives, key=lambda k: (k[1], *map(int, k[0].split("_")))):
        ws.append((week, fruit))
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 16
    stream = BytesIO()
    book.save(stream)
    stream.seek(0)
    check = load_workbook(stream, read_only=True, data_only=False)
    try:
        output = list(check.active.values)
        require(output[0] == COLUMNS and len(output) == len(positives)+1
                and {(f, w) for w, f in output[1:]} == positives, "工作簿回读异常")
    finally:
        check.close()
    return stream.getvalue(), dict(covered=len(table), positive=len(positives), mixed_with_a3=mixed)


def _publish(out, content):
    """Publish exactly the verified bytes, without replacing a prior result or leaving a partial one."""
    require(not out.is_symlink() and out.resolve() == out.parent.resolve() / out.name, "交付目录异常")
    out.mkdir(mode=0o700, exist_ok=True)
    target = out / "result4.xlsx"
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / target.name
        stage.write_bytes(content)
        require(stage.read_bytes() == content, "任务四落盘回读异常")
        if os.name == "nt":
            stage.rename(target)  # Refuses replacement on Windows.
        else:
            target.hardlink_to(stage)


def run(root, document, pin, *, deliver=False, stage_file=None):
    protocol = root / "protocol"
    raw = document.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "输入版本不符")
    data = json.loads(raw, object_pairs_hook=unique)
    schemas = ("b3-v1", DELIVERY_V2) if deliver else ("b3-v1",)
    require(data.get("schema") in schemas and data.get("approved") is True
            and data.get("synthetic") is False, "仅限经核准的正式输入")
    require(data["purpose"] == ("delivery" if deliver else "evaluation"), "用途不符")
    payload = (protocol / "labels_template.jsonl").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == data.get("protocol_sha256"), "协议摘要不符")
    allowed = set(index(json.loads(line, object_pairs_hook=unique) for line in payload.splitlines()))
    require(len(allowed) == 2656, "冻结协议应含 2656 个唯一可读果周")
    if not deliver:
        require(stage_file is None, "评估不读取交付表")
        check_evaluation_flags(data)
        group_bytes = (protocol / "folds.json").read_bytes()
        require(hashlib.sha256(group_bytes).hexdigest() == data["folds_sha256"], "分折摘要不符")
        groups = json.loads(group_bytes)
        validate_folds(groups)
        return compare(data["truth"], data["predictions"], allowed, groups)
    require(stage_file is not None, "交付须提供 A 的任务一原表交叉核对")
    recovered = data.get("recovered", [])
    require(isinstance(recovered, list), "恢复清单必须为数组")
    if recovered:
        issues = (protocol / "issues.jsonl").read_bytes()
        require(hashlib.sha256(issues).hexdigest() == data["issues_sha256"], "异常记录版本不符")
        failures = {key(r) for r in (json.loads(line, object_pairs_hook=unique)
                    for line in issues.splitlines()) if r["issue"].startswith("解码失败")}
        extra = set(index(recovered))
        require(extra.isdisjoint(allowed) and extra <= failures, "恢复范围含非解码失败键")
        allowed.update(extra)
    stage_raw = stage_file.read_bytes()
    require(hashlib.sha256(stage_raw).hexdigest() == data.get("result1_sha256"), "任务一版本不符")
    issues_pin = (hashlib.sha256((protocol / "issues.jsonl").read_bytes()).hexdigest()
                  if data["schema"] == DELIVERY_V2 else None)
    table = delivery_table(data, allowed, issues_pin)
    receipt = scratch_receipt(data, table)
    result, info = _workbook(table, BytesIO(stage_raw), True)
    _publish(root / "final", result)
    return dict(info, **receipt, sha256=hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--deliver", action="store_true")
    parser.add_argument("--result1", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(Path(__file__).resolve().parents[2], args.input, args.sha256,
                         deliver=args.deliver, stage_file=args.result1), indent=2, allow_nan=False))
