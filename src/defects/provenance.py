"""首轮原件的来源证据及冻结分工校验。原始字段保留在私有目录。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "protocol/labels_template.jsonl"
MEMBERS = tuple("ABCD")
LABELS = {"stage": ("健康期", "初发期", "发病期"), "scratch": ("无", "有")}
ROLES = {"primary": ("owner", "主标"), "secondary": ("co_review", "复标")}
KINDS = ("independent_manual", "ai_assisted", "peer_referenced", "ai_and_peer", "unknown")


def key(row):
    if not isinstance(row, dict) or not all(isinstance(row.get(f), str) and row[f]
                                            for f in ("fruit_id", "week")):
        raise ValueError("记录缺少果实编号或周次")
    return row["fruit_id"], row["week"]


def protocol(plan=None):
    """按原始联合主键建索引。禁止同一键后出现的分工覆盖先前记录。"""
    if plan is None:
        plan = [json.loads(line) for line in TEMPLATE.read_text(encoding="utf-8-sig").splitlines()]
    lookup = {}
    for item in plan:
        k = key(item)
        owner, reviewer = item.get("owner"), item.get("co_review")
        if (k in lookup or owner not in MEMBERS or "co_review" not in item
                or reviewer not in (*MEMBERS, None) or owner == reviewer):
            raise ValueError("标注协议含重复主键或无效分工")
        lookup[k] = (owner, reviewer)
    return lookup


def check_record(row, member, role):
    if row.get("role") != role or row.get("member", member) != member:
        raise ValueError("标注人或角色与冻结分工不符")
    for field, labels in LABELS.items():
        if row.get(field) not in (*labels, "待复核", None):
            raise ValueError(f"{field} 标签无效")


def check_original(data):
    """派生导出绝不作为首次判读。兼容早期中文 source 和新版机器字段。"""
    if not isinstance(data, dict):
        raise ValueError("标注须为对象")
    if data.get("schema") == "b1-review-v1" or data.get("adjudicated") is True:
        raise ValueError("复核与裁决文件不能作为原始判读")
    for name in ("source", "source_type", "kind", "record_type"):
        value = str(data.get(name, "")).strip().lower().replace("-", "_")
        if (any(word in value for word in ("合并", "裁决", "仲裁", "consensus", "merged",
                                          "adjudicat", "final", "ai_only", "ai_prediction", "ai 初判"))
                or value in ("ai", "ai_1", "ai_2", "submission", "progress")):
            raise ValueError("禁止将 AI 预测、合并版或裁决版作为首次判读")


def read_export(file):
    """文件级元数据保留原样，记录的来源通过成员及原件摘要回溯。"""
    raw = Path(file).read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    check_original(data)
    if data.get("member") not in MEMBERS or not isinstance(data.get("rows"), list):
        raise ValueError("导出缺少有效成员或记录数组")
    metadata = {k: v for k, v in data.items() if k != "rows"}
    for flag in ("ai_seen", "peer_seen"):
        if metadata.get(flag) is not None and type(metadata[flag]) is not bool:
            raise ValueError(f"{flag} 须为布尔值或空")
    for field in ("ai_viewed", "peer_viewed"):
        if field in metadata:
            values = metadata[field]
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError("查看历史须为果实编号@周次的数组")
    return data["rows"], {"sha256": hashlib.sha256(raw).hexdigest(), "metadata": metadata}


def evidence(row, source):
    meta = source["metadata"]
    token = "@".join(key(row))
    info = dict(member=meta["member"], sha256=source["sha256"],
                source=meta.get("source"), source_type=meta.get("source_type"),
                review_version=meta.get("review_version"))
    for ref in ("ai", "peer"):
        seen, viewed = ref + "_seen", ref + "_viewed"
        info[seen] = row.get(seen)
        info[viewed] = token in meta[viewed] if viewed in meta else None
        if meta.get(seen) is True:
            info[seen] = True
    info["kind"] = classify(row, info)
    return info


def classify(row, info):
    """显式独立声明才可能进入严格统计。查看历史可能晚于作答，单独保留。"""
    check_original(row)
    check_original(info)
    if not row:
        return "unknown"
    declarations = [obj.get(name) for obj in (info, row) for name in ("source", "source_type")
                    if obj.get(name) is not None]
    flags = ("ai_seen", "peer_seen", "ai_viewed", "peer_viewed")
    for obj in (info, row):
        for flag in flags:
            if obj.get(flag) is not None and type(obj[flag]) is not bool:
                raise ValueError(f"{flag} 须为布尔值或空")
    ai = (row.get("ai_seen") or info.get("ai_seen") or "[AI辅助" in str(row.get("note", ""))
          or any(s in ("ai_assisted", "AI辅助", "ai_and_peer") for s in declarations))
    peer = (row.get("peer_seen") or info.get("peer_seen") or "[对照他人标注]" in str(row.get("note", ""))
            or any(s in ("peer_referenced", "同伴参考", "ai_and_peer") for s in declarations))
    if ai and peer:
        return "ai_and_peer"
    if ai or peer:
        return "ai_assisted" if ai else "peer_referenced"
    # 仅有“复标”角色、没有辅助标记或事后取回过独立初判，均不能证明当前值独立。
    if (declarations and all(s in ("independent_manual", "人工独立") for s in declarations)
            and not any(obj.get(flag) for obj in (info, row) for flag in flags)
            and row.get("first_independent", True) is True):
        return "independent_manual"
    return "unknown"
