"""首轮原件的来源证据及冻结分工校验。原始字段保留在私有目录。"""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "protocol/labels_template.jsonl"
MEMBERS = tuple("ABCD")
LABELS = {"stage": ("健康期", "初发期", "发病期"), "scratch": ("无", "有")}
ROLES = {"primary": ("owner", "主标"), "secondary": ("co_review", "复标")}
SOURCE_FIELDS = ("source", "source_type", "kind", "record_type")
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


def viewed_keys(metadata, valid_keys):
    """按完整协议校验查看历史。保留未标注或不由本人负责的已查看键。"""
    parsed = {}
    for field in ("ai_viewed", "peer_viewed"):
        tokens = metadata.get(field, [])
        if not isinstance(tokens, list):
            raise ValueError("查看历史须为果实编号@周次的数组")
        seen = set()
        for value in tokens:
            if not isinstance(value, str) or value.count("@") != 1:
                raise ValueError("查看历史键格式错误")
            k = tuple(value.split("@"))
            if k not in valid_keys or k in seen:
                raise ValueError("查看历史含重复或协议外键")
            seen.add(k)
        parsed[field] = seen
    return parsed


def unique_fields(pairs):
    """禁止同名字段让后写入的来源或查看历史覆盖前一份。"""
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("标注含重复 JSON 字段")
    return data


def marker(value):
    """统一处理机器字段、中文标记、空格与分隔符，不修改来源原文。"""
    if not isinstance(value, str):
        raise ValueError("来源声明须为字符串")
    value = unicodedata.normalize("NFKC", value).casefold()
    return "".join(c for c in value if c.isprintable() and not c.isspace() and c not in "_-")


def declarations(data):
    return [marker(data[name]) for name in SOURCE_FIELDS if data.get(name) is not None]


def check_underived(data):
    if not isinstance(data, dict):
        raise ValueError("标注须为对象")
    if (data.get("schema") in ("b1-review-v1", "b1-final-v1", "b1-resolutions-v1")
            or data.get("adjudicated") is True):
        raise ValueError("复核与裁决文件不能作为原始判读")
    for value in declarations(data):
        if (any(word in value for word in ("合并", "裁决", "仲裁", "共识", "consensus",
                                           "merge", "adjudicat", "final"))
                or value in ("submission", "progress")):
            raise ValueError("禁止将合并版或裁决版作为原始判读")


def prediction(value):
    return (re.fullmatch(r"ai[0-9]*", value) is not None
            or any(tag in value for tag in ("aionly", "aiprediction", "ai初判", "ai预测")))


def check_original(data):
    """派生导出或 AI 单独预测绝不作为首次判读。允许声明辅助的人工作答。"""
    check_underived(data)
    if any(prediction(v) for v in declarations(data)):
        raise ValueError("禁止将 AI 预测作为首次人工判读")


def read_export(file, valid_keys=None, *, with_history=False):
    """文件级元数据保留原样，记录的来源通过成员及原件摘要回溯。"""
    raw = Path(file).read_bytes()
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_fields)
    check_original(data)
    if data.get("member") not in MEMBERS or not isinstance(data.get("rows"), list):
        raise ValueError("导出缺少有效成员或记录数组")
    metadata = {k: v for k, v in data.items() if k != "rows"}
    for flag in ("ai_seen", "peer_seen"):
        if metadata.get(flag) is not None and type(metadata[flag]) is not bool:
            raise ValueError(f"{flag} 须为布尔值或空")
    source = {"sha256": hashlib.sha256(raw).hexdigest(), "metadata": metadata}
    history = viewed_keys(metadata, protocol() if valid_keys is None else valid_keys)
    return (data["rows"], source, history) if with_history else (data["rows"], source)


def evidence(row, source, history=None):
    meta = source["metadata"]
    if history is None:
        history = viewed_keys(meta, protocol())
    info = dict(member=meta["member"], sha256=source["sha256"],
                source=meta.get("source"), source_type=meta.get("source_type"),
                review_version=meta.get("review_version"))
    # kind 保留给计算结果，原件同名声明另存，不能用计算结果证明自身。
    for name in ("kind", "record_type", "first_independent"):
        if name in meta:
            info["file_kind" if name == "kind" else name] = meta[name]
    for ref in ("ai", "peer"):
        seen, viewed = ref + "_seen", ref + "_viewed"
        info[seen] = row.get(seen)
        info[viewed] = key(row) in history[viewed] if viewed in meta else None
        if meta.get(seen) is True:
            info[seen] = True
    info["kind"] = reclassify(row, info)
    return info


def reclassify(row, info):
    """汇总复算时忽略已经计算的 kind，仅取其原始文件声明。"""
    return classify(row, dict(info, kind=info.get("file_kind")))


def classify(row, info):
    """显式独立声明才可能进入严格统计。查看历史可能晚于作答，单独保留。"""
    check_original(row)
    check_original(info)
    if not row:
        return "unknown"
    claims = declarations(row) + declarations(info)
    flags = ("ai_seen", "peer_seen", "ai_viewed", "peer_viewed")
    for obj in (info, row):
        for flag in flags:
            if obj.get(flag) is not None and type(obj[flag]) is not bool:
                raise ValueError(f"{flag} 须为布尔值或空")
    ai = (row.get("ai_seen") or info.get("ai_seen") or "[AI辅助" in str(row.get("note", ""))
          or any(s in ("aiassisted", "ai辅助", "aiandpeer") for s in claims))
    peer = (row.get("peer_seen") or info.get("peer_seen") or "[对照他人标注]" in str(row.get("note", ""))
            or any(s in ("peerreferenced", "同伴参考", "aiandpeer") for s in claims))
    if ai and peer:
        return "ai_and_peer"
    if ai or peer:
        return "ai_assisted" if ai else "peer_referenced"
    # 仅有“复标”角色、没有辅助标记或事后取回过独立初判，均不能证明当前值独立。
    if (claims and all(s in ("independentmanual", "人工独立") for s in claims)
            and not any(obj.get(flag) for obj in (info, row) for flag in flags)
            and all(obj.get("first_independent", True) is True for obj in (info, row))):
        return "independent_manual"
    return "unknown"
