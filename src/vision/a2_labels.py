"""审定标签到 fit_fold 的适配层。只接受外部核准版本，不修改 B1 原件。"""
import hashlib
import json
import re
from pathlib import Path

from .a2_allowlist import _unique
from .a2_plan import _tree, _week
from .a2_train import check_rows, fit_fold

STAGES = {"健康期": 0, "初发期": 1, "发病期": 2, "待复核": -1, None: -1}


def _context(row, scope, *, required=False):
    for name in ("fold", "cutoff"):
        if required or name in row:
            value = row.get(name)
            if type(value) is not int or value != getattr(scope, name):
                raise ValueError("折号或截止周与核准范围冲突")


def prepare(path, expected_sha256, scope, entries, *, evaluation_keys=()):
    """按明确允许的果周联结。未判阶段保留 -1，划痕不能替代阶段。"""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("标签摘要不符")
    doc = json.loads(raw, object_pairs_hook=_unique)
    _context(doc, scope, required=True)
    if (doc.get("schema") != "b1-final-v1" or doc.get("source") != "final_adjudication"
            or doc.get("purpose") != "supervised_training" or doc.get("role") != "train"
            or doc.get("scoring_allowed") is not False or doc.get("scope_sha256") != scope.digest
            or doc.get("synthetic", False) is not False
            or not re.fullmatch(r"train-[A-Za-z0-9._-]+", doc.get("version") or "")
            or not re.fullmatch(r"[0-9a-f]{64}", doc.get("source_sha256") or "")
            or doc.get("training_allowed") is not True or not isinstance(doc.get("rows"), list)):
        raise ValueError("需要 B 明确授权的审定标签版本")
    labels = {}
    for row in doc["rows"]:
        _context(row, scope)
        key = row["fruit_id"], row["week"]
        _tree(key[0])
        _week(key[1])
        source = row.get("source")
        fields = row.get("joint_fields")
        if (key in labels or key not in scope.permitted or row.get("role") != "train"
                or row.get("training_allowed") is not True or row["stage"] not in STAGES
                or row.get("scoring_allowed", False) is not False
                or row.get("evaluation_allowed", False) is not False
                or row.get("is_pilot", False) is not False
                or not isinstance(fields, list) or not all(f in ("stage", "scratch") for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError("重复、非审定、未授权或非法阶段记录")
        status = row.get("review_status")
        if not ((source == "single_primary" and not fields and status == "unflagged_primary")
                or (source == "original_agreement" and not fields and status == "original_agreement")
                or (source == "final_adjudication" and fields
                    and status in ("retained", "revised", "resolved_pending"))):
            raise ValueError("来源、复核状态与共同核定范围不符")
        labels[key] = dict(stage=STAGES[row["stage"]], source=source, review_status=status,
                           joint_fields=fields, label_version=doc["version"],
                           source_sha256=doc["source_sha256"])
    evaluation_keys = list(evaluation_keys)
    evaluation = frozenset(evaluation_keys)
    if len(evaluation) != len(evaluation_keys):
        raise ValueError("重复评估键")
    if {f for f, _ in evaluation} & {f for f, _ in scope.permitted}:
        raise ValueError("训练与评估果实重叠")
    rows, seen = [], set()
    for e in entries:
        _context(e, scope)
        key = e["fruit_id"], e["week"]
        role = e["role"]
        allowed = {"train": scope.permitted, "eval": evaluation}
        if (key not in allowed.get(role, ()) or key in seen or e["status"] != "ready"
                or e["is_pilot"] is not False or _week(key[1]) > scope.cutoff):
            raise ValueError("重复、未许可、试标、未就绪或未来帧")
        seen.add(key)
        if role == "train" and e.get("training_allowed") is not True:
            raise ValueError("特征行没有训练用途许可")
        if role == "eval" and (e.get("training_allowed") is not False
                               or e.get("evaluation_allowed") is not True
                               or e.get("normal_bank_allowed") is not False):
            raise ValueError("留出历史用途冲突")
        rows.append(dict(fruit_id=key[0], week=key[1], fold=scope.fold, cutoff=scope.cutoff,
                         role=role, is_pilot=False, **labels.get(key, {"stage": -1})))
    if not labels.keys() <= seen or not evaluation <= seen:
        raise ValueError("标签或留出范围与特征不符")
    if not any(r["role"] == "train" and r["stage"] >= 0 for r in rows):
        raise ValueError("没有可训练的审定帧")
    return rows


def fit_reviewed(path, expected_sha256, scope, store, groups, *, evaluation_keys,
                 evaluation_entries, read_evaluation, method, seed, device="cpu", epochs=1,
                 evaluation_index=None, evaluation_sha256=None):
    """显式调用才拟合。留出树需另行审批，评估读取器只接收键和上下文。"""
    from .a2_bridge import feature_reader

    if (getattr(store, "training_allowed", False) is not True
            or getattr(store, "index_verified", False) is not True):
        raise ValueError("训练须使用明确授权且已独立核对摘要的缓存")
    if (tuple(map(tuple, groups)) != store.groups
            or any(type(t) is not int for pair in groups for t in pair)):
        raise ValueError("外部树折与缓存协议不一致")
    groups = store.groups
    scope.check_config(store.fold, store.cutoff, store.config["groups_sha256"], store.config)
    if any(e["role"] != "train" for e in store.entries):
        raise ValueError("开发缓存只允许训练树")
    held = list(evaluation_entries)
    if not held or evaluation_index is None:
        raise ValueError("需要独立核准的非空评估索引")
    raw = Path(evaluation_index).read_bytes()
    if hashlib.sha256(raw).hexdigest() != evaluation_sha256:
        raise ValueError("评估索引摘要不符")
    index = json.loads(raw, object_pairs_hook=_unique)
    _context(index, scope, required=True)
    evaluation_keys = list(evaluation_keys)
    if (index.get("schema") != "a2-eval-v1" or index.get("evaluation_allowed") is not True
            or index.get("scope_sha256") != scope.digest or index.get("entries") != held
            or len(evaluation_keys) != len(held)
            or set(evaluation_keys) != {(e["fruit_id"], e["week"]) for e in held}):
        raise ValueError("评估许可、索引条目或键集合不符")
    for entry in index["entries"]:
        _context(entry, scope)
    if any(e["role"] != "eval" for e in held):
        raise ValueError("留出清单角色错误")
    rows = prepare(path, expected_sha256, scope, [*store.entries, *held],
                   evaluation_keys=evaluation_keys)
    check_rows(rows, groups, scope.fold, scope.cutoff)
    train = feature_reader(store)

    def load(row):
        reader = train if row["role"] == "train" else read_evaluation
        return reader({k: row[k] for k in ("fruit_id", "week", "fold", "cutoff", "role", "is_pilot")})

    return fit_fold(rows, groups, fold=scope.fold, cutoff=scope.cutoff, method=method,
                    seed=seed, device=device, epochs=epochs, load_features=load)
