"""只读核对内层原作业、全量修订计划和部分复核记录。无执行或发布入口。"""
from hashlib import sha256
import re

from .check_fold_index import _review_only
from .subspace import fingerprint, parse_json, require, tree, valid_sha, week_number


def _pending(record):
    _review_only(record)
    require(all(record.get(k, False) is False for k in ("executed", "started", "completed")),
            "只接受未执行的修订计划")
    require(record.get("status", "review") == "review" and record.get("time_verified", False) is False
            and type(record.get("ready", 0)) is int and record.get("ready", 0) == 0,
            "只接受未放行的增量计划")


def _pinned(data, pin):
    require(isinstance(data, bytes) and sha256(data).hexdigest() == pin, "文件与独立摘要不符")
    return parse_json(data)


def _job(inputs, config, grant, request):
    _review_only(inputs)
    _review_only(config)
    held, inner = config["held"], config["inner_trees"]
    require(isinstance(held, list) and len(held) == 2 and isinstance(inner, list) and len(inner) == 1
            and all(type(t) is int and 1 <= t <= 10 for t in held + inner)
            and len(set(held + inner)) == 3 and request["inner_trees"] == grant["inner_trees"] == inner
            and all(type(t) is int for d in (grant, request) for t in d["inner_trees"]), "内外层树配置不符")
    for field, limit in (("fold", 5), ("cutoff", 10)):
        require(all(type(d[field]) is int and 1 <= d[field] == config[field] <= limit
                    for d in (inputs, config, grant, request)), "分折或截止周不符")
    require(grant.get("synthetic", False) is False and grant.get("released", False) is False
            and grant["schema"] == "B-H38-inner-W10-grant-v1"
            and grant["purpose"] == config["purpose"] == "inner_reextract_review_only"
            and grant["issued"] is grant["approved"] is grant["inner_extraction_allowed"] is True
            and grant["extraction_allowed"] is grant["requires_new_segmentation"]
            is grant["requires_fresh_features"] is True and grant["output_status"] == "review"
            and grant["reuse_allowed"] is grant["overwrite_allowed"] is False
            and all(v is False for k, v in grant.items()
                    if k.rsplit("_", 1)[-1] in {"allowed", "approved", "granted", "released", "issued"}
                    and k not in {"approved", "issued", "extraction_allowed", "inner_extraction_allowed"}),
            "原作业许可不符")
    require(grant["actual_config_sha256"] == request["config_sha256"] == fingerprint(config)
            and grant["actual_execution_revision"] == request["baseline"] == config["commit"]
            and re.fullmatch(r"[0-9a-f]{40}", config["commit"])
            and all(valid_sha(config[k]) for k in ("dependencies_sha256", "allowlist_sha256",
                                                   "weights_sha256", "frozen_sha256", "groups_sha256"))
            and grant["dependencies_sha256"] == request["dependencies_sha256"] == config["dependencies_sha256"],
            "原配置、依赖或执行版本不符")

    assets = inputs["support_assets"]
    jobs, used, frames = [], set(), {}
    for row in inputs["frames"]:
        _review_only(row)
        f, w, refs = row["fruit_id"], row["week"], row["support"]
        key = w + "__" + f
        role = "inner_val" if tree(f) in inner else "inner_train"
        require(key not in frames and tree(f) not in held and week_number(w) <= config["cutoff"]
                and valid_sha(row["image_sha256"]) and row["role"] == role, "查询身份、角色或时点错误")
        require(isinstance(refs, list) and refs and len(set(refs)) == len(refs), "支持为空或重复")
        for ref in refs:
            a = assets[ref]
            _review_only(a)
            require(ref == a["week"] + "__" + a["fruit_id"] and a["fruit_id"] != f
                    and tree(a["fruit_id"]) not in held + inner and week_number(a["week"]) <= week_number(w)
                    and valid_sha(a["image_sha256"]) and valid_sha(a["mask_sha256"]), "支持来源不符")
        used.update(refs)
        jobs.append([f, w, dict(role=role, affected=True, support=refs)])
        frames[key] = row
    job = dict(fold=config["fold"], tree=inner[0], scope=config["allowlist_sha256"], jobs=jobs)
    require(used == assets.keys() and type(grant["frames"]) is int and grant["frames"] == len(frames) > 0
            and fingerprint(job) == config["plan_id"] == grant["plan_id"], "作业顺序、引用或覆盖不符")
    return frames


def _source(index, config, frames, plan):
    _pending(index)
    require(type(index["schema"]) is int and index["schema"] == 1 and index["status"] == "review"
            and index["training_allowed"] is index["publication_allowed"] is False
            and all(index[k] == config[k] for k in ("weights_sha256", "frozen_sha256",
                                                     "groups_sha256", "allowlist_sha256"))
            and all(type(t) is int for t in index["inner_trees"])
            and fingerprint(index["config"]) == index["config_sha256"] == fingerprint(config)
            and all(type(index[k]) is int and index[k] == config[k] for k in ("fold", "cutoff"))
            and index["inner_trees"] == config["inner_trees"], "原始内层索引不符")
    seen = set()
    for r in index["entries"]:
        _pending(r)
        k = r["key"]
        require(k in frames and k not in seen, "原索引帧多余或重复")
        seen.add(k)
        x, p = frames[k], plan[k]
        refs = [s["week"] + "__" + s["fruit_id"] for s in r["support"]]
        require(r["status"] == "review" and r["is_pilot"] is False and r["path"] == k + ".npz"
                and r["revision"] is r["human_reviewed"] is False
                and type(r["valid_patches"]) is int and 0 < r["valid_patches"] <= 5120
                and r["priority"] == ("single_support" if len(refs) == 1 else "normal")
                and all(type(r[t]) is int and r[t] == config[t] for t in ("fold", "cutoff"))
                and r["weights_sha256"] == config["weights_sha256"]
                and all(r[t] == x[t] for t in ("week", "fruit_id", "role", "image_sha256"))
                and r["config_sha256"] == index["config_sha256"] and r["latest_input_week"] == x["week"]
                and refs == x["support"] and r["support_max_week"] == max(s["week"] for s in r["support"])
                and r["sha256"] == p["source_feature_sha256"] and r["mask_sha256"] == p["source_mask_sha256"],
                "原始帧、支持顺序、掩膜或特征不符")
    require(seen == frames.keys(), "原索引缺帧")


def _confirmed(r, frame, p, changed, preview):
    _pending(r)
    week = week_number(frame["week"])
    require(r["status"] == "review" and r["time_verified"] is False and r["human_confirmed"] is True
            and r["source"] == "AI-assisted" and r["human_basis"] == "current"
            and all(type(r[k]) is int and r[k] == week for k in ("human_last", "ai_reference_week"))
            and r["query_week"] == frame["week"] and r["role"] == frame["role"]
            and r["support_max_week"] == frame["support"][0].split("__")[0]
            and type(r["preview"]) is int and r["preview"] == preview, "复核来源、编号、角色或参考周不符")
    require(r["image_sha256"] == frame["image_sha256"] and r["feature_sha256"] == p["source_feature_sha256"]
            and r["original"] == p["source_mask_sha256"] and r["final"] == p["target_mask_sha256"]
            and r["changed"] is changed and r["hand_edit"] is False and r["selected_original"] is False
            and r["draft"] == r["final"] and all(type(r[t]) is int and r[t] >= 0 for t in ("added", "removed"))
            and bool(r["added"] + r["removed"]) == changed, "AI 草稿确认记录与变更计划不符")


def inspect(files, pins, *, source=None):
    """核对本轮单支持图 AI 草稿确认。files 是原始字节，pins 来自独立交接。

    source 可传原版内层 candidates.json 字节。无论是否传入均不打开特征或验收像素。
    """
    try:
        return _inspect(files, pins, source)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("内层交接缺少字段或字段类型错误") from exc


def _inspect(files, pins, source):
    names = ("inputs", "config", "grant", "request", "review", "plan")
    require(set(names) <= files.keys() and set(names) <= pins.keys(), "材料或独立摘要缺失")
    inputs, config, grant, req, review, plan = (_pinned(files[k], pins[k]) for k in names)
    _pending(req)
    _pending(review)
    revision = req.get("execution_revision")
    require(revision is None or re.fullmatch(r"[0-9a-f]{40}", revision), "拟用执行提交格式无效")
    require(isinstance(req["changed_keys"], list) and req["purpose"] == "request_only_review_mask_delta"
            and req["status"] == "review"
            and req["approved"] is req["issued"] is req["time_verified"] is False
            and req["reuse_allowed"] is req["extraction_allowed"] is False
            and req["source_grant_sha256"] == pins["grant"] and req["receipt_sha256"] == pins["review"]
            and req["source_sha256"] == review["source_index_sha256"] and valid_sha(req["source_sha256"])
            and req["review_zip_sha256"] == review["source"] and valid_sha(review["source"]),
            "复核或原件来源不符")
    frames = _job(inputs, config, grant, req)
    rows = {r["key"]: r for r in review["rows"]}
    require(len(rows) == len(review["rows"]) > 0 and rows.keys() <= frames.keys() == plan.keys(),
            "核对清单重复、缺帧或超出原作业")
    changed, pending = [], []
    singles = 0
    for key, x in frames.items():
        p = plan[key]
        _pending(p)
        old, new = p["source_mask_sha256"], p["target_mask_sha256"]
        update = old != new
        single = len(x["support"]) == 1
        singles += int(single)
        action = "reencode_pending" if update else "reuse_pending_dependency_check"
        require(valid_sha(old) and valid_sha(new) and valid_sha(p["source_feature_sha256"])
                and p["role"] == x["role"] and p["in_review_export"] is (key in rows)
                and p["action"] == action and (not update or key in rows), "未复核变更或计划动作不符")
        if key in rows:
            require(single, "本次确认清单仅限单支持帧")
            _confirmed(rows[key], x, p, update, singles)
        (changed if update else pending).append(key)
    require(bool(changed) and sorted(changed) == sorted(req["changed_keys"])
            and type(req["pixel_changed"]) is int and req["pixel_changed"] == len(changed)
            and type(req["reuse_pending"]) is int and req["reuse_pending"] == len(pending),
            "申请键或分项计数不符")
    if source is not None:
        _source(_pinned(source, req["source_sha256"]), config, frames, plan)
    return dict(mode="metadata_only", frames=len(frames), reviewed=len(rows), changed=len(changed),
                confirmed_unchanged=len(rows)-len(changed), single_unreviewed=singles-len(rows),
                multiple_unreviewed=len(frames)-singles, reuse_pending=len(pending),
                support_references=sum(len(x["support"]) for x in frames.values()),
                source_index_checked=source is not None, npz_verified=0, pixel_pairs_verified=0,
                time_verified=False, ready=0, issued=False, extraction_allowed=False, reuse_allowed=False)
