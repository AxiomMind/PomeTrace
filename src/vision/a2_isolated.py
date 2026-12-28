"""Plan isolated W10 source jobs from signed development bindings and B's rosters.

Metadata only. A different support sequence requires both segmentation and encoding.
No proposal produced here changes a feature, an approval or a role.
"""
from collections import Counter
import hashlib
import json

from .a2_extract import config
from .a2_fold import FRAME, RESERVE
from .a2_inner import canonical, require
from .a2_plan import _tree, _week, support_keys
from .a2_sources import EVAL_COUNTS, history, pin


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def pairs(rows):
    keys = {tuple(r) for r in rows}
    require(len(keys) == len(rows), "Duplicate keys")
    return keys


def candidate(fold, cfg, rows, bindings):
    actions = Counter(row["action"] for row in rows)
    fresh = actions["extract"]
    return dict(schema="A-W10-isolated-request-v1", issued=False, approved=False,
                output_status="review", fold=fold, cutoff=10, bindings=bindings,
                config=cfg, config_sha256=digest(cfg), frames=rows,
                frames_sha256=digest(rows), extract=fresh,
                reuse_pending=actions["reuse_pending"],
                min_free_bytes=RESERVE + FRAME * fresh,
                support_references=sum(len(r["support"]) for r in rows),
                training_allowed=False, scoring_allowed=False, inference_allowed=False,
                extraction_allowed=False, reuse_allowed=False, publication_allowed=False,
                normal_bank_allowed=False, residual_export_allowed=False)


def outer_request(plan, development, old, scope, frozen, groups, revision, bindings):
    n = plan["fold"]
    q = plan["outer_query"]
    inner = plan["inner_validation_trees"]
    held = groups[n - 1]
    require(n == scope.fold == old["fold"] and 1 <= n <= 5 and len(inner) == 1
            and type(inner[0]) is int and inner[0] in range(1, 11) and inner[0] not in held
            and sorted(held) == sorted(plan["held_trees"]), "Fold or tree mismatch")
    dev = plan["development"]
    # F4 and F5 were published after B created the plan. Bind the actual release too.
    actual = pin(bindings["published_index_sha256"])
    require(development["development_a2_sha256"] == actual
            and (dev["ready_index_sha256"] == actual or
                 (n in (4, 5) and dev["ready_index_sha256"] is None))
            and development["grant_sha256"] == dev["publication_grant_sha256"]
            and development["fit_window_digest"] == digest(sorted(dev["fit_windows"]))
            and dev["validation_fit_allowed"] is False
            and all(_tree(f) not in inner + held for f, _ in dev["fit_windows"]),
            "Inconsistent development source")
    require(old["role"] == "eval" and old["status"] == "review" and not old["synthetic"]
            and scope.cutoff == old["cutoff"] == 10 and old["inner_trees"] == []
            and old["config_sha256"] == q["expected_config_sha256"] == digest(old["config"])
            and old["frozen_sha256"] == scope.frozen_sha256
            and old["groups_sha256"] == scope.groups_sha256
            and old["allowlist_sha256"] == scope.digest, "Unexpected review source")
    keys = pairs(q["evaluation_keys"])
    windows = pairs(q["windows"])
    require(all(t == 10 and _tree(f) in held for f, t in windows)
            and keys == {(f, w) for f, _ in windows for w in ("week_08", "week_09", "week_10")}
            and len(keys) == EVAL_COUNTS[n - 1] == len(old["entries"])
            and keys <= scope.held_candidates
            and digest(sorted(keys)) == development["evaluation_history_digest"],
            "Different evaluation roster")
    rows = []
    refs = 0
    for e in old["entries"]:
        f, w = e["fruit_id"], e["week"]
        require((f, w) in keys and e["fold"] == n and e["role"] == "eval"
                and e["key"] == w+"__"+f and e["cutoff"] == 10 and e["status"] == "review"
                and e["config_sha256"] == old["config_sha256"] and e["is_pilot"] is False
                and e["training_allowed"] is e["normal_bank_allowed"] is False,
                "Unbound evaluation row")
        keys.remove((f, w))
        original = [s["week"]+"__"+s["fruit_id"] for s in e["support"]]
        require(original == support_keys(frozen, n, 10, f, w), "Prior support order changed")
        refs += len(original)
        excluded = [s for s in original if _tree(s.split("__")[1]) in inner]
        strict = [s for s in original if s not in excluded]
        require(strict and len(strict) == len(set(strict)) and all(
            _tree(s.split("__")[1]) not in held + inner for s in strict), "No isolated support")
        rows.append(dict(fruit_id=f, week=w, role="eval", image_sha256=pin(e["image_sha256"]),
                         source_feature_sha256=pin(e["sha256"]), source_mask_sha256=pin(e["mask_sha256"]),
                         original_support=original, excluded=excluded, support=strict,
                         action="extract" if excluded else "reuse_pending"))
    require(not keys and refs == q["ordered_support_references"]
            and sum(bool(r["excluded"]) for r in rows) == development["inner_support_frames"]
            == q["frames_with_inner_tree_in_eval_support"], "Support count mismatch")
    cfg = dict(config(old, revision), revision="d2-source-v1", synthetic=False, fold=n,
               cutoff=10, seed=17, excluded_support_trees=inner, held=held,
               support_policy="ordered_other_fruit_no_held_inner_or_future")
    return candidate(n, cfg, rows, dict(bindings, previous_config_sha256=old["config_sha256"],
                                        development_sha256=development["development_a2_sha256"]))


def refit_request(source, plan, windows, frozen, allowed, targets, revision, bindings):
    require(source["fold"] == plan["fold"] == 0 and source["cutoff"] == plan["cutoff"] == 10
            and source["independent_source_required"] is True and source["revision"] == "refit-v1"
            and source["allowlist_sha256"] == plan["allowlist_sha256"]
            and source["frozen_sha256"] == plan["a1_sha256"]
            and source["groups_sha256"] == plan["protocol"]["folds.json"]
            and source["policies"] == plan["policies"], "Wrong refit source")
    origins = [(r["fruit_id"], _week(r["origin"])) for r in windows]
    require(len(origins) == 457 and digest(sorted(origins)) == plan["refit_windows_sha256"]
            and all(r["history"] == [f"week_{i:02d}" for i in range(t-2, t+1)]
                    for r, (_, t) in zip(windows, origins)), "Refit history mismatch")
    train = history(origins)
    normal = pairs(plan["normal_candidates"])
    withheld = set(plan["development_filter"]["withheld_fruits"])
    require(len(train) == 599 and len(normal) == 234 and len(normal - train) == 25
            and (train | normal) <= allowed and len(withheld) == 38
            and not ({f for f, _ in train | normal} & (targets | withheld)), "Wrong development scope")
    require(len(targets) == 17 and pairs(plan["target_windows"]) == {(f, 10) for f in targets},
            "Wrong inference cohort")
    target = {(f, w) for f in targets for w in ("week_08", "week_09", "week_10")}
    keys = train | normal | target
    refs = [k for k, item in frozen["items"].items() if item["role"] == "support"]
    require(len(refs) == 10 and set(refs) == set(source["support_meta"])
            and not {k.split("__")[1] for k in refs} & (targets | {f for f, _ in keys}),
            "Support and query scope overlap")
    for k in refs:
        item = frozen["items"][k]
        require(item["role"] == "support" and all(item[name] == source["support_meta"][k][name]
                for name in ("image_sha256", "mask_sha256")), "Support binding mismatch")
    rows = []
    for e in source["entries"]:
        f, w = e["fruit_id"], e["week"]
        pair = f, w
        role = "inference" if pair in target else "train"
        support = [k for k in refs if k.split("__")[0] <= w and k.split("__")[1] != f]
        require(pair in keys and e["role"] == role and e["normal_candidate"] is (pair in normal)
                and e["history"] is (pair in train or pair in target) and e["source_name"] == w+"__"+f+".npz"
                and support and e["support"] == support, "Unexpected refit row or support order")
        keys.remove(pair)
        rows.append(dict(fruit_id=f, week=w, role=role, support=support, action="extract",
                         priority_qc=e["priority_qc"], history=e["history"],
                         normal_candidate=e["normal_candidate"]))
    priority = [r["week"]+"__"+r["fruit_id"] for r in rows if r["priority_qc"]]
    affected = {(f, t) for f, t in origins if any(f"week_{i:02d}__{f}" in priority for i in range(t-2,t+1))}
    require(not keys and len(priority) == 10 and priority == source["priorities"]
            and affected == pairs(plan["priority_affected_windows"]) and len(affected) == 22,
            "Incomplete or changed priority scope")
    cfg = dict(config(source, revision), revision="refit-v1", synthetic=False, seed=17, fold=0, cutoff=10)
    return candidate(0, cfg, sorted(rows, key=lambda r: not r["priority_qc"]), bindings)
