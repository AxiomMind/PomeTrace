"""F3/W10 compatibility checks. This review ledger never authorizes a release or bank."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re

from .bank_versions import bank_versions
from .bridge import WEIGHT_SHA256, _check_support, _check_versions, _read_verified
from .check_fold_index import _review_only
from .d2_banks import bank_groups
from .d2_residuals import at_origin
from .subspace import fingerprint, parse_json, require, tree, valid_sha, week_number


_FILES = {"original_index", "original_checks", "job", "index", "checks"}
_COMMON = set(("allowlist_sha256 background_rgb cache_dtype coords dinov3_commit encoder_autocast "
               "feature_dim frozen_sha256 groups_sha256 image_size insid3_commit local_fraction "
               "patch_size segmentation_size support_policy valid_min_fraction views").split())
_DELTA = set(("cutoff dependencies_sha256 fold held inner_trees job_sha256 purpose reuse_sha256 "
              "seed weights_sha256").split())
_REVIEW = dict(schema="b2-f3-frame-versions-v1", fold=3, cutoff=10, status="review",
               time_verified=False, publication_allowed=False, normal_bank_allowed=False,
               training_allowed=False, evaluation_allowed=False, scoring_allowed=False)


def _pin(value):
    return valid_sha(value) and value != "0"*64


def _matches(row, **expected):
    # Reject substitutions like true for 1, even in nested objects.
    require(isinstance(row, dict) and expected.keys() <= row.keys()
            and fingerprint({k: row[k] for k in expected}) == fingerprint(expected),
            "F3 inconsistent fields: " + ", ".join(expected))


def _versions(scope, old, new, pins):
    require(at_origin(scope, 10) == scope and scope.fold == 3 and scope.held == {8, 2}
            and pins.keys() == _FILES | {"source_config_sha256", "config_sha256"}
            and all(_pin(p) for p in pins.values()), "F3 needs W10 scope and seven independent pins")
    require(old.keys() == _COMMON | {"commit", "component"} and new.keys() == old.keys() | _DELTA
            and fingerprint(old) == pins["source_config_sha256"]
            and fingerprint(new) == scope.config == pins["config_sha256"]
            and old["commit"] != new["commit"]
            and all(isinstance(s, str) and re.fullmatch("[0-9a-f]{40}", s)
                    for s in (old["commit"], new["commit"], old["dinov3_commit"], old["insid3_commit"])),
            "F3 unknown execution version or configuration")
    _matches(old, component="largest_8_connected", background_rgb=[124, 116, 104],
             coords="original_xy_patch_centres", cache_dtype="float16", encoder_autocast="bfloat16",
             segmentation_size=1024, support_policy="training_tree_other_fruit_through_query_week")
    _matches(new, **{k: old[k] for k in _COMMON}, component="confirmed_png_only", fold=3,
             cutoff=10, held=[8, 2], inner_trees=[], seed=17, purpose="outer282_mask_delta",
             weights_sha256=WEIGHT_SHA256, job_sha256=pins["job"])
    require(_pin(new["dependencies_sha256"]) and _pin(new["reuse_sha256"]), "F3 missing dependencies")


def _key(row):
    return row["week"] + "__" + row["fruit_id"]


def _table(rows, key=lambda r: r["key"]):
    require(type(rows) is list and len(rows) == 922, "F3 incomplete outer scope")
    keyed = {key(row): row for row in rows}
    require(len(keyed) == len(rows), "F3 duplicate key")
    return keyed


def _frame(scope, old_pin, old, before, job, row, after, assets):
    for item in (old, before, job, row, after):
        _review_only(item)
    f, w = row["fruit_id"], row["week"]
    scope.check(f, w)
    key = _key(row)
    shared = dict(fruit_id=f, week=w, image_sha256=old["image_sha256"], role="train")
    _matches(old, **shared, status="review", is_pilot=False, path=key+".npz")
    _check_support(old, scope)
    refs = old["support"]
    ref_keys = [_key(s) for s in refs]
    latest = max(s["week"] for s in refs)
    _matches(before, key=key, query_week=w, support_max_week=latest, feature_sha256=old["sha256"],
             valid_patches=old["valid_patches"])
    changed = before["mask_sha256"] != job["target_mask_sha256"]
    _matches(job, **shared, key=key, source_feature_sha256=old["sha256"], support=ref_keys,
             source_mask_sha256=before["mask_sha256"], action="reencode_pending" if changed else "reuse_pending")
    require(type(job["in_review_export"]) is bool and (not changed or job["in_review_export"]),
            "F3 missing mask review")
    _matches(row, **shared, key=key, path=old["path"], status="review", is_pilot=False, fold=3,
             cutoff=10, latest_input_week=w, support_max_week=latest, support=refs,
             weights_sha256=WEIGHT_SHA256, source_config_sha256=old_pin, time_verified=False,
             human_reviewed=job["in_review_export"], revision=changed,
             source_mask_sha256=before["mask_sha256"], source_feature_sha256=old["sha256"],
             mask_sha256=job["target_mask_sha256"], config_sha256=scope.config if changed else old_pin,
             origin="confirmed_mask_encoding" if changed else "original_bytes")
    require(all(_pin(row[k]) for k in ("image_sha256", "sha256", "mask_sha256", "source_mask_sha256",
                                       "source_feature_sha256"))
            and (old["sha256"] != row["sha256"]) == changed, "F3 invalid frame or reuse digest")
    stats = row["stats"]
    require(type(row["valid_patches"]) is int and 1 <= row["valid_patches"] <= 5120
            and type(stats["global_valid"]) is int and 1 <= stats["global_valid"] <= min(1024, row["valid_patches"])
            and type(after["bytes"]) is int and after["bytes"] > 0, "F3 invalid quality counts")
    require(stats.keys() == {"total_patches", "global_valid", "valid_patches", "background_invariant",
                             "mask_fraction", "seconds", "peak_mib"}
            and all(type(stats[k]) in (float, int) and stats[k] >= 0 for k in ("seconds", "peak_mib"))
            and type(stats["mask_fraction"]) in (float, int) and 0 < stats["mask_fraction"] <= 1,
            "F3 malformed quality record")
    _matches(stats, background_invariant=True, total_patches=5120, valid_patches=row["valid_patches"])
    _matches(after, key=key, role="train", feature_sha256=row["sha256"], mask_sha256=row["mask_sha256"],
             config_sha256=row["config_sha256"], origin=row["origin"], **stats)
    if not changed:
        _matches(before, bytes=after["bytes"], **stats)
    return dict(row, bytes=after["bytes"], quality_sha256=fingerprint(after),
                source_quality_sha256=fingerprint(before), job_row_sha256=fingerprint(job),
                support_assets_sha256=fingerprint([assets[s] for s in ref_keys]))


def _build(scope, files, pins):
    require(files.keys() == _FILES and all(type(data) is bytes and sha256(data).hexdigest() == pins[k]
                                          for k, data in files.items()), "F3 input file digest mismatch")
    docs = {k: parse_json(data) for k, data in files.items()}
    old, new, job = docs["original_index"], docs["index"], docs["job"]
    for doc in docs.values():
        _review_only(doc)
    _versions(scope, old["config"], new["config"], pins)
    for name, index in (("original_index", old), ("index", new)):
        _check_versions(index, replace(scope, config=pins["source_config_sha256"]) if index is old else scope)
        _matches(index, training_allowed=False, frozen_sha256=scope.frozen_sha256,
                 allowlist_sha256=scope.allowlist_sha256)
        _matches(docs[name.replace("index", "checks")], index_sha256=pins[name])
    _matches(new, status="review", ready=0, time_verified=False, publication_allowed=False,
             source_config=old["config"], source_config_sha256=pins["source_config_sha256"],
             source_index_sha256=pins["original_index"], inner_trees=[])
    _matches(job, fold=3, cutoff=10)
    assets = job["support_assets"]
    require(assets.keys() == {w+"__"+f for f, w in scope.support}
            and all(k == _key(a) and tree(a["fruit_id"]) not in scope.held
                    and a["fruit_id"] not in scope.targets and week_number(a["week"]) <= 10
                    and _pin(a["image_sha256"]) and _pin(a["mask_sha256"]) for k, a in assets.items()),
            "F3 wrong A1 assets")
    prior, current = _table(old["entries"], _key), _table(new["entries"])
    before, after = _table(docs["original_checks"]["rows"]), _table(docs["checks"]["rows"])
    jobs = _table(job["frames"])
    require(prior.keys() == before.keys() == jobs.keys() == current.keys() == after.keys()
            == {w+"__"+f for f, w in scope.permitted}, "F3 scope differs across inputs")
    frames = [_frame(scope, old["config_sha256"], prior[k], before[k], jobs[k], current[k], after[k], assets)
              for k in sorted(jobs)]
    for field, changed, n in (("reencode_keys", True, 282), ("reuse_pending_keys", False, 640)):
        require(type(job[field]) is list and len(job[field]) == n
                and sorted(job[field]) == [r["key"] for r in frames if r["revision"] is changed],
                "F3 job split mismatch")
    original = {r["sha256"] for r in prior.values()}
    require(len(original) == len({r["sha256"] for r in frames}) == 922
            and not any(r["sha256"] in original for r in frames if r["revision"]),
            "F3 feature digest reused across different identities")
    return dict(_REVIEW, pins=dict(pins), source_config=old["config"], config=new["config"], frames=frames)


def make_manifest(scope, files, pins):
    """Validate independent file pins, original bytes' provenance and both execution configs."""
    try:
        return _build(scope, files, pins)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid F3 input structure") from exc


def write_manifest(path, scope, files, pins):
    """Exclusively create a separate canonical document, never change an A2 input."""
    doc = make_manifest(scope, files, pins)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def _verified_rows(scope, ledger, pin):
    require(_pin(pin) and fingerprint(ledger) == pin, "F3 independent ledger digest mismatch")
    _review_only(ledger)
    _matches(ledger, **_REVIEW)
    pins = ledger["pins"]
    _versions(scope, ledger["source_config"], ledger["config"], pins)
    rows = _table(ledger["frames"], lambda r: (r["fruit_id"], r["week"]))
    require(rows.keys() == scope.permitted, "F3 ledger does not cover this scope")
    for (f, w), row in rows.items():
        _review_only(row)
        scope.check(f, w)
        _check_support(row, scope)
        changed = row["source_mask_sha256"] != row["mask_sha256"]
        _matches(row, key=_key(row), path=_key(row)+".npz", role="train", status="review",
                 fold=3, cutoff=10, weights_sha256=WEIGHT_SHA256, is_pilot=False,
                 latest_input_week=w, time_verified=False, revision=changed,
                 origin="confirmed_mask_encoding" if changed else "original_bytes",
                 source_config_sha256=pins["source_config_sha256"],
                 config_sha256=scope.config if changed else pins["source_config_sha256"])
        require((row["sha256"] != row["source_feature_sha256"]) == changed
                and all(_pin(row[k]) for k in ("quality_sha256", "source_quality_sha256",
                                               "support_assets_sha256", "job_row_sha256")),
                "F3 invalid row provenance")
    return rows


def _read(root, scope, row):
    path = root / row["path"]
    require(path.resolve() == path.absolute() and path.is_file() and path.stat().st_size == row["bytes"],
            "F3 missing, redirected or truncated NPZ")
    # The expected embedded digest was derived from the independently checked mask transition.
    source = replace(scope, config=row["config_sha256"])
    x, xy = _read_verified(root, row, source)
    require(len(x) == row["valid_patches"] and (xy[:, 0] == 0).sum() == row["stats"]["global_valid"],
            "F3 quality counts disagree with NPZ")
    return x, xy


def read_review_frame(root, scope, manifest, manifest_sha256, key):
    """Read one review frame for compatibility checks. No fallback to the other version."""
    rows = _verified_rows(scope, manifest, manifest_sha256)
    require(key in rows, "F3 unexpected frame")
    return _read(Path(root), scope, rows[key])


def inspect_review(root, scope, manifest, manifest_sha256):
    """Stream a complete review directory. No new feature cache or bank is produced."""
    rows = _verified_rows(scope, manifest, manifest_sha256)
    root = Path(root)
    require({p.name for p in root.glob("*.npz")} == {r["path"] for r in rows.values()},
            "F3 extra or missing NPZ")
    totals = Counter()
    for row in rows.values():
        totals[row["origin"]] += len(_read(root, scope, row)[0])
    return dict(status="review", verification_only=True, frames=len(rows),
                manifest_sha256=manifest_sha256, valid_by_origin=dict(totals))


def preview_dependencies(scope, manifest, manifest_sha256, windows, normal_keys, inner_rows):
    """Plan only. Inner digests are independent placeholders, never a substitute for inner QC."""
    rows = _verified_rows(scope, manifest, manifest_sha256)
    windows, normal_keys = list(windows), list(normal_keys)
    require(len(normal_keys) == len(set(normal_keys)) == 185 and all(tree(f) != 10 for f, _ in normal_keys),
            "F3 invalid or duplicated normal candidates")
    groups = bank_groups(scope, windows, normal_keys, inner_trees=[10])
    required = {(f, f"week_{s:02d}") for f, t in windows for s in range(t-2, t+1)}
    required.update(k for _, members in groups.values() for k in members)
    inner = {k for k in required if any(tree(s["fruit_id"]) == 10 for s in rows[k]["support"])}
    outer_pins = {r[k] for r in rows.values() for k in ("sha256", "source_feature_sha256")}
    outer_pins.update(fingerprint(r) for r in rows.values())
    require(isinstance(inner_rows, dict) and inner_rows.keys() == inner and len(inner) == 176
            and all(_pin(v) for v in inner_rows.values()) and len(set(inner_rows.values())) == len(inner)
            and outer_pins.isdisjoint(inner_rows.values()),
            "F3 missing, extraneous or recycled inner identity")
    identities = {k: fingerprint(["inner", inner_rows[k]]) if k in inner else fingerprint(rows[k])
                  for k in required}
    context = fingerprint(["F3-W10-review", scope.allowlist_sha256, scope.frozen_sha256, 10, 29])
    result = bank_versions(groups, identities, fold=3, context_sha256=context)
    require(len(groups) == 49 and len(windows) == 394 and len(required) == 540,
            "F3 incomplete review plan")
    result["bank_versions_sha256"] = fingerprint([manifest_sha256, result])
    return dict(result, manifest_sha256=manifest_sha256, inner_pending=len(inner),
                verification_only=True, normal_bank_allowed=False)
