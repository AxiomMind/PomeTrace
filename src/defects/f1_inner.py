"""F1 H38 inner release. Callers verify file digests before decoding the three indexes."""
import hashlib
import json
import re


SUPPORT_POLICY = "frozen_order_exclude_held_inner_same_fruit_and_future"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


def _digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _pin(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _same(a, b, fields):
    for name in fields:
        _require(name in a and name in b and _canonical(a[name]) == _canonical(b[name]),
                 f"F1 source differs: {name}")


def _tree(fid):
    _require(isinstance(fid, str) and re.fullmatch(r"(?:[1-9]|10)_[1-9][0-9]*", fid),
             "Invalid fruit ID")
    return int(fid.split("_")[0])


def _frame(row, ref, old, configs, weights):
    common = ("key", "path", "week", "fruit_id", "role", "image_sha256", "fold", "cutoff",
              "support", "support_max_week", "latest_input_week", "weights_sha256", "is_pilot")
    _same(row, old, common)
    _same(row, ref, common + ("origin", "revision", "mask_sha256", "sha256", "valid_patches",
                             "config_sha256", "source_mask_sha256", "source_feature_sha256",
                             "source_config_sha256"))
    fid, week = row["fruit_id"], row["week"]
    tree = _tree(fid)
    train = tree != 9
    _require(tree not in (7, 3) and row["role"] == ("inner_train" if train else "inner_val")
             and row["is_pilot"] is False and row["status"] == "ready"
             and row["time_verified"] is True and row["quality_accepted"] is True
             and row["training_allowed"] is train and row["validation_allowed"] is (not train)
             and row["evaluation_allowed"] is False and row["scoring_allowed"] is False
             and row.get("synthetic", False) is False and row.get("inference_allowed", False) is False
             and type(row["normal_bank_allowed"]) is bool and (train or not row["normal_bank_allowed"]),
             "Invalid F1 inner role or permissions")
    _require(re.fullmatch(r"week_(?:0[1-9]|10)", week) and row["latest_input_week"] == week
             and row["key"] == week + "__" + fid and row["path"] == row["key"] + ".npz"
             and _canonical([row["fold"], row["cutoff"]]) == b"[1,10]"
             and row["weights_sha256"] == weights and type(row["valid_patches"]) is int
             and 0 < row["valid_patches"] <= 5120, "Invalid F1 frame metadata")
    refs = [(s["fruit_id"], s["week"]) for s in row["support"]]
    _require(refs and len(set(refs)) == len(refs)
             and all(f != fid and _tree(f) not in (7, 3, 9)
                     and re.fullmatch(r"week_(?:0[1-9]|10)", w) and w <= week for f, w in refs)
             and row["support_max_week"] == max(w for _, w in refs), "F1 support leakage")
    changed = row["origin"] == "confirmed_mask_encoding"
    _require(ref["status"] == old["status"] == "review" and old["revision"] is False
             and row["origin"] in configs and row["revision"] is changed
             and (not changed or (ref["human_reviewed"] is True and len(refs) == 1))
             and old["config_sha256"] == row["source_config_sha256"] == configs["original_bytes"]
             and row["config_sha256"] == configs[row["origin"]]
             and all(_pin(row[k]) for k in ("image_sha256", "sha256", "mask_sha256",
                                            "source_mask_sha256", "source_feature_sha256"))
             and row["source_feature_sha256"] == old["sha256"]
             and row["source_mask_sha256"] == old["mask_sha256"]
             and (row["sha256"] != old["sha256"]) is changed
             and (row["mask_sha256"] != old["mask_sha256"]) is changed,
             "F1 revision or reuse mismatch")


def inner_configs(index, review, parent, pins, held, for_training):
    """Return per-key NPZ config digests for a separately approved inner release only."""
    _require(type(for_training) is bool and pins.get("approved") is True
             and _pin(pins.get("review_sha256")) and _canonical(list(held)) == b"[7,3]"
             and _canonical([index["schema"], index["fold"], index["cutoff"],
                             index["inner_trees"]]) == b"[1,1,10,[9]]"
             and index["purpose"] == "mixed_release_v1" and index["status"] == "ready"
             and index["training_allowed"] is True and index["publication_allowed"] is True
             and index["quality_accepted"] is True and index["time_verified"] is True
             and index["synthetic"] is False and index["scoring_allowed"] is False
             and index.get("evaluation_allowed", False) is False, "Unapproved F1 release")
    _require(review["schema"] == "A-H38-inner-mixed-review-v1" and type(parent["schema"]) is int
             and parent["schema"] == 1 and type(review["ready"]) is int and review["ready"] == 0
             and all(x["status"] == "review" and x["training_allowed"] is False
                     and x["publication_allowed"] is False and not x.get("synthetic")
                     and not x.get("example_only") for x in (parent, review)), "Wrong F1 sources")
    fields = ("fold", "cutoff", "inner_trees", "groups_sha256", "weights_sha256",
              "frozen_sha256", "allowlist_sha256")
    _same(index, review, fields + ("source_index_sha256", "source_config_sha256",
                                   "config_sha256", "config"))
    _same(index, parent, fields)
    old, new = review["source_config"], review["config"]
    _same(index, new, fields)
    versions = {"original_bytes": _digest(old), "confirmed_mask_encoding": _digest(new)}
    _require(versions == pins["configs"] and _canonical(parent["config"]) == _canonical(old)
             and versions["original_bytes"] == index["source_config_sha256"] == parent["config_sha256"]
             and versions["confirmed_mask_encoding"] == index["config_sha256"]
             and all(_pin(index[k]) for k in fields[3:] + ("source_index_sha256",))
             and new["parent_config_sha256"] == versions["original_bytes"]
             and old["purpose"] == "inner_reextract_review_only"
             and new["purpose"] == "inner_mask_delta_review_only"
             and new["mask_source"] == "confirmed_export_for_delta"
             and new["reuse_identity"] == "preserve_original_npz_and_config"
             and new["support_policy"] == SUPPORT_POLICY and _canonical(new["held"]) == b"[7,3]",
             "Invalid F1 configuration registry")
    # Only delta provenance changes. Unknown encoder or segmentation differences must fail.
    provenance = {"commit", "plan_id", "dependencies_sha256", "purpose", "version",
                  "parent_config_sha256", "mask_source", "reuse_identity"}
    def settings(config):
        return _canonical({k: v for k, v in config.items() if k not in provenance})
    _require(settings(old) == settings(new) and new["component"] == "largest_8_connected"
             and new["coords"] == "original_xy_patch_centres" and new["feature_dim"] == 1024
             and new["views"] == ["full", "TL", "TR", "BL", "BR"]
             and new["valid_min_fraction"] == .5, "Incompatible F1 preprocessing")
    sources = {r["key"]: r for r in parent["entries"]}
    refs = {r["key"]: r for r in review["entries"]}
    _require(len(sources) == len(parent["entries"]) and len(refs) == len(review["entries"])
             and refs.keys() == sources.keys() and index["entries"] and type(index["ready"]) is int
             and index["ready"] == len(index["entries"]), "Invalid F1 source coverage")
    result = {}
    for row in index["entries"]:
        key = row["key"]
        _require(key in refs and key not in result, "Unknown or duplicate F1 frame")
        _frame(row, refs[key], sources[key], versions, index["weights_sha256"])
        result[key] = row["config_sha256"]
    return result
