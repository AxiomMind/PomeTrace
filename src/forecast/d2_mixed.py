"""F3 outer release checks. The pinned review is evidence, never a release."""
import hashlib
import json
import re


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate A2 metadata key")
    return result


def read_index(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _pin(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def mixed_configs(index, review, parent, pins, held, for_training):
    """Check a separately pinned subset of the review against both configurations."""
    _require(index["fold"] == 3 and index.get("purpose") == "mixed_release_v1"
             and index.get("status") == "ready" and index.get("time_verified") is True
             and index.get("quality_accepted") is True and index.get("publication_allowed") is True,
             "Require independent F3 quality, time and release approval")
    _require(review.get("status") == "review" and review.get("training_allowed") is False
             and review.get("schema") == 1 and not index.get("inner_trees")
             and review.get("inner_trees") == [] and review.get("ready") == 0,
             "Wrong source review")
    if for_training:
        _require(pins.get("approved") is True and not review.get("synthetic")
                 and not review.get("example_only"), "Unapproved mixed training source")
    for field in ("fold", "cutoff", "groups_sha256", "weights_sha256", "config_sha256",
                  "source_index_sha256", "source_config_sha256"):
        _require(field in index and _canonical(index[field]) == _canonical(review.get(field)),
                 "Review and release identity mismatch")
    old, new = review["source_config"], review["config"]
    _require(_canonical(parent.get("config")) == _canonical(old)
             and parent.get("config_sha256") == index["source_config_sha256"]
             and all(_canonical(parent.get(k)) == _canonical(index[k])
                     for k in ("fold", "cutoff", "groups_sha256", "weights_sha256")),
             "Incompatible original F3 index")
    versions = {"original_bytes": _sha(old), "confirmed_mask_encoding": _sha(new)}
    _require(versions == pins.get("configs")
             and versions["original_bytes"] == index["source_config_sha256"]
             and versions["confirmed_mask_encoding"] == index["config_sha256"]
             and _pin(index["source_index_sha256"]) and _pin(index["weights_sha256"]),
             "Unregistered A2 configuration")
    _require(old.get("component") == "largest_8_connected"
             and new.get("component") == "confirmed_png_only"
             and new.get("purpose") == "outer282_mask_delta"
             and new.get("inner_trees") == [] and new.get("weights_sha256") == index["weights_sha256"]
             and _canonical(new.get("held")) == _canonical(held)
             and type(new.get("fold")) is int and new["fold"] == 3
             and type(new.get("cutoff")) is int and new["cutoff"] == 10
             and new.get("groups_sha256") == index["groups_sha256"],
             "Wrong outer-fold configuration")
    # Ignore only version/provenance fields. Unknown semantic differences fail closed.
    provenance = {"component", "commit", "fold", "cutoff", "held", "inner_trees",
                  "purpose", "dependencies_sha256", "job_sha256", "reuse_sha256",
                  "weights_sha256", "seed"}
    required = {"groups_sha256", "frozen_sha256", "allowlist_sha256", "insid3_commit",
                "dinov3_commit", "segmentation_size", "support_policy", "background_rgb",
                "views", "local_fraction", "image_size", "patch_size", "valid_min_fraction",
                "coords", "feature_dim", "encoder_autocast", "cache_dtype"}
    def semantic(config):
        return _canonical({k:v for k,v in config.items() if k not in provenance})
    _require(required <= old.keys() and semantic(old) == semantic(new)
             and new["views"] == ["full", "TL", "TR", "BL", "BR"]
             and new["valid_min_fraction"] == .5 and new["feature_dim"] == 1024
             and new["coords"] == "original_xy_patch_centres",
             "Incompatible encoder, preprocessing or coordinates")
    sources = {e["path"]: e for e in parent["entries"]}
    originals = {e["key"]: e for e in review["entries"]}
    _require(len(sources) == len(parent["entries"])
             and len(originals) == len(review["entries"]) and index["entries"]
             and type(index.get("ready")) is int and index["ready"] == len(index["entries"]),
             "Empty release or duplicate review key")
    result = {}
    for row in index["entries"]:
        key = row["week"] + "__" + row["fruit_id"]
        ref = originals.get(key)
        _require(ref and key not in result and row.get("key") == key
                 and row.get("time_verified") is True and row.get("quality_accepted") is True
                 and row.get("is_pilot") is False, "Missing, duplicate or unapproved mixed frame")
        for field in ("fruit_id", "week", "path", "role", "fold", "cutoff", "origin", "revision",
                      "image_sha256", "mask_sha256", "sha256", "source_feature_sha256",
                      "source_mask_sha256", "config_sha256", "source_config_sha256",
                      "weights_sha256", "support", "support_max_week", "latest_input_week"):
            _require(field in row and _canonical(row[field]) == _canonical(ref.get(field)),
                     f"Changed review field: {field}")
        origin = row["origin"]
        changed = origin == "confirmed_mask_encoding"
        source = sources.get(row["path"])
        _require(source and source["sha256"] == row["source_feature_sha256"]
                 and all(_canonical(source[field]) == _canonical(row[field])
                         for field in ("fruit_id", "week", "role", "image_sha256", "support")),
                 "Original feature or support mismatch")
        _require(origin in versions and row["revision"] is changed
                 and row["config_sha256"] == versions[origin]
                 and row["source_config_sha256"] == versions["original_bytes"]
                 and row["weights_sha256"] == index["weights_sha256"]
                 and type(row["fold"]) is int and row["fold"] == 3
                 and type(row["cutoff"]) is int and row["cutoff"] == 10
                 and row["latest_input_week"] == row["week"] and row["support"]
                 and row["support_max_week"] == max(s["week"] for s in row["support"]),
                 "Wrong mixed frame provenance")
        _require(all(_pin(row[k]) for k in ("sha256", "source_feature_sha256", "mask_sha256",
                                            "source_mask_sha256", "image_sha256"))
                 and (row["sha256"] != row["source_feature_sha256"]) == changed
                 and (row["mask_sha256"] != row["source_mask_sha256"]) == changed,
                 "Inconsistent reuse or re-encoding")
        result[key] = row["config_sha256"]
    return result
