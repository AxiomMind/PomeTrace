"""Read one fold of causal A2 frames, optionally joining B2 by origin and patch."""
import hashlib
from io import BytesIO
import json
import re

import numpy as np

from .protocol import ROOT, week
from .d2_mixed import mixed_configs, read_index


def verified(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path.name}")
    return raw


def tree(fid):
    if not re.fullmatch(r"(10|[1-9])_[1-9][0-9]*", fid):
        raise ValueError("Invalid fruit")
    return int(fid.split("_")[0])


def checked_policy(idx, fold, held, inner_tree):
    """The frozen-mask policy belongs only to a separately approved F1 inner release."""
    cfg = idx["config"]
    if cfg.get("support_policy") == "training_tree_other_fruit_through_query_week":
        return cfg.get("version") != "inner405-single-v1"
    return (cfg.get("support_policy") == "frozen_order_exclude_held_inner_same_fruit_and_future"
            and fold == 1 and type(inner_tree) is int and inner_tree == 9 and held == [7, 3]
            and type(cfg.get("fold")) is int and cfg["fold"] == fold
            and type(cfg.get("cutoff")) is int and cfg["cutoff"] == 10
            and cfg.get("held") == held and all(type(t) is int for t in cfg["held"])
            and cfg.get("inner_trees") == idx.get("inner_trees") == [9]
            and type(cfg["inner_trees"][0]) is type(idx["inner_trees"][0]) is int
            and cfg.get("version") == "inner405-single-v1"
            and cfg.get("purpose") == "inner_fixed_mask_review"
            and cfg.get("mask_source") == "frozen_final_png"
            and idx.get("purpose") == "d2_visual_source" and idx.get("status") == "ready"
            and idx.get("scoring_allowed") is False and idx.get("evaluation_allowed", False) is False
            and all(idx.get(k) is True for k in ("quality_accepted", "time_verified",
                                                "publication_allowed", "training_allowed")))


class A2Fold:
    def __init__(self, path, fold, index_sha, *, b2_sha=None, pilot=False, for_training=False,
                 mixed=None, inner_tree=None):
        self.inner_tree = inner_tree
        if type(fold) is not int or not 1 <= fold <= 5:
            raise ValueError("A2Fold requires a held fold in 1..5; use joint NPZ for refit")
        self.path, self.fold, self.pilot = path, fold, pilot
        protocol = (ROOT / "protocol/folds.json").read_bytes().replace(b"\r\n", b"\n")
        held = json.loads(protocol)[fold-1]
        idx = read_index(verified(path / "index.json", index_sha))
        if inner_tree is not None:
            if (inner_tree in held or idx.get("inner_trees") != [inner_tree]
                    or mixed is not None or not for_training):
                raise ValueError("Wrong inner validation tree or release type")
        elif idx.get("inner_trees"):
            raise ValueError("Inner features cannot be used as outer features")
        config = json.dumps(idx["config"], sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False).encode()
        if (any(type(idx.get(k)) is not int for k in ("schema", "fold", "cutoff"))
                or idx["schema"] != 1 or idx["fold"] != fold or idx["cutoff"] != 10
                or idx["groups_sha256"] != hashlib.sha256(protocol).hexdigest()
                or idx["config_sha256"] != hashlib.sha256(config).hexdigest()
                or not checked_policy(idx, fold, held, inner_tree)):
            raise ValueError("Incompatible A2 fold, configuration or support policy")
        if for_training and (pilot or idx.get("training_allowed") is not True
                             or idx.get("purpose") in ("synthetic", "verification_only")
                             or idx.get("synthetic", False) is not False
                             or idx["config"].get("synthetic", False) is not False):
            raise ValueError("A real run requires an approved non-synthetic A2 index")
        self.meta = {k:idx[k] for k in ("fold","cutoff","weights_sha256","config_sha256")}
        self.frame_configs = {}
        if mixed is not None:
            if pilot or not isinstance(mixed, dict):
                raise ValueError("Invalid mixed configuration registry")
            review = read_index(verified(path/"review.json", mixed.get("review_sha256")))
            parent = read_index(verified(path/"source.json", review.get("source_index_sha256")))
            self.frame_configs = mixed_configs(idx, review, parent, mixed, held, for_training)
        elif (idx.get("purpose") == "mixed_release_v1" or "source_config_sha256" in idx
              or idx.get("status") == "review" or idx.get("time_verified") is False):
            raise ValueError("Unapproved review or missing mixed configuration registry")
        self.files = {}
        weeks = {week(i) for i in range(1,11)}
        for row in idx["entries"]:
            fid, w = row["fruit_id"], row["week"]
            role = "eval" if tree(fid) in held else "train"
            if inner_tree is not None and role == "eval":
                raise ValueError("Outer tree in inner release")
            validation = tree(fid) == inner_tree
            if idx["config"].get("version") == "inner405-single-v1" and (
                    row.get("quality_accepted") is not True or row.get("time_verified") is not True
                    or row.get("config_sha256") != idx["config_sha256"]
                    or row.get("validation_allowed") is not validation
                    or row.get("evaluation_allowed") is not False
                    or row.get("scoring_allowed") is not False):
                raise ValueError("Missing single-config quality, time or role approval")
            key = f"{w}__{fid}"
            if (w not in weeks or key in self.files or row["role"] != role
                    or row["status"] != "ready" or row["path"] != key+".npz"
                    or not row["support"]):
                raise ValueError("Invalid or unreviewed A2 entry")
            if for_training:
                if (row.get("is_pilot") is not False
                        or row.get("training_allowed") is not (role == "train" and not validation)
                        or (validation and (row.get("validation_allowed") is not True
                                            or row.get("normal_bank_allowed") is not False))
                        or (role == "eval" and (row.get("evaluation_allowed") is not True
                                               or row.get("normal_bank_allowed") is not False
                                               or w < week(8)))):
                    raise ValueError("A2 row lacks role-specific permission")
            if mixed is None and ("source_config_sha256" in row
                                  or row.get("config_sha256", idx["config_sha256"]) != idx["config_sha256"]
                                  or row.get("time_verified") is False):
                raise ValueError("Unexpected per-frame configuration or unverified time")
            for ref in row["support"]:
                if (ref["fruit_id"] == fid or tree(ref["fruit_id"]) in held
                        or tree(ref["fruit_id"]) == inner_tree
                        or ref["week"] not in weeks or ref["week"] > w):
                    raise ValueError("A2 support leaks across fruit, tree or time")
            if mixed is not None:
                verified(path/"masks"/(key+".png"), row["mask_sha256"])
            self.files[key] = row["sha256"]
        self.b2 = read_index(verified(path/"b2/index.json", b2_sha)) if b2_sha else {}
        if mixed is not None and b2_sha:
            audit = read_index(verified(path/"b2/audit.json", mixed.get("b2_audit_sha256")))
            if (type(audit.get("fold")) is not int or audit["fold"] != fold
                    or audit.get("index_sha256") != index_sha or audit.get("b2_sha256") != b2_sha
                    or audit.get("inner_trees") or (for_training and audit.get("synthetic") is not False)):
                raise ValueError("B2 residuals belong to a different release")

    def frame(self, origin, fid, w, residual):
        key = f"{w}__{fid}"
        if w > origin or origin > "week_10":
            raise ValueError("Future image")
        if self.pilot and key not in self.files and w < origin:
            return np.empty((0,1025), np.float32)
        raw = verified(self.path/(key+".npz"), self.files[key])
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            meta = dict(self.meta, key=key)
            if key in self.frame_configs:
                meta["config_sha256"] = self.frame_configs[key]
            if (any(z[k].shape != () or z[k].dtype.kind not in "iu" for k in ("fold", "cutoff"))
                    or any(z[k].item() != v for k,v in meta.items())):
                raise ValueError("Wrong A2 feature identity")
            keep = z["valid"]
            if (keep.shape != (5,1024) or keep.dtype != np.bool_ or not keep[0].any()
                    or not np.array_equal(keep, z["coverage"] >= .5)):
                raise ValueError("Invalid A2 coverage")
            x = z["patches"][keep]
            if x.shape != (keep.sum(),1024) or not np.isfinite(x).all():
                raise ValueError("Invalid A2 patches")
            r = np.zeros((len(x),1), np.float32)
            if residual:
                name = f"{origin}/{key}.npz"
                blob = verified(self.path/"b2"/name, self.b2[name])
                r = join_b2(blob, self.fold, origin, key, self.files[key], keep, z["coords"][keep],
                            inner=self.inner_tree is not None)
            return np.concatenate((x,r),axis=1,dtype=np.float32)


def join_b2(blob, fold, origin, key, sha, keep, xy, *, inner=False):
    views, cells = np.nonzero(keep)
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        meta = dict(fold=fold, origin=origin, key=key, a2_sha256=sha)
        r = z["residual"]
        limit = z["normal_max_week"].item()
        if (z["fold"].shape != () or z["fold"].dtype.kind not in "iu"
                or any(z[k].item()!=v for k,v in meta.items())
                or type(limit) is not int
                or not 1 <= limit <= min(int(origin[-2:]) - (2 if inner else 0),int(key[5:7]))
                or not np.array_equal(z["view_id"],views) or not np.array_equal(z["cell"],cells)
                or not np.array_equal(z["xy"],xy) or not np.isfinite(xy).all()
                or r.shape != (len(views),1) or not np.isfinite(r).all()):
            raise ValueError("B2 cache identity, time or patch alignment mismatch")
        return r.astype(np.float32)
