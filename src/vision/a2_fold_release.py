"""Build a *new* W10 role index from independently pinned grants and review files."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .a1 import ROOT
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_cache import _ARRAYS, _check_views, config_digest
from .a2_extract import config
from .a2_plan import _tree, _week
from .a2_sources import EVAL_COUNTS, WEIGHT_SHA256, check_evidence, pin, require


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected):
    path = Path(path).absolute()
    require(path.resolve() == path and path.is_file(), "Missing or redirected input")
    raw = path.read_bytes()
    require(digest(raw) == pin(expected), "Input digest mismatch")
    return raw


def document(path, expected):
    return json.loads(read(path, expected), object_pairs_hook=_unique)


def keyed(rows):
    result = {}
    for row in rows:
        key = row["fruit_id"], row["week"]
        _tree(key[0])
        require(_week(key[1]) <= 10 and key not in result, "Duplicate or future frame")
        result[key] = row
    return result


def check_npz(raw, row, fold, cfg_sha, *, cutoff=10):
    metadata = dict(key=row["path"][:-4], fold=fold, cutoff=cutoff,
                    weights_sha256=WEIGHT_SHA256, config_sha256=cfg_sha)
    with np.load(BytesIO(raw), allow_pickle=False) as src:
        require(set(src.files) == set(metadata) | set(_ARRAYS)
                and len(src.files) == len(set(src.files)), "NPZ layout mismatch")
        for k, expected in metadata.items():
            x = src[k]
            require(x.shape == () and type(x.item()) is type(expected) and x.item() == expected,
                    "Wrong frame identity")
        arrays = {name: src[name] for name in _ARRAYS}
    _check_views(arrays)
    valid = arrays["valid"]
    require(type(row["valid_patches"]) is int and int(valid.sum()) == row["valid_patches"]
            and not arrays["patches"][~valid].any()
            and np.any(arrays["patches"][valid] != 0, axis=1).all(), "Invalid patch content")


def role_rows(scope, role, version, binding, stage, expected_cfg):
    folder, grant_path, grant_pin = binding
    folder = Path(folder)
    grant = document(grant_path, grant_pin)
    require(grant["schema"] == "a2-fold-grant-v1" and grant["role"] == role
            and type(grant["normal_bank_allowed"]) is bool
            and (role == "train" or grant["normal_bank_allowed"] is False)
            and grant["release"] == version and grant["scope_sha256"] == scope.digest
            and grant["approved"] is True and grant["synthetic"] is False
            and grant["purpose"] == ("supervised_training" if role == "train" else "evaluation_history")
            and grant["training_allowed"] is (role == "train")
            and grant["evaluation_allowed"] is (role == "eval")
            and grant["scoring_allowed"] is False and grant["publication_allowed"] is True,
            "Missing role-specific publication grant")
    doc = document(folder / "candidates.json", grant["source_sha256"])
    qa = document(folder / "quality.json", grant["quality_sha256"])
    for obj in (grant, doc, qa):
        require(type(obj["fold"]) is int and obj["fold"] == scope.fold
                and type(obj["cutoff"]) is int and obj["cutoff"] == 10,
                "Wrong fold or cutoff")
    require(qa["schema"] == "a2-quality-v1" and qa["role"] == role
            and qa.get("synthetic", False) is False
            and qa["source_sha256"] == grant["source_sha256"], "Wrong quality source")
    cfg = doc["config"]
    require(type(doc["schema"]) is int and doc["schema"] == 1
            and doc["training_allowed"] is False and doc.get("synthetic", False) is False
            and doc.get("purpose") not in ("verification_only", "synthetic")
            and cfg.get("synthetic", False) is False and re.fullmatch("[0-9a-f]{40}", cfg["commit"])
            and cfg == config(dict(groups_sha256=scope.groups_sha256,
                                   frozen_sha256=scope.frozen_sha256,
                                   allowlist_sha256=scope.digest), cfg["commit"])
            and doc["config_sha256"] == config_digest(cfg) == grant["config_sha256"]
            and doc["weights_sha256"] == grant["weights_sha256"] == WEIGHT_SHA256
            and all(doc[k] == cfg[k] for k in ("groups_sha256", "frozen_sha256", "allowlist_sha256"))
            and (expected_cfg is None or expected_cfg == cfg), "Source configuration mismatch")
    source, checks = keyed(doc["entries"]), keyed(qa["rows"])
    approved = keyed(grant["rows"])
    require(source and source.keys() == checks.keys() == approved.keys(), "Incomplete role manifest")
    if role == "train":
        require(source.keys() == scope.permitted, "Development scope mismatch")
    else:
        require(source.keys() <= scope.held_candidates
                and len(source) == EVAL_COUNTS[scope.fold-1] == 3 * len({f for f, _ in source})
                and all(_week(w) >= 8 for _, w in source), "Invalid evaluation roster")
    selected, excluded = [], []
    for key, row in source.items():
        f, w = key
        q, permission = checks[key], approved[key]
        require(row["role"] == role and row["is_pilot"] is False and row["status"] == "review"
                and row.get("synthetic", False) is False and row.get("scoring_allowed", False) is False
                and row.get("training_allowed", False) is False
                and row.get("normal_bank_allowed", False) is False
                and row.get("evaluation_allowed", False) is False
                and row["path"] == f"{w}__{f}.npz", "Invalid review frame")
        refs = sorted((r["fruit_id"], r["week"]) for r in row["support"])
        require(refs and refs == sorted((a, b) for a, b in scope.support if a != f and b <= w),
                "Support scope mismatch")
        require(q["sha256"] == pin(row["sha256"]) and type(q["passed"]) is bool
                and type(permission["include"]) is bool
                and type(permission["normal_bank_allowed"]) is bool, "Quality or permission mismatch")
        bank = permission["normal_bank_allowed"]
        require(not bank or (role == "train" and grant["normal_bank_allowed"] is True
                             and permission["include"] and q["passed"]), "Invalid bank permission")
        if not q["passed"] or not permission["include"]:
            reason = q["reason"] if not q["passed"] else "not_authorized"
            require(reason in ("bad_mask", "bad_patches", "missing_evidence", "not_authorized"),
                    "Unspecified exclusion")
            excluded.append(dict(fruit_id=f, week=w, reason=reason))
            continue
        require(q["mask_passed"] is True and q["patches_passed"] is True
                and q["time_verified"] is True, "Missing quality checks")
        clean = {k: row[k] for k in ("fruit_id", "week", "path", "sha256", "image_sha256",
                                     "valid_patches", "role", "is_pilot")}
        clean.update(mask_sha256=q["mask_sha256"], evidence=q["evidence"])
        # The support digest binds original list order; do not sort a frozen record.
        clean["support"] = [dict(fruit_id=r["fruit_id"], week=r["week"]) for r in row["support"]]
        check_evidence(clean, permission["evidence_sha256"])
        if clean["evidence"]["revised"]:
            clean["revision_chain_sha256"] = pin(q["revision_chain_sha256"])
            require(clean["revision_chain_sha256"] ==
                    clean["evidence"]["inputs"]["revision"]["basis_sha256"], "Missing revision chain")
        raw = read(folder / row["path"], row["sha256"])
        check_npz(raw, row, scope.fold, doc["config_sha256"])
        target = stage / row["path"]
        with target.open("xb") as fp:
            fp.write(raw)
        read(target, row["sha256"])
        clean.update(status="ready", training_allowed=role == "train", evaluation_allowed=role == "eval",
                     normal_bank_allowed=bank, scoring_allowed=False,
                     evidence_sha256=permission["evidence_sha256"])
        selected.append(clean)
    require(selected, "No eligible rows")
    if role == "eval":
        require(len(selected) == 3 * len({r["fruit_id"] for r in selected}),
                "Partial evaluation history cannot be published")
    audit = dict(grant_sha256=grant_pin, source_sha256=grant["source_sha256"],
                 quality_sha256=grant["quality_sha256"], excluded=excluded,
                 counts=dict(Counter(r["reason"] for r in excluded)))
    return cfg, selected, audit


def publish(scope, destination, version, train, evaluation=None):
    """Bindings are (candidate directory, grant path, independent grant SHA-256)."""
    dest = Path(destination).absolute()
    require(type(scope.fold) is int and 1 <= scope.fold <= 5 and scope.cutoff == 10
            and re.fullmatch("release-[a-zA-Z0-9_-]+", version) and dest.parent.name == version
            and dest.name == f"fold_{scope.fold}"
            and dest.resolve() == dest and not dest.exists() and not dest.is_symlink(),
            "Use a new version outside the candidate trees")
    bindings = {"train": train}
    if evaluation is not None:
        bindings["eval"] = evaluation
    for folder, _, _ in bindings.values():
        require(not dest.is_relative_to(Path(folder).resolve()), "Keep candidates immutable")
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        cfg, entries, audit = None, [], {}
        for role, binding in bindings.items():
            cfg, selected, audit[role] = role_rows(scope, role, version, binding, stage, cfg)
            entries.extend(selected)
        index = dict(schema=1, version=version, purpose="d2_visual_source", synthetic=False,
                     fold=scope.fold, cutoff=10, config=cfg, config_sha256=config_digest(cfg),
                     weights_sha256=WEIGHT_SHA256, groups_sha256=scope.groups_sha256,
                     frozen_sha256=scope.frozen_sha256, allowlist_sha256=scope.digest,
                     training_allowed=True, scoring_allowed=False, entries=entries, provenance=audit)
        raw = json.dumps(index, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        (stage / "index.json").write_bytes(raw)
        document(stage / "index.json", digest(raw))
        require(not dest.exists() and not dest.is_symlink(), "Version already exists")
        stage.rename(dest)
    return digest(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--fold", required=True, type=int)
    cli.add_argument("--version", required=True)
    cli.add_argument("--out", type=Path, required=True)
    for role in ("train", "eval"):
        cli.add_argument("--" + role, nargs=3, required=role == "train",
                         metavar=("DIRECTORY", "GRANT", "GRANT_SHA256"))
    args = cli.parse_args()
    require(args.out.resolve().is_relative_to((ROOT / "local").resolve()), "Private output only")
    s = load_scope(ROOT, args.policy, fold=args.fold, cutoff=10)
    print(publish(s, args.out, args.version, args.train, args.eval))


if __name__ == "__main__":
    main()
