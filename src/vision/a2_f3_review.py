"""Read-only F3 W10 dual-configuration handoff audit. Never publishes an index."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .a1 import ROOT
from .a2_allowlist import add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_extract import config
from .a2_fold_release import check_npz, document, keyed, read
from .a2_followup import by_key
from .a2_inner_delta import match
from .a2_plan import support_keys
from .a2_sources import WEIGHT_SHA256, pin, require

OLD = "original_bytes"
NEW = "confirmed_mask_encoding"


def configurations(parent, review, pins):
    match(parent, schema=1, fold=3, cutoff=10, weights_sha256=WEIGHT_SHA256, training_allowed=False)
    match(review, schema=1, fold=3, cutoff=10, weights_sha256=WEIGHT_SHA256, training_allowed=False,
          publication_allowed=False, status="review", time_verified=False, inner_trees=[], ready=0,
          source_config=parent["config"], source_config_sha256=parent["config_sha256"])
    for field in ("groups_sha256", "allowlist_sha256", "frozen_sha256"):
        require(pin(parent[field]) == review[field], "Different outer scope")
    old, new = parent["config"], review["config"]
    expected = config(parent, old["commit"])
    require(old == expected and config_digest(old) == config_digest(expected), "Original settings drift")
    # Rebuild all semantic fields so that an unregistered new option fails closed.
    expected.update(component="confirmed_png_only", purpose="outer282_mask_delta", seed=17,
                    weights_sha256=WEIGHT_SHA256, held=[8, 2], fold=3, cutoff=10, inner_trees=[],
                    commit=new["commit"], **{k: pin(new[k]) for k in
                                             ("dependencies_sha256", "job_sha256", "reuse_sha256")})
    versions = {OLD: config_digest(old), NEW: config_digest(new)}
    require(config_digest(expected) == versions[NEW] == review["config_sha256"]
            and versions[OLD] == parent["config_sha256"] and versions == pins,
            "Incompatible preprocessing or configuration pins")
    return versions


def frame(row, original, before, after, versions, refs):
    fid, week = row["fruit_id"], row["week"]
    k = week + "__" + fid
    origin = row["origin"]
    require(origin in versions and refs, "Invalid origin or empty support")
    changed = origin == NEW
    match(original, path=k+".npz", role="train", status="review", is_pilot=False,
          fruit_id=fid, week=week, image_sha256=pin(row["image_sha256"]), support=refs)
    match(row, key=k, path=k+".npz", fold=3, cutoff=10, role="train", is_pilot=False,
          status="review", time_verified=False, revision=changed, weights_sha256=WEIGHT_SHA256,
          support=refs, support_max_week=max(x["week"] for x in refs), latest_input_week=week,
          config_sha256=versions[origin], source_config_sha256=versions[OLD],
          source_feature_sha256=pin(original["sha256"]), source_mask_sha256=pin(before["mask_sha256"]))
    for entry, check in ((original, before), (row, after)):
        require(type(entry["valid_patches"]) is int and 0 < entry["valid_patches"] <= 5120,
                "Invalid usable patch count")
        match(check, key=k, feature_sha256=pin(entry["sha256"]),
              valid_patches=entry["valid_patches"], background_invariant=True)
    match(after, config_sha256=versions[origin], origin=origin, mask_sha256=pin(row["mask_sha256"]))
    require((row["sha256"] != row["source_feature_sha256"]) == changed
            and (row["mask_sha256"] != row["source_mask_sha256"]) == changed
            and (changed or original["valid_patches"] == row["valid_patches"]),
            "Reuse or revision mismatch")
    return origin


def audit(folder, receipt_pin, scope, frozen, *, masks=False, npz=None):
    """Recheck existing evidence. The optional cache must already be authorized for reading."""
    receipt = document(folder/"handoff.json", receipt_pin)
    match(receipt, schema="a2-f3-review-v1", ready=0, status="review", training_allowed=False,
          publication_allowed=False, fold=3, cutoff=10)
    mixed = receipt["mixed"]
    match(mixed, approved=False)
    path = folder/"fold_3"
    require(not (path/"index.json").exists() and not (folder/"manifest.json").exists(),
            "Keep candidate evidence separate from releases")
    review = document(path/"review.json", mixed["review_sha256"])
    parent = document(path/"source.json", receipt["source_sha256"])
    match(review, source_index_sha256=receipt["source_sha256"], groups_sha256=scope.groups_sha256,
          allowlist_sha256=scope.digest, frozen_sha256=scope.frozen_sha256)
    versions = configurations(parent, review, mixed["configs"])
    prior, current = keyed(parent["entries"]), keyed(review["entries"])
    require(len(current) == 922 and prior.keys() == current.keys() == scope.permitted
            and scope.fold == 3 and scope.cutoff == 10, "Wrong F3 development set")

    def checks(label, index_pin):
        qc = document(folder/(label+".json"), receipt[label+"_sha256"])
        match(qc, index_sha256=index_pin)
        result = by_key(qc["rows"], lambda x: x["key"])
        require(set(result) == {w+"__"+f for f, w in current}, "Incomplete QC")
        return result

    before = checks("source_checks", receipt["source_sha256"])
    after = checks("review_checks", mixed["review_sha256"])
    counts, refs = Counter(), Counter()
    for (fid, w), row in current.items():
        k = w+"__"+fid
        support = support_keys(frozen, 3, 10, fid, w)
        expected = [dict(week=a, fruit_id=b) for a, b in (s.split("__") for s in support)]
        origin = frame(row, prior[fid, w], before[k], after[k], versions, expected)
        counts[origin] += 1
        refs[origin] += len(expected)
        if masks:
            read(path/"masks"/(k+".png"), row["mask_sha256"])
            if origin == NEW:
                read(folder/"prior_masks"/(k+".png"), row["source_mask_sha256"])
        if npz is not None:
            check_npz(read(npz/row["path"], row["sha256"]), row, 3, versions[origin])
    require(counts == {OLD: 640, NEW: 282} and refs == {OLD: 2838, NEW: 1536},
            "Unexpected F3 split or support counts")
    return dict(status="review", ready=0, frames=len(current), origins=counts,
                support_references=refs, masks_verified=len(current) if masks else 0,
                prior_masks_verified=counts[NEW] if masks else 0,
                npz_verified=len(current) if npz is not None else 0,
                training_allowed=False, publication_allowed=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--handoff", nargs=2, required=True, metavar=("DIR", "RECEIPT_SHA256"))
    cli.add_argument("--masks", action="store_true")
    cli.add_argument("--npz", type=Path)
    args = cli.parse_args()
    scope = load_scope(ROOT, args.policy, fold=3, cutoff=10)
    frozen = document(ROOT/"local/a1/frozen.json", scope.frozen_sha256)
    folder, digest = args.handoff
    print(json.dumps(audit(Path(folder), digest, scope, frozen, masks=args.masks, npz=args.npz)))


if __name__ == "__main__":
    main()
