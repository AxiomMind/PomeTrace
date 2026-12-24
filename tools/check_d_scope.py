"""D-side, read-only reconciliation of two pinned development key lists.

Run only where both policies may be inspected. No real training/score labels,
patch features, or weather measurements are needed. Stdout is aggregate only.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .c_weather_plan import reconstruct, supervision_keys, validate_coverage, require
else:
    from c_weather_plan import reconstruct, supervision_keys, validate_coverage, require


def unique(items):
    result = dict(items)
    require(len(items)==len(result),"duplicate permission field")
    return result


def read_keys(path,pin,groups,valid):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==pin,"permission file digest mismatch")
    doc = json.loads(raw,object_pairs_hook=unique)
    require(set(doc)=={"version","groups","allowed"} and doc["version"]=="B1-holdout-v1"
            and doc["groups"]==groups and isinstance(doc["allowed"],dict),"policy schema or split mismatch")
    result = set()
    for fid,weeks in doc["allowed"].items():
        require(isinstance(weeks,list) and weeks and len(weeks)==len(set(weeks)),"bad week list")
        for w in weeks:
            require((fid,w) in valid,"forbidden development key")
            result.add((fid,w))
    return result


def read_supervision(path,pin,pins,common):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==pin,"independent manifest digest mismatch")
    meta = json.loads(raw,object_pairs_hook=unique)
    require(meta.get("policies")==dict(zip(("original.json","candidate.json"),
            [p for _,p in pins],strict=True)) and meta.get("synthetic_bank") is False
            and meta.get("version")==path.parent.name and all(meta.get(k) is True for k in
              ("training_allowed","policies_confirmed","reviewed","fold_isolation_checked")),
            "expected approved D supervision manifest for both policy versions")
    return supervision_keys(common,meta)


def reconcile(protocol,scope,pins,omitted,sizes,*,manifest=None,manifest_pin=None):
    groups,train,test,goals = protocol.load_protocol()
    labels = protocol.read_rows(protocol.ROOT/"protocol/labels_template.jsonl")
    excluded = {r["fruit_id"] for r in labels if r["co_review"] is not None}
    excluded.update(r["fruit_id"] for r in goals)
    valid = {(r["fruit_id"],r["week"]) for r in labels
             if r["fruit_id"] not in excluded and r["week"]<="week_10"}
    first,second = [read_keys(path,pin,groups,valid) for path,pin in pins]
    require(first!=second,"expected distinct policy versions")
    common = first&second
    require(common and scope.development_keys(pins,None,10)==common,"wrong intersection")
    all_trees = set(range(1,11))
    covered = {int(fid.split("_")[0]) for fid,_ in common}
    require(covered==all_trees-{omitted},"unexpected tree coverage in permission intersection")
    # Scope preview never opens images, label rows, or a prediction file.
    require((manifest is None)==(manifest_pin is None),"pass both manifest and independent digest")
    supervision = None
    if manifest is not None:
        require(hasattr(scope,"supervision_subset"),"updated D role-aware preview required")
        supervision = read_supervision(manifest,manifest_pin,pins,common)
        actual = scope.preview_counts(range(1,6),pins,supervision=supervision)
    else:
        actual = scope.preview_counts(range(1,6),pins)
    parts,coverage,overview = reconstruct(groups,train,test,common,supervision=supervision)
    validate_coverage(actual,coverage)
    for fold,hold in enumerate(groups,1):
        a,b = parts[fold]
        train_trees = {r["tree"] for r in a}
        require(train_trees<=covered-set(hold) and {r["tree"] for r in b}==covered&set(hold)
                and (supervision is not None or train_trees==covered-set(hold)),
                "missing or crossed trees")
        history = {(r["fruit_id"],w) for r in a for w in r["history"]}
        train_keys = scope.development_keys(pins,fold,10)
        require(train_keys=={k for k in common if int(k[0].split("_")[0]) not in hold}
                and history<=train_keys and (supervision is None or history<=supervision),"wrong scale scope")
    counts = [r[k] for k in ("training","held") for r in overview["folds"]]
    return dict(overview,inference_windows=len({r["fruit_id"] for r in goals}),
                scope="history_baseline" if supervision is None else "approved_supervision",
                preview_matches=True,agrees_with_supplied_counts=counts==sizes if sizes else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout",type=Path)
    cli.add_argument("--omit",type=int,choices=range(1,11),required=True)
    cli.add_argument("--counts",type=int,nargs=10)
    cli.add_argument("--original",type=Path)
    cli.add_argument("--candidate",type=Path)
    cli.add_argument("--original-sha256")
    cli.add_argument("--candidate-sha256")
    cli.add_argument("--manifest",type=Path,help="D input manifest for separate whole-fruit supervision")
    cli.add_argument("--manifest-sha256",help="independent SHA-256 of the D manifest")
    cli.add_argument("--self-test",action="store_true",help="Only read simulation created by simulate_d_gain")
    args = cli.parse_args()
    checkout = args.checkout.resolve()
    sys.path.insert(0,str(checkout))
    from src.forecast import protocol, d2_scope
    require(protocol.ROOT.resolve()==checkout and hasattr(d2_scope,"preview_counts"),"use D2 with preview_counts")
    supplied = [args.original,args.candidate,args.original_sha256,args.candidate_sha256]
    with TemporaryDirectory() as temp:
        if args.self_test:
            from check_d_folds import policy_test
            require(not any(supplied) and args.manifest is None and args.manifest_sha256 is None,
                    "do not mix real policies and self-test")
            fake = json.loads((checkout/"local/mock_scope.json").read_bytes())
            require(fake["mode"]=="smoke","requires synthetic inputs")
            labels = protocol.read_rows(checkout/"protocol/labels_template.jsonl")
            pins = policy_test(Path(temp),protocol.load_protocol()[0],set(map(tuple,fake["keys"])),
                               labels,d2_scope)
        else:
            require(all(supplied),"require two policies with independently supplied SHA-256")
            pins = [(args.original,args.original_sha256),(args.candidate,args.candidate_sha256)]
        report = reconcile(protocol,d2_scope,pins,args.omit,args.counts,
                           manifest=args.manifest,manifest_pin=args.manifest_sha256)
    report["mode"] = "simulation" if args.self_test else "key_check_only"
    print(json.dumps(report,indent=2))
    if report["agrees_with_supplied_counts"] is False:
        raise SystemExit(1)


if __name__=="__main__":
    main()
