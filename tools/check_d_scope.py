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

from check_d_folds import expected, policy_test, require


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


def reconcile(protocol,d2,scope,pins,omitted,sizes):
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
    def trees(rows):
        return {r["tree"] for r in rows}
    covered = {int(fid.split("_")[0]) for fid,_ in common}
    require(covered==all_trees-{omitted},"unexpected tree coverage in permission intersection")
    all_tr = expected(train,[],common,True)
    all_te = expected(test,all_trees,common,False)
    require(trees(all_tr)==trees(all_te)==covered,"window coverage differs from key coverage")
    splits = d2.prepare_splits(train,test,range(1,6),common)
    summary = []
    for fold,hold in enumerate(groups,1):
        a,b = splits[fold]
        require(a==expected(train,hold,common,True) and b==expected(test,hold,common,False),
                "different window identities or order")
        require(trees(a)==covered-set(hold) and trees(b)==covered&set(hold),
                "missing or crossed trees")
        history = {(r["fruit_id"],w) for r in a for w in r["history"]}
        train_keys = scope.development_keys(pins,fold,10)
        require(train_keys=={k for k in common if int(k[0].split("_")[0]) not in hold}
                and history<=train_keys and max(w for _,w in history)<"week_10","wrong scale scope")
        summary.append(dict(fold=fold,train_trees=len(trees(a)),held_trees=len(trees(b)),
                            training=len(a),held=len(b),weather_scale_keys=len(history)))
    counts = [r[k] for k in ("training","held") for r in summary]
    require(sum(counts[:5])==4*len(all_tr) and sum(counts[5:])==len(all_te),
            "pooled counts do not reconcile")
    return dict(trees=len(covered),training_windows=len(all_tr),held_windows=len(all_te),
                inference_windows=len({r["fruit_id"] for r in goals}),folds=summary,
                agrees_with_supplied_counts=counts==sizes if sizes else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout",type=Path)
    cli.add_argument("--omit",type=int,choices=range(1,11),required=True)
    cli.add_argument("--counts",type=int,nargs=10)
    cli.add_argument("--original",type=Path)
    cli.add_argument("--candidate",type=Path)
    cli.add_argument("--original-sha256")
    cli.add_argument("--candidate-sha256")
    cli.add_argument("--self-test",action="store_true",help="Only read simulation created by simulate_d_gain")
    args = cli.parse_args()
    checkout = args.checkout.resolve()
    sys.path.insert(0,str(checkout))
    from src.forecast import protocol, d2, d2_scope
    require(protocol.ROOT.resolve()==checkout and hasattr(d2,"prepare_splits"),"use fixed D checkout")
    supplied = [args.original,args.candidate,args.original_sha256,args.candidate_sha256]
    with TemporaryDirectory() as temp:
        if args.self_test:
            require(not any(supplied),"do not mix real policies and self-test")
            fake = json.loads((checkout/"local/mock_scope.json").read_bytes())
            require(fake["mode"]=="smoke","requires synthetic inputs")
            labels = protocol.read_rows(checkout/"protocol/labels_template.jsonl")
            pins = policy_test(Path(temp),protocol.load_protocol()[0],set(map(tuple,fake["keys"])),
                               labels,d2_scope)
        else:
            require(all(supplied),"require two policies with independently supplied SHA-256")
            pins = [(args.original,args.original_sha256),(args.candidate,args.candidate_sha256)]
        report = reconcile(protocol,d2,d2_scope,pins,args.omit,args.counts)
    report["mode"] = "simulation" if args.self_test else "key_check_only"
    print(json.dumps(report,indent=2))
    if report["agrees_with_supplied_counts"] is False:
        raise SystemExit(1)


if __name__=="__main__":
    main()
