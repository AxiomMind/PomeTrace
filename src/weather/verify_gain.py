"""Audit one frozen D2 suite in place. Output contains aggregated metrics only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from tools.c_weather_plan import (digest as plan_digest, reconstruct, supervision_keys,
                                  validate_coverage, window_digests)

from .ablation import ablations
from .gain import CORE, CORE_PAIRS, CONTRASTS, SEEDS, VARIANTS, paired, require, scores, sensitivity, staged_pairs

FOLDS = list(range(1,6))
D_PAIRS = set(CONTRASTS)-{("weather_shuffle","calendar")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj)==len(pairs),"duplicate JSON key")
    return obj


def read(p):
    return json.loads(p.read_bytes(),object_pairs_hook=unique)


def lines(path):
    for line in path.read_bytes().splitlines():
        if line.strip():
            yield json.loads(line,object_pairs_hook=unique)


def same(a,b):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),"different metric keys")
        for k,v in a.items():
            same(v,b[k])
    elif isinstance(a,list):
        require(isinstance(b,list) and len(a)==len(b),"different list sizes")
        for x,z in zip(a,b):
            same(x,z)
    elif isinstance(a,float):
        require(type(b) in (int,float) and np.isfinite(b) and abs(a-b)<1e-10,"metric mismatch")
    else:
        require(a==b and type(a)==type(b),"value mismatch")


def permitted(data,groups,labels):
    meta = read(data/"manifest.json")
    require(not meta.get("feature_release_pending") and not meta.get("label_grant_sha256"),
            "label-only and inner-fold grants cannot authorize outer runs")
    require(meta["version"]==data.name and meta.get("synthetic_bank") is False
            and all(meta.get(k) is True for k in
                    ("training_allowed","policies_confirmed","reviewed","fold_isolation_checked")),
            "D input permissions not confirmed")
    pilot = {r["fruit_id"] for r in labels if r["co_review"] is not None}
    valid = {(r["fruit_id"],r["week"]) for r in labels
             if r["fruit_id"] not in pilot and r["week"]<="week_10"}
    require(set(meta["policies"])=={"original.json","candidate.json"},"expected both policies")
    sets = []
    for name,pin in meta["policies"].items():
        require(digest(data/name)==pin,"policy digest")
        doc = read(data/name)
        require(set(doc)=={"allowed","version","groups"} and doc["version"]=="B1-holdout-v1"
                and doc["groups"]==groups and all(type(t) is int for g in doc["groups"] for t in g),
                "policy mismatch")
        raw = []
        for fid,weeks in doc["allowed"].items():
            require(isinstance(weeks,list) and weeks,"empty policy entry")
            raw.extend((fid,w) for w in weeks)
        require(len(set(raw))==len(raw) and set(raw)<=valid,"unauthorized key")
        sets.append(set(raw))
    require(sets[0]!=sets[1] and sets[0]&sets[1],"invalid permission intersection")
    history = sets[0]&sets[1]
    supervision = supervision_keys(history,meta)
    train = data/"train.jsonl"
    require(digest(train)==meta.get("train_sha256"),"training file digest mismatch")
    seen = set()
    for r in lines(train):
        k = r["fruit_id"],r["week"]
        require(r.get("reviewed") is True and r.get("training_allowed") is True
                and k in supervision and k not in seen,"unapproved or repeated training key")
        require(type(r.get("stage")) is int and r["stage"] in (-1,0,1,2)
                and type(r.get("scratch",-1)) is int and r.get("scratch",-1) in (-1,0,1),
                "invalid training code")
        seen.add(k)
    require(seen==supervision,"incomplete training keys")
    return history,supervision


def experiment(lock, *, staged=False):
    """Partial outer suites require an explicit, separately labelled audit."""
    suite = lock.get("suite","standard")
    require(suite in ("core","standard"),"unknown D suite")
    core = suite=="core"
    variants = CORE if core else VARIANTS
    if staged:
        require(not core and lock.get("suite")=="standard", "expected D2 --variants lock")
        staged_pairs(lock["variants"])
        variants = set(lock["variants"])
    flexible = core or staged
    require(lock["folds"] in ([1],FOLDS) if flexible else lock["folds"]==FOLDS,
            "expected a separate outer F1 or the complete five folds")
    require(lock["seeds"] in ([17],list(SEEDS)) if flexible else lock["seeds"]==list(SEEDS),
            "unexpected seed plan")
    require(all(type(x) is int for x in lock["folds"]+lock["seeds"])
            and len(lock["variants"])==len(variants) and set(lock["variants"])==set(variants),
            "unexpected folds or models")
    return core


def check_run(root,folder,mode,pred_pin,*,staged=False):
    require(not (folder/"inner_predictions.json").exists() and not (folder/"inner_config.json").exists(),
            "inner validation is not an outer backtest")
    lock = read(folder/"config.json")
    cfg_hash = digest(folder/"config.json")
    if mode=="real":
        require(not (folder/"simulation.json").exists(),"mock record cannot be scored as real")
        require(isinstance(pred_pin,str) and re.fullmatch("[a-fA-F0-9]{64}",pred_pin)
                and pred_pin.lower()==digest(folder/"predictions.json"),"independent frozen run digest required")
    experiment(lock,staged=staged)
    pred = read(folder/"predictions.json")
    require(pred["config"]==cfg_hash and mode==lock["mode"] and lock["limit"]==0
            and all(type(v) is int for v in [lock["limit"],
                                              lock["epochs"],lock["batch"]])
            and type(lock["lr"]) in (int,float) and np.isfinite(lock["lr"])
            and lock["epochs"]>0 and lock["batch"]>0 and lock["lr"]>0,"unexpected experiment")
    version = lock["version"]
    require(re.fullmatch("[a-zA-Z0-9_-]+",version) and (mode=="smoke")==(version=="synthetic")
            and version!="b2-interface-only","unapproved version")
    data = root/"local/d2/inputs"/version
    required = {"protocol/"+n for n in ("folds.json","test_joint.jsonl","train_joint.jsonl",
                                        "targets_11_14.jsonl","labels_template.jsonl")}
    required.update(["src/weather/history.py","local/weather_all.jsonl"])
    required.update(str(p.relative_to(root).as_posix()) for p in (root/"src/forecast").glob("*.py"))
    require("src/forecast/d2.py" in required,"D checkout missing")
    if mode=="real":
        required.update(f"local/d2/inputs/{version}/{n}" for n in
                        ("manifest.json","original.json","candidate.json","train.jsonl"))
    require(set(lock["hashes"])==required,"D input inventory changed")
    for name in required:
        require(digest(root/name)==lock["hashes"][name],"D inputs or code changed")
    expected = {}
    for f in lock["folds"]:
        done = read(folder/f"fold{f}/complete.json")
        names = {f"fold{f}/seed{s}/{v}.npz" for s in lock["seeds"] for v in lock["variants"]}
        require(done["config"]==cfg_hash and set(done["files"])==names,"incomplete fold")
        expected.update(done["files"])
    require(expected==pred["files"],"fold records disagree with frozen files")
    for name,pin in expected.items():
        require(digest(folder/name)==pin,"prediction bytes changed")
    return lock,data


def cohort(root, mode, data, simulated_subset, cfg, folder):
    proto = root/"protocol"
    groups = read(proto/"folds.json")
    require(groups==read(Path(__file__).resolve().parents[2]/"protocol/folds.json")
            and len(groups)==5 and sorted(sum(groups,[]))==list(range(1,11)),"wrong fold assignment")
    labels = list(lines(proto/"labels_template.jsonl"))
    known = {(r["fruit_id"],r["week"]) for r in labels}
    require(len(known)==len(labels),"duplicated protocol image")
    targets = {r["fruit_id"] for r in lines(proto/"targets_11_14.jsonl")}
    require(len(targets)==17 and not targets.intersection(fid for fid,_ in known),"target overlap")
    keys = supervision = None
    if mode=="real":
        require(not simulated_subset,"mock scope cannot score real predictions")
        keys,supervision = permitted(data,groups,labels)
    elif simulated_subset:
        mock = read(root/"local/mock_scope.json")
        require(mock["mode"]=="smoke" and type(mock["omitted"]) is int and mock["omitted"] in range(1,11),
                "expected synthetic key subset")
        keys = set(map(tuple,mock["keys"]))
        pilot = {r["fruit_id"] for r in labels if r["co_review"] is not None}
        require(len(keys)==len(mock["keys"]) and keys<=known and
                all(w<="week_10" and fid not in pilot for fid,w in keys),"invalid simulation")
        if mock.get("api")=="plan_folds" or (folder/"simulation.json").is_file():
            same(dict(mode="smoke",scope_sha256=plan_digest(mock),plan_calls=2),
                 read(folder/"simulation.json"))
    test = list(lines(proto/"test_joint.jsonl"))
    require(len({r["fruit_id"] for r in test})==len(test)==183,"test protocol incomplete")
    selected = []
    for row in test:
        fid,fold = row["fruit_id"],row["fold"]
        history = [(fid,f"week_{t:02}") for t in range(8,11)]
        future = [f"week_{t}" if (fid,f"week_{t}") in known else None for t in range(11,15)]
        require(type(fold) is int and fold in FOLDS and type(row["tree"]) is int
                and row["tree"]==int(fid.split("_")[0])
                and row["tree"] in groups[fold-1] and row["origin"]=="week_10"
                and row["history"]==[w for _,w in history] and set(history)<=known
                and row["target_weeks"]==future and any(future),"invalid horizon or tree")
        if keys is None or set(history)<=keys:
            selected.append(row)
    train = list(lines(proto/"train_joint.jsonl"))
    require(len(train)==1296,"incomplete training protocol")
    for r in train:
        fid = r["fruit_id"]
        t = int(r["origin"][-2:])
        future = [f"week_{i:02}" if i<=10 and (fid,f"week_{i:02}") in known else None
                  for i in range(t+1,t+5)]
        require(r["target_weeks"]==future and all((fid,w) in known for w in r["history"]),
                "incorrect training mask or missing history")
    folds = cfg["folds"]
    require(not simulated_subset or folds==FOLDS,"mock subset requires the full five-fold protocol")
    splits,coverage,overview = reconstruct(groups,train,test,keys,supervision=supervision,
                                           first_only=folds==[1])
    if mode=="real":
        # Fail before opening the score labels if the real lock has missing or
        # inconsistent role counts (including trees with zero eligible windows).
        validate_coverage(cfg.get("tree_windows"),coverage)
        require(cfg.get("window_digests")==window_digests(splits),
                "window identities changed despite role totals")
    elif simulated_subset:
        if "api" in mock:
            validate_coverage(mock.get("tree_windows"),coverage)
            same(overview,mock["counts"])
        same([f[k] for k in ("training","held") for f in overview["folds"]],mock["sizes"])
        require(set(range(1,11))-{r["tree"] for r in selected}=={mock["omitted"]},
                "wrong omitted tree")
    rows = [r for f in folds for r in selected if r["fold"]==f]
    require(rows==[r for f in folds for r in splits[f][1]],"changed evaluation order")
    require({r["fold"] for r in rows}==set(folds),"empty fold")
    return rows,overview,({f for f,_ in supervision} if supervision is not None else None)


def truth_matrix(rows,mode,data,truth_pin,*,pred_pin=None,approved_fruits=None,scoring_pin=None):
    require(mode in ("real","smoke"),"Unknown evaluation mode")
    if mode=="smoke":
        require(scoring_pin is None and approved_fruits is None,"no real scoring scope in smoke mode")
        def label(fid,w):
            raw = sha256(f"stage|{fid}|{w}".encode()).digest()
            return int.from_bytes(raw[:8],"little")%3
        truth_id = "SYNTHETIC_ONLY"
    else:
        require(isinstance(truth_pin,str) and re.fullmatch("[a-fA-F0-9]{64}",truth_pin),
                "independent locked score-label digest required")
        require(isinstance(pred_pin,str) and re.fullmatch("[a-fA-F0-9]{64}",pred_pin)
                and approved_fruits,"frozen predictions and supervision required")
        grant = data/"scoring.json"
        if scoring_pin is not None:
            require(isinstance(scoring_pin,str) and scoring_pin.lower()==digest(grant),
                    "independent scoring approval digest differs")
        permit = read(grant)
        require(permit.get("version")==data.name and permit.get("scoring_allowed") is True
                and permit.get("predictions_sha256")==pred_pin.lower()
                and permit.get("outer_sha256")==truth_pin.lower(),
                "missing scoring approval for these predictions and labels")
        possible = {(r["fruit_id"],w) for r in rows if r["fruit_id"] in approved_fruits
                    for w in r["target_weeks"] if w is not None}
        file = data/"outer.jsonl"
        truth_id = digest(file)
        require(truth_pin.lower()==truth_id,"independent locked score-label digest required")
        values = {}
        for x in lines(file):
            k = (x["fruit_id"],x["week"])
            require(x.get("reviewed") is True and x.get("scoring_allowed") is True
                    and k in possible and k not in values and k[1] in
                    ("week_11","week_12","week_13","week_14")
                    and type(x.get("stage")) is int and x["stage"] in (0,1,2)
                    and type(x.get("scratch",-1)) is int and x.get("scratch",-1) in (-1,0,1),
                    "bad scoring truth")
            values[k] = x["stage"]
        require(values and plan_digest(sorted(values))==permit.get("scoring_keys_sha256"),
                "incorrect or empty scoring key set")
        def label(fid,w):
            return values.get((fid,w),-1)
    y = np.array([[label(r["fruit_id"],w) if w else -1 for w in r["target_weeks"]] for r in rows])
    return y,truth_id


def compare_paired(path,mode,table,*,pairs=D_PAIRS):
    expected = {(r["model"],r["reference"],r["horizon"]):r for r in table
                if (r["model"],r["reference"]) in pairs}
    with path.open(encoding="utf-8-sig",newline="") as f:
        report = csv.DictReader(f)
        require(report.fieldnames==["mode","model","reference","horizon","delta_macro_f1",
                                    "lo95","hi95","valid","draws"],"unexpected paired table")
        for row in report:
            key = (row["model"],row["reference"],int(row["horizon"]))
            require(row["mode"]==mode and key in expected,"unpaired or repeated contrast")
            item = expected.pop(key)
            for col in ("delta_macro_f1","lo95","hi95"):
                same(item[col],float(row[col]) if row[col] else None)
            for col in ("draws","valid"):
                same(item[col],int(row[col]))
    require(not expected,"missing contrast")


def verify(root,run,mode,*,simulated_subset=False,pred_pin=None,truth_pin=None,scoring_pin=None,
           staged=False):
    require(mode in ("real","smoke") and re.fullmatch("[A-Za-z0-9_-]+",run),"bad mode or run")
    folder = root/"local/d2/runs"/run
    cfg,data = check_run(root,folder,mode,pred_pin,staged=staged)
    core = cfg.get("suite")=="core"
    seeds,models = cfg["seeds"],cfg["variants"]
    rows,overview,approved = cohort(root,mode,data,simulated_subset,cfg,folder)
    y,truth = truth_matrix(rows,mode,data,truth_pin,pred_pin=pred_pin,
                           approved_fruits=approved,scoring_pin=scoring_pin)
    trees = np.array([r["tree"] for r in rows])
    original = read(folder/"scores.json")
    count = len(cfg["folds"])*len(seeds)*len(models)
    require(original["mode"]==mode and original["truth"]==truth and len(original["results"])==count,
            "different score inputs")
    probabilities = {s:{v:[] for v in models} for s in seeds}
    folds = []
    for f in cfg["folds"]:
        test = [r for r in rows if r["fold"]==f]
        yy = y[[r["fold"]==f for r in rows]]
        require((yy>=0).any(),"fold has no approved score labels")
        folds.append(dict(fold=f,trees=len({r["tree"] for r in test}),rows=len(test),
                          valid=(yy>=0).sum(0).tolist()))
        for seed in seeds:
            for v in models:
                name = f"fold{f}/seed{seed}/{v}"
                with np.load(folder/(name+".npz"),allow_pickle=False) as z:
                    require(set(z.files)=={"fruit_id","origin","prob"} and
                            all(z[k].tolist()==[r[k] for r in test] for k in ("fruit_id","origin")),
                            "wrong or misordered held predictions")
                    p = z["prob"]
                same(scores(yy,p),original["results"][name])
                probabilities[seed][v].append(p)
    by_seed = {s:{v:np.concatenate(parts) for v,parts in models.items()}
               for s,models in probabilities.items()}
    audit_pooled = []
    comparisons = staged_pairs(models) if staged else (CORE_PAIRS if core else CONTRASTS)
    point,table = paired(y,by_seed,trees,audit_pooled=audit_pooled,core=core,staged=staged,
                         draws=0 if cfg["folds"]==[1] else 5000,
                         contrasts=comparisons)
    verified_pairs = 0
    if staged:
        # The upstream D3 analysis only supports its full and core suites.
        # Never relabel our partial recomputation as a D-verified ensemble.
        require(not any((folder/name).exists() for name in ("paired.csv","ensemble.json")),
                "unexpected pooled artifacts in a staged run")
    elif cfg["folds"]==FOLDS:
        expected_pairs = set(CORE_PAIRS) if core else D_PAIRS
        compare_paired(folder/"paired.csv",mode,audit_pooled,pairs=expected_pairs)
        verified_pairs = 4*len(expected_pairs)
        ensemble = read(folder/"ensemble.json")
        require(ensemble["mode"]==mode and ensemble["n_trees"]==len(set(trees)),"tree count mismatch")
        if core:
            same(seeds,ensemble["seeds"])
        same(point,ensemble["scores"])
    if core or staged:
        # The legacy factorial analysis needs all ten variants and three seeds.
        arms,extra = [],[]
    else:
        extra = sensitivity(y,by_seed,trees)
        arms = ablations(y,by_seed,trees)
        for row in table:
            match = next(r for r in arms if (r["horizon"],r["a"],r["b"],r["c"]) ==
                         (row["horizon"],row["model"],row["reference"],None))
            for k in ("n","trees","all_trees","missing","delta_macro_f1","draws"):
                same(row[k],match[k])
            for k in ("lo95","hi95","valid"):
                same(row[k],match[k])
                same(row["active"][k],match["active_"+k])
            same(row["stable_interval"],match["state"]=="report_interval")
        for r in extra:
            ref = next(z for z in table if all(r[k]==z[k] for k in ("horizon","model","reference")))
            same(r["delta_macro_f1"],ref["delta_macro_f1"])
            same(r["n"],ref["n"])
            same(r["trees"],ref["trees"])
    audit = {}
    if staged:
        audit.update(active_trees=[len(set(trees[y[:,h]>=0])) for h in range(4)])
    if mode=="real":
        audit.update(scoring_sha256=digest(data/"scoring.json"),
                     scored_fruits=int(np.any(y>=0,axis=1).sum()),
                     scored_keys=int((y>=0).sum()),scoring_pin_checked=scoring_pin is not None)
    return dict(mode=mode,simulation=mode=="smoke",seeds=seeds,epochs=cfg["epochs"],batch=cfg["batch"],
                suite="staged" if staged else cfg.get("suite","standard"),
                scope="first_outer" if cfg["folds"]==[1] else "five_outer",
                trees=len(set(trees)),folds=folds,n=len(y),files=count,d_paired_verified=verified_pairs,
                scores=point,contrasts=table,sensitivity=extra,ablations=arms,window_counts=overview,
                config_sha256=digest(folder/"config.json"),truth_sha256=truth if mode=="real" else None,
                predictions_sha256=digest(folder/"predictions.json"),**audit)


def export(result,out):
    out.mkdir(exist_ok=True,parents=True)
    (out/"gain.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),
                                encoding="utf8")
    for key in ("sensitivity","ablations"):
        if not result[key]:
            continue
        with (out/(key+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
            rows = result[key]
            writer = csv.DictWriter(fp,fieldnames=["mode",*rows[0].keys()])
            writer.writeheader()
            writer.writerows(dict(mode=result["mode"],**row) for row in rows)
    with (out/"paired-audit.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["mode","model","reference","horizon","week","n","missing","trees","all_trees",
                         "n0","n1","n2","macro_f1","reference_f1","delta_macro_f1","lo95","hi95",
                         "valid","draws","active_lo95","active_hi95","active_valid","stable_interval",
                         *(f"delta_seed{s}" for s in result["seeds"])])
        for r in result["contrasts"]:
            writer.writerow([result["mode"],*[r[k] for k in
                ("model","reference","horizon","week","n","missing","trees","all_trees")],
                *r["support"],*[r[k] for k in
                ("macro_f1","reference_f1","delta_macro_f1","lo95","hi95","valid","draws")],
                *[r["active"][k] for k in ("lo95","hi95","valid")],r["stable_interval"],*r["seed_delta"]])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout",type=Path)
    cli.add_argument("run")
    cli.add_argument("--mode",choices=("smoke","real"),required=True)
    cli.add_argument("--simulated-subset",action="store_true")
    cli.add_argument("--staged",action="store_true",help="audit one frozen D2 --variants batch")
    cli.add_argument("--table5",action="store_true",help="also render aggregate Task 2 table and figure")
    cli.add_argument("--predictions-sha256")
    cli.add_argument("--truth-sha256")
    cli.add_argument("--scoring-sha256",help="independent digest of the scoring approval if supplied")
    a = cli.parse_args()
    result = verify(a.checkout.resolve(),a.run,a.mode,simulated_subset=a.simulated_subset,staged=a.staged,
                    pred_pin=a.predictions_sha256,truth_pin=a.truth_sha256,scoring_pin=a.scoring_sha256)
    out = Path("local")/"gain"/a.mode/a.run/result["predictions_sha256"][:16]
    export(result,out)
    if a.table5:
        if result["suite"]=="staged":
            from .staged_report import render
        elif result["suite"]=="core":
            from .core_report import render
        else:
            from .gain_figure import render
        render(result,out)
    print({k:result[k] for k in ("mode","trees","n","files","epochs","d_paired_verified")})
