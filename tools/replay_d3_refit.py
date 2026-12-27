"""Replay a nine-tree mock D3 refit on CPU with paired generated joint frames.

Only consumes a simulate_d_gain smoke folder. All caches, weights and workbooks
are temporary. D3's real admission path is never invoked or certified here.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from c_weather_plan import check_replay_config, digest, require, synthetic_plan, validate_coverage, window
from check_d3_contract import pin, workbook
from simulate_d_gain import cohort, prepare


def read(path):
    return json.loads(path.read_bytes())


def stage_simulation(source, temp):
    run = source/"local/d2/runs/sim9"
    cfg = read(run/"config.json")
    check_replay_config(cfg)
    scope = read(source/"local/mock_scope.json")
    marker = read(run/"simulation.json")
    require(marker==dict(mode="smoke",scope_sha256=digest(scope),plan_calls=2)
            and scope["mode"]=="smoke" and scope["api"]=="plan_folds","Wrong synthetic scope")
    # Recreate the seeded weather from protocol keys. Copy no local weather,
    # permission files, trained models, labels or joint data from the input.
    template = prepare(source,temp)
    sys.path.insert(0,str(temp))
    from src.forecast import d2, d2_scope, d2_data, d3, protocol
    require(d2.ROOT.resolve()==d3.ROOT.resolve()==temp,"Unexpected D import path")
    d3.validate_plan(cfg)
    require(cfg==d2.config(argparse.Namespace(**cfg),None),"Synthetic D code or weather mismatch")
    groups,train,test,keys = protocol.load_protocol()
    allowed = cohort(groups,train,test,template,scope["omitted"],
                     scope["sizes"] if scope["matched_counts"] else None)
    require(sorted(allowed)==[tuple(k) for k in scope["keys"]],"Unexpected mock membership")
    splits,coverage,counts = synthetic_plan(d2,d2_scope,groups,train,test,range(1,6),allowed)
    validate_coverage(scope["tree_windows"],coverage)
    require(counts==scope["counts"],"Wrong simulation counts")
    rows = [r for r in train if window(r,True,groups)[1]<=allowed]
    held = [r for r in test if window(r,False,groups)[1]<=allowed]
    target = [dict(fruit_id=f,origin="week_10",history=["week_08","week_09","week_10"])
              for f in sorted({k["fruit_id"] for k in keys})]
    require(len({r["tree"] for r in rows})==9 and len(rows)==counts["training_windows"]
            and counts["trees"]==9 and len(held)==counts["held_windows"]
            and len(target)==17 and not {r["fruit_id"] for r in target}&{r["fruit_id"] for r in rows},
            "Refit or target cohort mismatch")
    frozen = read(run/"predictions.json")
    paths = {f"fold{f}/seed{s}/{v}.npz" for f in range(1,6) for s in d2.SEEDS for v in d2.ALL}
    require(len(paths)==150 and set(frozen["files"])==paths,"Incomplete D2 smoke input")
    for name in ("control","joint"):
        out = d2.BASE/"runs"/name
        for rel in ("config.json","predictions.json",*sorted(paths)):
            dest = out/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(run/rel,dest)
    return d2,d2_data,d3,groups,rows,held,keys,target,splits,cfg


def joint_frames(cache,rows,target,d3,api):
    paths = []
    xy = np.array([[i,0,2*i,3*i] for i in range(4)])
    for row in rows+target:
        fid,origin = row["fruit_id"],row["origin"]
        for week in row["history"]:
            data = api.load_frame(None,0,origin,fid,week,True,"synthetic")
            file = cache/"fold_0"/origin/f"{fid}__{week}.npz"
            file.parent.mkdir(parents=True,exist_ok=True)
            with file.open("xb") as fp:
                np.savez(fp,held_fold=0,origin=origin,week=week,fruit_id=fid,version="synthetic",
                         support_max_week=1,normal_max_week=int(week[-2:]),patch=data[:,:-1],
                         residual=data[:,-1:],keep=np.ones(4,bool),xy=xy,residual_xy=xy)
            paths.append(file)
    require(len(set(paths))==3*(len(rows)+17),"Duplicate origin frame")
    # Test only the joint-frame contract on ephemeral fixtures. No approval file is created.
    meta = dict(refit_approved=True,refit_layout="joint_npz",final_variant="full")
    d3.check_refit_cache(cache,meta,rows,target)
    return {p:pin(p) for p in paths}


def replay(source,temp):
    d2,api,d3,groups,rows,held,keys,target,splits,cfg = stage_simulation(source,temp)
    cache = temp/"generated"
    pins = joint_frames(cache,rows,target,d3,api)
    known = {(r["fruit_id"],w) for r in rows for w in r["history"]}
    print("Synthetic only",len(rows),"windows",len(pins),"joint frames",flush=True)

    def plan(folds,data):
        require(list(folds)==list(splits) and data is None,"No real scoring or partial plan")
        return splits,{}

    def run(name,resume=False):
        directory = d2.BASE/"runs"/name/"refit"
        require(directory.exists()==resume,"Unexpected checkpoint")
        seen = []
        def dataset(batch,met,fold,seed,variant,root,version,labels=None):
            require(fold==0 and root is None and version=="synthetic" and variant=="full",
                    "Unexpected model or source")
            fitting = labels is not None
            require((batch==rows and labels==api.fixtures(rows)) if fitting else batch==target,
                    "Wrong fitting or inference role")
            seen.append((seed,fitting))
            return api.Windows(batch,met,fold,seed,variant,
                               cache if name=="joint" else None,version,labels)

        if name=="joint":
            require(all(pin(p)==v for p,v in pins.items()),"Generated joint data changed")
        # Inject only the synthetic membership and the source of the paired
        # visuals. Use D's actual scoring, batching, training and prediction.
        with patch.object(d2,"plan_folds",plan), patch.object(d3,"Windows",dataset), \
                patch.object(d3,"load_protocol",return_value=(groups,rows,held,keys)):
            if name=="joint" and not resume and cfg["epochs"]>1:
                # D's trainer allows a controlled stop at an epoch boundary.
                # No workbook or full-model receipt may be issued after this stop.
                class Paused(Exception):
                    pass

                def pause(dataset,folder,device,**options):
                    d2.train(dataset,folder,device,until=1,**options)
                    require(len(read(folder/"loss.json"))==1 and (folder/"last.pt").is_file(),
                            "Did not save a partial checkpoint")
                    raise Paused()

                with patch.object(d3,"train",pause):
                    try:
                        d3.refit(name)
                    except Paused:
                        require(seen==[(17,True)] and not (directory/"receipt.json").exists()
                                and not (directory/"forecast.npz").exists()
                                and not (directory/"SIMULATED-result3.xlsx").exists(),
                                "Partial run incorrectly considered complete")
                    else:
                        raise ValueError("Expected a deliberate pause")
                seen.clear()
                require(all(pin(p)==v for p,v in pins.items()),"Joint data changed before resume")
            d3.refit(name)
        require(seen==[(s,fit) for s in (17,29,43) for fit in (True,False)],"Unexpected role order")
        receipt = read(directory/"receipt.json")
        require(receipt["windows"]==len(rows) and receipt["mode"]=="smoke","Wrong refit scope")
        with np.load(directory/"forecast.npz",allow_pickle=False) as z:
            forecast = z["prob"].copy()
        require(all(len(read(directory/str(s)/"loss.json"))==cfg["epochs"] for s in d2.SEEDS),
                "Wrong epoch count")
        if not resume:
            d3.export(name)
        info = workbook(temp,name,keys)
        return forecast,receipt["weights"],info

    control,_,c = run("control")
    joint,weights,j = run("joint")
    again,resumed,r = run("joint",True)
    require(c==j==r and weights==resumed and np.array_equal(control,joint)
            and np.array_equal(joint,again),"Control, joint input or resumption drift")
    require(not (temp/"final").exists(),"Unexpected final output")
    return dict(mode="synthetic injected scope only",trees=9,windows=len(rows),
                train_unique_history=len(known),joint_files=len(pins),inference_frames=51,
                paired_probabilities=int(joint.size),epochs=cfg["epochs"],seed_count=len(weights),
                interrupted_after_epoch=1 if cfg["epochs"]>1 else None,
                control_joint_identical=True,resume_identical=True,workbook=j)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation",type=Path)
    parser.add_argument("--out",type=Path,help="optional new aggregate JSON file")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="c-d3-") as temp:
        result = replay(args.simulation.resolve(),Path(temp).resolve()/"mock")
    text = json.dumps(result,indent=2)
    print(text)
    if args.out:
        with args.out.open("x",encoding="utf8") as fp:
            fp.write(text+"\n")
