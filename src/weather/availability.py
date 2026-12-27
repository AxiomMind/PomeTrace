"""Check forecast-time metadata, without using any disease labels or future observations."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .history import FIELDS, WeatherHistory, window_keys, week_number


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    for line in path.read_bytes().splitlines():
        yield json.loads(line)


def audit(root):
    protocol,local = root/"protocol",root/"local"
    weather = WeatherHistory(local/"weather_all.jsonl")
    test = list(read(protocol/"test_joint.jsonl"))
    goals = list(read(protocol/"targets_11_14.jsonl"))
    fruits = sorted({r["fruit_id"] for r in goals})
    require(len(goals)==68 and len(fruits)==17 and
            {(r["fruit_id"],r["week"]) for r in goals}==
            {(fid,f"week_{t}") for fid in fruits for t in range(11,15)},"target mismatch")
    require(len({r["fruit_id"] for r in test})==len(test)==183 and
            not set(fruits).intersection(r["fruit_id"] for r in test),"cohort mismatch")
    inference = [dict(fruit_id=fid,origin="week_10",history=["week_08","week_09","week_10"])
                 for fid in fruits]
    result = {"fields":list(FIELDS),"cutoff":10,"weeks":[8,9,10]}
    for name,file,batch in [("D2_protocol","attachment1_index",test),
                            ("D3_target_history","history_01_10",inference)]:
        require(all(r["origin"]=="week_10" for r in batch),"not at week 10")
        photos = {}
        for r in read(local/(file+".jsonl")):
            w = week_number(r["week"])
            if 8<=w<=10:
                key = r["fruit_id"],w
                require(key not in photos,"duplicate fruit-week")
                photos[key]=r
        x,mask = weather.batch(batch)
        require(x.shape==(len(batch),3,4) and np.array_equal(mask,np.isnan(x)),"bad weather shape")
        for i,r in enumerate(batch):
            times = []
            for j,k in enumerate(window_keys(r,10)):
                p = photos[k]
                m = p["weather"]
                require(p["readable"] is True and p["exif_matches"] is True and
                        (m["fruit_id"],week_number(m["week"]))==k,"photo link mismatch")
                obs = datetime.strptime(m["date"]+" "+m["time"],"%Y-%m-%d %H:%M:%S")
                require(obs==datetime.strptime(p["exif"],"%Y:%m:%d %H:%M:%S"),"timestamp mismatch")
                times.append(obs)
                np.testing.assert_array_equal(x[i,j],np.array([m[f] for f in FIELDS],dtype=np.float32))
            require(times[0]<times[1]<times[2],"out-of-order photo times")
        result[name] = dict(windows=len(batch),keys=3*len(batch),shape=list(x.shape),
                          missing=mask.sum((0,1)).tolist(),
                          distinct_per_week=[len(np.unique(x[:,j],axis=0)) for j in range(3)])
    try:
        weather.batch([dict(inference[0],origin="week_11",history=["week_09","week_10","week_11"])])
    except ValueError:
        return result
    raise ValueError("Future weather accepted")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.root),ensure_ascii=False,indent=2))
