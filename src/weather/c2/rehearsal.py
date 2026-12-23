"""Exercise the C2 extension with an artificial panel. No handoff, labels or images are read."""
import argparse
from hashlib import sha256

import numpy as np
import pandas as pd

from .data import ROOT, FIELDS
from .stability import analyze, write


def artificial(seed=71, fruits=125, rows=1087):
    if not (9 <= fruits and 2*fruits <= rows <= 10*fruits):
        raise ValueError("Choose 2 to 10 observations per fruit")
    rng = np.random.default_rng(seed)
    times = np.arange(1, 11)
    weekly = rng.normal(size=(10,4))
    keep = np.ones((fruits,10),bool)
    # Guarantee two adjacent observations per fruit. Missing observations
    # are internal as well as at the end of a sequence.
    avail = np.arange(fruits*10).reshape(fruits,10)[:,2:].ravel()
    keep.ravel()[rng.choice(avail, 10*fruits-rows, replace=False)] = False
    data = []
    for i in range(fruits):
        tree = i%9+1
        intercept = rng.normal(0,.36)
        last = 0
        for t in times:
            z = intercept + .13*(t-5) + .61*(last-1) + rng.logistic()
            last = int(z > -1)+int(z > 1)
            if not keep[i,t-1]:
                continue
            a,b,c,d = weekly[t-1]+rng.normal(0,.55,4)
            rh = np.nan if (i+t)%53 == 0 else np.clip(70+8*b,1,99)
            data.append((f"{tree}_{9000+i}",tree,int(t),22+3*a,rh,max(0,.3+c),
                         max(0,240+60*d),last))
    return pd.DataFrame(data, columns=["fruit","tree","week",*FIELDS,"stage"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sample", action="store_true", help="fit four matched designs per factor")
    cli.add_argument("--omit-weeks", action="store_true", help="add ten deletion fits per design")
    cli.add_argument("--contrast", action="store_true", help="use an independent mock reference")
    cli.add_argument("--stratified", action="store_true", help="audit risk within week and previous stage")
    a = cli.parse_args()
    if a.contrast and not (a.sample and a.omit_weeks):
        cli.error("--contrast requires --sample --omit-weeks")
    if a.omit_weeks and not a.sample:
        cli.error("--omit-weeks requires --sample")
    frame = artificial()
    directory = ROOT/"local"/("c2_mock10_omit" if a.omit_weeks else "c2_mock10")
    directory.mkdir(parents=True, exist_ok=True)
    raw = frame.to_csv(index=False,lineterminator="\n").encode()
    source = dict(simulated=True, seed=71, panel_sha256=sha256(raw).hexdigest())
    from .readiness import coverage
    counts = coverage(frame)
    write(directory/"coverage.json", dict(source=source, **counts))
    print("Synthetic data only", counts["panel"], counts["pairs"], flush=True)
    if a.stratified:
        from .stratified import stratified
        stats = stratified(frame)
        write(directory/"SIMULATED-stratified.json",dict(mode="SIMULATED",source=source,**stats))
        print("Synthetic stratified comparisons",len(stats["terms"])*2)
    if a.sample:
        result = analyze(frame,directory,source,omit=a.omit_weeks,seed=911)
        print("Synthetic designs", len(result["fits"]),
              "excluded", sum("reason" in x for x in result["fits"].values()), flush=True)

        if a.contrast:
            from .extension import compare, comparison_csv
            from .contrast_plot import plot
            from .paper_tables import export
            ref = artificial(seed=152,fruits=20,rows=200)
            ref["fruit"] = ref.fruit.str.replace("_9","_8",regex=False)
            if set(ref.fruit)&set(frame.fruit):
                raise ValueError("Mock cohorts overlap")
            key = sha256(ref.to_csv(index=False,lineterminator="\n").encode()).hexdigest()
            pilot = analyze(ref,directory/"reference",
                            dict(simulated=True,seed=152,panel_sha256=key),omit=False,seed=2711)
            terms = compare(pilot,result)
            comparison_csv(directory/"SIMULATED-comparison.csv",terms)
            export(directory,terms,result,counts,simulated=True)
            plot(terms,directory,simulated=True)
            print("Synthetic contrasts",len(terms), "unavailable",sum("reason" in r for r in terms))


if __name__ == "__main__":
    main()
