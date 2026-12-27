"""B2 interface-only smoke, with optional D2 checkout. No labels, fitting or scoring."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

VERSION = "b2-interface-only"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(root, d2=None):
    root = root.resolve()
    policy = json.loads((root / "summary.json").read_bytes())
    check(policy["synthetic_bank"] and policy["training_allowed"] is False
          and policy["labels_used"] is False, "only for A2 v2 smoke")
    checked = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        path = (root / name).resolve()
        check(path.is_relative_to(root) and sha256(path.read_bytes()).hexdigest() == expected, name)
        checked.add(path)
    check((root / "history.npz") in checked and (root / "summary.json") in checked, "partial hashes")
    if d2:
        sys.path.insert(0, str(d2.resolve()))
        from src.forecast.d2_data import Windows, load_frame
    with np.load(root / "history.npz", allow_pickle=False) as z:
        ids = z["fruit_id"].tolist()
        seen = z["history_valid"]
        score, mask = z["residual"], z["valid"]
        check(seen.shape == (6, 3) and len(set(ids)) == len(ids) == 6, "B2 IDs")
        check(mask.shape == (6, 3, 4581) and score.shape == mask.shape+(1,), "B2 shape")
        check(np.array_equal(mask.any(-1), seen) and seen.sum(0).tolist() == [4,4,6], "B2 visible")
        check(mask.sum() == 59867 and not score[~mask].any(), "B2 padding")
        check(z["scratch"].shape == seen.shape and (z["scratch"] == -1).all(), "unexpected labels")
    files = set()
    for i, fid in enumerate(ids):
        for j in np.flatnonzero(seen[i]):
            w = f"week_{8+j:02d}"
            p = root / "d2/fold_1/week_10" / f"{fid}__{w}.npz"
            check(p.resolve().is_relative_to(root) and p in checked and p not in files, "invalid file")
            files.add(p)
            with np.load(p, allow_pickle=False) as z:
                check(z["version"].item() == VERSION and z["fruit_id"].item() == fid
                      and z["week"].item() == w and z["held_fold"].item() == 1
                      and z["origin"].item() == "week_10", "metadata mismatch")
                x, r, xy = z["patch"], z["residual"], z["xy"]
                check(z["keep"].all() and x.shape == (mask[i,j].sum(),1024)
                      and xy.shape == (len(x),4) and (np.diff(1024*xy[:,0]+xy[:,1])>0).all(), "bad shape/order")
                np.testing.assert_array_equal(xy,z["residual_xy"])
                np.testing.assert_array_equal(r,score[i,j,mask[i,j]])
                check(np.isfinite(x).all() and np.isfinite(r).all() and (r>=0).all(), "nonfinite")
            if d2:
                for flag in (False, True):
                    out = load_frame(root / "d2", 1, "week_10", fid, w, flag, VERSION)
                    np.testing.assert_array_equal(out[:,:1024], x)
                    np.testing.assert_array_equal(out[:,1024:], r if flag else np.zeros_like(r))
    check(len(files)==14 and files==set((root/"d2").rglob("*.npz")), "files mismatch")
    if d2:
        for variant in ("last", "history", "defects", "full"):
            rows = [dict(fruit_id=f,origin="week_10",history=["week_08","week_09","week_10"])
                    for f,full in zip(ids,seen.all(1)) if variant=="last" or full]
            data = Windows(rows,np.zeros((len(rows),3,4),np.float32),1,17,variant,root=root/"d2",version=VERSION)
            inputs, labels = data.batch(list(range(len(rows))), "cpu")
            check(labels is None and int(inputs["keep"].sum())==(25460 if variant=="last" else 51551), "D2")
            print(variant,tuple(inputs["patch"].shape))
    print("B2 PASS | 14 frames | 59867 blocks | synthetic bank | no training")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--d2",type=Path,help="path to trusted PomeTrace D2 checkout")
    args = p.parse_args()
    verify(args.bundle, args.d2)
