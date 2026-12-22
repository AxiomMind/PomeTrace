"""C-side synthetic checks for the integrated D2/D3 release. No actual inputs or approval files."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

if __package__:
    from .c_weather_plan import check_a1_support
else:
    from c_weather_plan import check_a1_support


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def refused(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def roles(root, tmp, groups, api):
    """Check each fold at the A2 index boundary. No image or annotation files."""
    raw = (root/"protocol/folds.json").read_bytes().replace(b"\r\n", b"\n")
    cfg = {"support_policy": "training_tree_other_fruit_through_query_week"}
    checks = 0
    open_issues = set()
    for fold, held in enumerate(groups, 1):
        tr, sup, other = sorted(set(range(1, 11))-set(held))[:3]

        def entry(t, train):
            return dict(fruit_id=f"{t}_1", week="week_08", role="train" if train else "eval",
                        training_allowed=train, evaluation_allowed=not train, is_pilot=False,
                        normal_bank_allowed=False, status="ready", sha256="0"*64,
                        path=f"week_08__{t}_1.npz",
                        support=[dict(fruit_id=f"{sup}_2", week="week_06")])

        idx = dict(schema=1, fold=fold, cutoff=10, training_allowed=True, config=cfg,
                   weights_sha256="0"*64, groups_sha256=sha256(raw).hexdigest(),
                   config_sha256=sha256(json.dumps(cfg, separators=(",", ":")).encode()).hexdigest(),
                   entries=[entry(tr, True), entry(held[0], False)])

        def load(data):
            path = tmp/"index.json"
            path.write_text(json.dumps(data), encoding="utf8")
            return api.A2Fold(tmp, fold, pin(path), for_training=True)

        require(len(load(idx).files) == 2, "Positive train/eval fixture rejected")
        # The synthetic support fruit is absent from the query index by design.
        frozen = [(f"{sup}_2", "week_06")]
        require(check_a1_support(idx["entries"],held,frozen)["references"]==2,
                "Independent A1 source rejected")
        for i, updates in (
            (0, dict(role="eval")), (1, dict(role="train")), (1, dict(training_allowed=True)),
            (0, dict(training_allowed=False)), (1, dict(evaluation_allowed=False)),
            (1, dict(normal_bank_allowed=True)), (0, dict(is_pilot=True)), (1, dict(is_pilot=True)),
            (1, dict(status="review")), (0, dict(status="review")),
            (1, dict(week="week_07", path=f"week_07__{held[0]}_1.npz")),
            (1, dict(support=[dict(fruit_id=f"{held[1]}_2", week="week_07")])),
            (0, dict(support=[dict(fruit_id=f"{tr}_1", week="week_07")])),
            (0, dict(support=[dict(fruit_id=f"{sup}_1", week="week_09")])),
        ):
            changed = deepcopy(idx)
            changed["entries"][i].update(updates)
            require(refused(lambda: load(changed)), "Unsafe A2 row accepted")
            checks += 1
        for update in (dict(training_allowed=False), dict(synthetic=True),
                       dict(purpose="verification_only"), dict(purpose="synthetic")):
            require(refused(lambda: load({**idx, **update})), "Unapproved A2 index")
            checks += 1
        # These observations distinguish what the loader verifies from what the
        # producer must still certify. No mock index may leave this temporary folder.
        if fold == 1 and not refused(lambda: load(dict(idx, fold=True))):
            open_issues.add("A2 index fold=true accepted for fold 1")
        if not refused(lambda: load(dict(idx, fold=float(fold)))):
            open_issues.add("A2 index floating fold accepted")
        unsupported = deepcopy(idx)
        unsupported["entries"][0]["support"][0]["fruit_id"] = f"{other}_1"
        require(refused(lambda: check_a1_support(unsupported["entries"],held,frozen)),
                "Substituted support not detected")
        if not refused(lambda: load(unsupported)):
            open_issues.add("Verify support against the independent frozen A1 list at release")
    for bad in (True, False, 0, 6, 1.0, "1", -1):
        require(refused(lambda: api.A2Fold(tmp, bad, "")), "Invalid held-fold argument")
        checks += 1
    return dict(folds=5, rejected=checks, independent_support_checks=5,
                rejected_support_substitutions=5, observations=sorted(open_issues))


def weather(rows, targets, api):
    """Recompute a full refit scaler. Include a constant column and missing humidity."""
    history = lambda r: [(r["fruit_id"], w) for w in r["history"]]
    a = sorted({k for r in rows for k in history(r)})
    b = sorted({k for r in targets for k in history(r)})
    require(len(b) == 51 and not set(a).intersection(b), "Target leakage")
    require(all(w < "week_10" for _, w in a), "Unknown history week")
    rng = np.random.default_rng(17)
    x = rng.normal(size=(len(a), 4))
    x[:, 2] = 1
    x[::11, 1] = np.nan
    data = dict(zip(a, x))
    data.update(zip(b, rng.normal(size=(len(b), 4))))
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd[sd == 0] = 1
    train, target = api.weather_batches(rows, targets, data)
    for block, seq in ((train, rows), (target, targets)):
        raw = np.asarray([[data[k] for k in history(r)] for r in seq])
        np.testing.assert_allclose(block, (raw-mean)/sd, atol=1e-6, equal_nan=True)
    data.update({k: np.full(4, 1e6) for k in b})
    probe, shifted = api.weather_batches(rows, targets, data)
    np.testing.assert_array_equal(train, probe)
    require(not np.array_equal(shifted, target), "Target perturbation not observed")
    return dict(refit_windows=len(rows), unique_train_history=len(a),
                target_history=len(b), target_perturbation_invariant=True)


def joint(tmp, rows, targets, d3, api):
    """Exercise fold_0 on all target histories and a training example per tree."""
    meta = dict(refit_approved=True, final_variant="full", layout="a2", refit_layout="joint_npz")
    selected = [next(r for r in rows if r["tree"] == t) for t in sorted({r["tree"] for r in rows})]
    version = "fixture-only"
    read = lambda: d3.check_refit_cache(tmp, meta, selected, targets)
    require(refused(read), "Missing independent frames accepted")
    xy = np.array([[0, 1, 10, 12], [4, 3, 21, 23]])
    count = 0
    for r in selected+targets:
        fid, origin = r["fruit_id"], r["origin"]
        for w in r["history"]:
            path = tmp/"fold_0"/origin/f"{fid}__{w}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = dict(held_fold=np.uint8(0), origin=origin, week=w, fruit_id=fid, version=version,
                         support_max_week=1, normal_max_week=int(w[-2:]),
                         patch=np.ones((2, 1024), dtype="f4"), keep=[True, False], xy=xy,
                         residual_xy=xy, residual=np.array([[.25], [.5]], "f4"))
            np.savez(path, **frame)
            x = api.load_frame(tmp, 0, origin, fid, w, True, version)
            require(x.shape == (1, 1025) and x[0, -1] == .25, "Joint frame not aligned")
            count += 1
    read()
    inputs, truth = api.Windows(targets, np.zeros((17, 3, 4), "f4"), 0, 17, "full",
                                tmp, version).batch(range(17), "cpu")
    require(truth is None and tuple(inputs["patch"].shape) == (17, 3, 1, 1025),
            "Inference role received labels or wrong input shape")
    rejected = 1
    for delta in (dict(refit_layout="a2"), dict(refit_layout=None), dict(refit_approved=False),
                  dict(final_variant="calendar"), dict(refit_approved=1)):
        require(refused(lambda: d3.check_refit_cache(tmp, {**meta, **delta}, selected, targets)),
                "Unexpected refit permission or layout")
        rejected += 1
    require(refused(lambda: d3.check_refit_cache(tmp, meta, selected, selected)), "Target overlap")
    rejected += 1
    for rel in ("index.json", "b2/index.json"):
        mixed = tmp/"fold_0"/rel
        mixed.parent.mkdir(exist_ok=True)
        mixed.write_text("{}")
        require(refused(read), "An A2/B2 index was accepted in the refit cache")
        mixed.unlink()
        rejected += 1
    def load():
        return api.load_frame(tmp, 0, origin, fid, w, True, version)
    for change in (dict(held_fold=1), dict(held_fold=False), dict(held_fold=[0]),
                   dict(support_max_week=1.0), dict(normal_max_week=True),
                   dict(normal_max_week=11), dict(support_max_week=11), dict(week="week_11"),
                   dict(version="other"), dict(fruit_id="other"), dict(origin="week_09"),
                   dict(residual_xy=xy[::-1]), dict(residual=[[np.nan],[.5]]),
                   dict(xy=xy[:, :2], residual_xy=xy[:, :2]), dict(keep=[False, False]),
                   dict(patch=np.ones((2, 1023)))):
        np.savez(path, **{**frame, **change})
        require(refused(load), "Malformed joint frame accepted")
        rejected += 1
    # Inspect the degree to which the reader relies on the released version
    # being immutable. Modifying only our temporary synthetic frame is safe.
    np.savez(path, **frame)
    previous = pin(path)
    np.savez(path, **dict(frame, residual=[[.75], [.5]]))
    require(previous != pin(path), "No mock change")
    changed = not refused(read) and not refused(load)
    return dict(valid_frames=count, target_frames=51, rejected=rejected,
                changed_content_same_identity_readable=changed)


def workbook(root, run, keys):
    """Read only an existing D smoke result. Verify 68 cells against probabilities."""
    from openpyxl import load_workbook
    require(re.fullmatch("[A-Za-z0-9_-]+", run), "Bad smoke run name")
    folder = root/"local/d2/runs"/run
    out = folder/"refit"
    cfg = json.loads((folder/"config.json").read_bytes())
    require(cfg["mode"] == "smoke" and cfg["version"] == "synthetic",
            "Only a synthetic D3 export can be audited here")
    receipt = json.loads((out/"receipt.json").read_bytes())
    require(receipt["mode"] == "smoke" and receipt["variant"] == "full"
            and receipt["config"] == pin(folder/"config.json")
            and receipt["forecast"] == pin(out/"forecast.npz")
            and receipt["weights"] == {str(s):pin(out/str(s)/"last.pt") for s in (17, 29, 43)},
            "Receipt or weights mismatch")
    with np.load(out/"forecast.npz", allow_pickle=False) as z:
        ids, p = z["fruit_id"].tolist(), z["prob"]
        require(p.shape == (17,4,3) and len(set(ids)) == 17
                and set(ids) == {k["fruit_id"] for k in keys}
                and z["origin"].tolist() == ["week_10"]*17
                and np.isfinite(p).all() and (p >= 0).all(), "Bad forecast")
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-5)
    book = load_workbook(out/"SIMULATED-result3.xlsx", read_only=True)
    try:
        require(book.sheetnames == ["模拟测试禁止提交"], "Wrong simulation marking")
        values = list(book.active.values)
    finally:
        book.close()
    expected = [("周数","果实编号","病害阶段")]
    for k in keys:
        i = ids.index(k["fruit_id"])
        j = int(k["week"][-2:])-11
        expected.append((k["week"], k["fruit_id"], ("健康期","初发期","发病期")[p[i,j].argmax()]))
    require(len(values) == 69 and values == expected, "Workbook row, key or stage mismatch")
    return dict(rows=68, weights=3, matches=True, simulated=True)


def audit(root, run=None, nine=False):
    sys.path.insert(0, str(root))
    from src.forecast import d2_a2, d2_data, d3, protocol
    require(protocol.ROOT.resolve() == root and d3.ROOT.resolve() == root, "Wrong checkout")
    groups, rows, _, keys = protocol.load_protocol()
    ids = sorted({r["fruit_id"] for r in keys})
    targets = [dict(fruit_id=f, origin="week_10", history=["week_08","week_09","week_10"]) for f in ids]
    require(len(ids) == 17 and not set(ids) & {r["fruit_id"] for r in rows}, "Target leak")
    if nine:
        require(not run, "D3 native synthetic CLI uses the full ten-tree protocol")
        scope = json.loads((root/"local/mock_scope.json").read_bytes())
        require(scope["mode"] == "smoke" and scope["api"] == "plan_folds", "Not a mock scope")
        allowed = {tuple(k) for k in scope["keys"]}
        rows = [r for r in rows if all((r["fruit_id"], w) in allowed
                for w in r["history"]+r["target_weeks"] if w)]
        require(len({r["tree"] for r in rows}) == 9 and
                4*len(rows) == sum(scope["sizes"][:5]), "Wrong simulated refit coverage")
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        report = dict(mode="synthetic only", a2=roles(root, temp, groups, d2_a2),
                      weather=weather(rows, targets, protocol),
                      joint=joint(temp, rows, targets, d3, d2_data))
    if run:
        report["workbook"] = workbook(root, run, keys)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout", type=Path)
    cli.add_argument("--smoke-run")
    cli.add_argument("--nine", action="store_true", help="use simulate_d_gain mock keys")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    s = json.dumps(audit(a.checkout.resolve(), a.smoke_run, a.nine), indent=2)
    print(s)
    if a.out:
        a.out.write_text(s+"\n", encoding="utf8")
