"""CPU-only, temporary synthetic round trip through a trusted D3 source tree."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np

from .subspace import require
from .verify_refit import verify_refit


@contextmanager
def receiver(tree):
    """D3 also imports src.weather absolutely. Do not fall back to the B checkout."""
    def bindings():
        return {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}

    previous, bytecode = bindings(), sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        for name in previous:
            del sys.modules[name]
        package = sys.modules["src"] = ModuleType("src")
        package.__path__ = [str(tree.resolve() / "src")]
        from src.forecast import d2_data, d3
        yield d3, d2_data.load_frame
    finally:
        for name in bindings():
            del sys.modules[name]
        sys.modules.update(previous)
        sys.dont_write_bytecode = bytecode


def check_batch(d3, load_frame, root, version, rows, *, pins, model_seed=17):
    met = np.arange(len(rows) * 12, dtype=np.float32).reshape(-1, 3, 4)
    windows = d3.Windows(rows, met, 0, model_seed, "full", root=root, version=version,
                         frame_pins=pins)
    inputs, labels = windows.batch(list(range(len(rows))), "cpu")
    require(labels is None and inputs["observed"].all().item(), "missing history or unexpected labels")
    np.testing.assert_array_equal(inputs["met"].numpy(), met)
    patch, mask = inputs["patch"].numpy(), inputs["keep"].numpy()
    files = set()
    for i, row in enumerate(rows):
        origin = row["origin"]
        require(inputs["origin"][i].item() == int(origin[-2:]), "wrong batch origin")
        for j, (fid, w) in enumerate(d3.history_keys(row)):
            path = root / "fold_0" / origin / f"{fid}__{w}.npz"
            files.add(path)
            frame = load_frame(root, 0, origin, fid, w, True, version, frame_pins=pins)
            with np.load(path, allow_pickle=False) as z:
                expected = dict(held_fold=0, origin=origin, fruit_id=fid, week=w, version=version)
                require(all(z[k].item() == v for k, v in expected.items()), "wrong frame identity")
                np.testing.assert_array_equal(z["xy"], z["residual_xy"])
                keep = z["keep"]
                np.testing.assert_array_equal(frame[:, :1024], z["patch"][keep].astype(np.float32))
                np.testing.assert_array_equal(frame[:, 1024:], z["residual"][keep].astype(np.float32))
            np.testing.assert_array_equal(mask[i, j], np.arange(patch.shape[2]) < len(frame))
            np.testing.assert_array_equal(patch[i, j, :len(frame)], frame)
            require(not patch[i, j, len(frame):].any(), "nonzero padding")
    require(len(files) == 3 * len(rows), "duplicate window")
    return files


def readback(d3, load_frame, root, protocol):
    manifest = root / "manifest.json"
    original = manifest.read_bytes()
    meta = verify_refit(root, sha256(original).hexdigest())
    require(meta["refit_approved"] is meta["training_allowed"] is False
            and meta["synthetic_bank"] is True, "fixture must stay unapproved and synthetic")
    from src.forecast.d2_data import read_labels
    from src.forecast.d2_scope import _eligible, key_digest
    label_path = root / "train.jsonl"
    stages, scratches = read_labels(label_path)
    kept = set(stages)
    require(kept == set(scratches), "D3 label columns disagree")
    require(meta["training_keys_sha256"] == key_digest(kept)
            and meta["training_fruits"] == sorted({f for f, _ in kept})
            and meta["train_sha256"] == sha256(label_path.read_bytes()).hexdigest(),
            "D3 supervision disagrees with synthetic labels")
    rows = d3.read_rows(protocol / "train_joint.jsonl")
    keys = d3.read_rows(protocol / "targets_11_14.jsonl")
    ids = sorted({r["fruit_id"] for r in keys})
    require(len(ids) == 17 and len(keys) == 68 and
            {(r["fruit_id"], r["week"]) for r in keys} ==
            {(f, d3.week(t)) for f in ids for t in range(11, 15)}, "invalid target panel")
    target = [dict(fruit_id=f, origin=d3.week(10), history=[d3.week(t) for t in (8, 9, 10)])
              for f in ids]
    with np.testing.assert_raises(ValueError):
        d3.training_labels(root)
    with np.testing.assert_raises(ValueError):
        d3.approved_rows(root, rows, training=True)
    with np.testing.assert_raises(ValueError):
        d3.check_refit_cache(root, meta, rows, target)
    # In-memory copy for the layout check only. Never pass this to a training API.
    probe = dict(meta, refit_approved=True)
    if "development_filter" in meta:
        # The unfiltered rows must not match a held-out delivery.
        with np.testing.assert_raises(ValueError):
            d3.check_refit_cache(root, probe, rows, target)
    rows = _eligible(rows, kept, training=True)
    require(len(rows) == meta["refit_windows"], "filtered D3 cohort differs")
    pins = d3.check_refit_cache(root, probe, rows, target)
    require(isinstance(pins, dict) and len(pins) == 3 * (len(rows) + len(target)),
            "D3 must return one digest per joint frame (tested with a446894)")
    # Reader must reject an incorrect pin even after the initial audit succeeded.
    path = f"fold_0/week_10/{ids[0]}__week_08.npz"
    with np.testing.assert_raises(ValueError):
        load_frame(root, 0, "week_10", ids[0], "week_08", True, meta["version"],
                   frame_pins={**pins, path: "0" * 64})
    with np.testing.assert_raises(ValueError):
        d3.check_refit_cache(root, probe, rows + target[:1], target)
    version = meta["version"]
    with np.testing.assert_raises(ValueError):
        load_frame(root, 0, "week_10", ids[0], "week_08", False, version)
    # The same joint files must work across all model seeds without refitting the bank.
    for seed in (17, 29, 43):
        train_files = check_batch(d3, load_frame, root, version, rows, pins=pins, model_seed=seed)
        target_files = check_batch(d3, load_frame, root, version, target, pins=pins, model_seed=seed)
        require(len(target_files) == 51 and not set(ids).intersection(r["fruit_id"] for r in rows)
                and train_files | target_files == set((root / "fold_0").rglob("*.npz")),
                "target leakage or unexpected frames")
    require(manifest.read_bytes() == original, "manifest changed")
    print(f"B2 -> D3 PASS | {len(train_files)} history frames | 51 target frames | "
          f"bank seed {meta['seed']} | model seeds 17/29/43 | synthetic only | no approval or training")


def verify(tree, *, bank_seed=17, with_hold=False):
    from .refit import export_refit
    from .refit_fixture import make_fixture

    with TemporaryDirectory() as temp:
        kwargs = make_fixture(Path(temp).resolve(), bank_seed=bank_seed, with_hold=with_hold)
        meta = export_refit(**kwargs)
        require(meta["seed"] == bank_seed, "wrong refit bank seed")
        with receiver(tree) as (d3, load_frame):
            readback(d3, load_frame, kwargs["out"], kwargs["protocol"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d3", type=Path, required=True, help="trusted D3 checkout root")
    parser.add_argument("--bank-seed", type=int, default=17, help="synthetic bank sampling seed")
    parser.add_argument("--with-hold", action="store_true", help="exercise whole-fruit filtering")
    args = parser.parse_args()
    verify(args.d3, bank_seed=args.bank_seed, with_hold=args.with_hold)
