"""Verify B1 development scope before opening any B2 pilot frame."""
import json
from pathlib import Path
from .d2_a2 import verified, tree
from .protocol import ROOT, read_rows, week


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate policy key")
    return d


def development_keys(policies, fold, cutoff):
    policies = tuple(policies or ())
    if (len(policies) != 2 or type(cutoff) is not int or not 1 <= cutoff <= 10
            or (fold is not None and (type(fold) is not int or not 1 <= fold <= 5))):
        raise ValueError("Two different policy versions and valid fold/cutoff required")
    protocol = ROOT / "protocol"
    groups = json.loads((protocol/"folds.json").read_bytes())
    labels = read_rows(protocol/"labels_template.jsonl")
    excluded = {r["fruit_id"] for r in labels if r["co_review"] is not None}
    excluded.update(r["fruit_id"] for r in read_rows(protocol/"targets_11_14.jsonl"))
    valid = {(r["fruit_id"],r["week"]) for r in labels if r["fruit_id"] not in excluded}
    versions = set()
    for path, pin in policies:
        doc = json.loads(verified(Path(path),pin), object_pairs_hook=unique)
        if (not isinstance(doc, dict) or set(doc) != {"groups", "version", "allowed"}
                or doc["groups"] != groups or doc["version"] != "B1-holdout-v1"
                or any(type(t) is not int for group in doc["groups"] for t in group)
                or not isinstance(doc["allowed"], dict)):
            raise ValueError("Incorrect split or policy")
        keys = set()
        for fid, weeks in doc["allowed"].items():
            if not isinstance(weeks,list) or not weeks or len(set(weeks)) != len(weeks):
                raise ValueError("Invalid policy weeks")
            keys.update((fid,w) for w in weeks)
        if not keys <= valid or any(w > week(10) for _,w in keys) or frozenset(keys) in versions:
            raise ValueError("Forbidden keys or repeated policy")
        versions.add(frozenset(keys))
    common = frozenset.intersection(*versions)
    scope = {(f,w) for f,w in common if (fold is None or tree(f) not in groups[fold-1]) and w <= week(cutoff)}
    if not scope:
        raise ValueError("Empty development scope")
    return scope


def check_bundle(root, policies):
    scope = development_keys(policies,1,10)
    folder = root/"d2/fold_1/week_10"
    frames = set(folder.glob("*.npz"))
    if len(frames) != 14 or any(p.is_symlink() or p.resolve()!=p.absolute()
                                or tuple(p.stem.split("__")) not in scope for p in frames):
        raise ValueError("B2 frame outside approved intersection")
    paths = {}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ")
        p = root/name
        if not p.resolve().is_relative_to(root.resolve()) or p in paths or p.is_symlink():
            raise ValueError("Unsafe manifest entry")
        paths[p] = pin
    expected = frames | {root/n for n in ("history.npz","summary.json","synthetic-bank.json",
                                         "README.md","check_b2.py")}
    if set(paths) != expected:
        raise ValueError("Incorrect handoff manifest")
    for p,pin in paths.items():
        verified(p,pin)
    info = json.loads((root/"summary.json").read_bytes())
    if (info["training_allowed"] is not False or info["synthetic_bank"] is not True
            or info["labels_used"] is not False or info["fold"] != 1 or info["origin"] != 10):
        raise ValueError("Wrong handoff purpose")
    return scope

def approved_rows(data, rows, *, training):
    """Global development intersection. split_fold separately enforces held trees."""
    from .protocol import history_keys
    meta = json.loads((data/"manifest.json").read_bytes(), object_pairs_hook=unique)
    if (meta.get("training_allowed") is not True or meta.get("synthetic_bank") is not False
            or meta.get("policies_confirmed") is not True or meta.get("reviewed") is not True
            or meta.get("fold_isolation_checked") is not True or meta["version"] != data.name):
        raise ValueError("Missing reviewed real inputs or policy approval")
    pins = meta["policies"]
    if set(pins) != {"original.json","candidate.json"}:
        raise ValueError("Exactly two policy pins required")
    keys = development_keys([(data/name,pins[name]) for name in ("original.json","candidate.json")],
                            None,10)
    def allowed(r):
        required = history_keys(r)
        if training:
            required += [(r["fruit_id"],w) for w in r["target_weeks"] if w]
        return keys.issuperset(required)
    eligible = [r for r in rows if allowed(r)]
    if not eligible:
        raise ValueError("No permitted windows")
    return eligible
