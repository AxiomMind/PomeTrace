"""Verify B1 scope and filter complete D2 folds before loading features."""
import hashlib
import json
from pathlib import Path
from .d2_a2 import verified, tree
from .protocol import ROOT, load_protocol, read_rows, split_fold, week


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
            or info["labels_used"] is not False
            or type(info.get("fold")) is not int or info["fold"] != 1
            or type(info.get("origin")) is not int or info["origin"] != 10):
        raise ValueError("Wrong handoff purpose")
    return scope

def key_digest(keys):
    raw = json.dumps(sorted(keys), separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def supervision_subset(history, keys):
    """The policy intersection may have gaps, but a hold removes entire fruits."""
    fruits = {f for f, _ in keys}
    if not keys or keys != {(f, w) for f, w in history if f in fruits}:
        raise ValueError("Supervision must be a nonempty whole-fruit subset of history")
    return frozenset(keys)


def approved_rows(data, rows, *, training):
    history, supervision = _approved_keys(data)
    return _eligible(rows, supervision if training else history, training=training)


def _approved_keys(data):
    meta = json.loads((data/"manifest.json").read_bytes(), object_pairs_hook=unique)
    if (meta.get("training_allowed") is not True or meta.get("synthetic_bank") is not False
            or meta.get("policies_confirmed") is not True or meta.get("reviewed") is not True
            or meta.get("fold_isolation_checked") is not True or meta["version"] != data.name):
        raise ValueError("Missing reviewed real inputs or policy approval")
    pins = meta["policies"]
    if not isinstance(pins, dict) or set(pins) != {"original.json","candidate.json"}:
        raise ValueError("Exactly two policy pins required")
    history = development_keys([(data/name,pins[name]) for name in ("original.json","candidate.json")],
                               None,10)
    fruits = meta.get("training_fruits")
    if (not isinstance(fruits, list) or not fruits or not all(isinstance(f, str) for f in fruits)
            or len(set(fruits)) != len(fruits) or not set(fruits) <= {f for f, _ in history}):
        raise ValueError("Explicit approved training_fruits required")
    selected = set(fruits)
    supervision = frozenset((f, w) for f, w in history if f in selected)
    if key_digest(supervision) != meta.get("training_keys_sha256"):
        raise ValueError("Training key digest mismatch")
    return history, supervision


def _eligible(rows, keys, *, training):
    from .protocol import history_keys

    def allowed(r):
        required = history_keys(r)
        if training:
            required += [(r["fruit_id"],w) for w in r["target_weeks"] if w]
        return keys.issuperset(required)
    eligible = [r for r in rows if allowed(r)]
    if not eligible:
        raise ValueError("No permitted windows")
    return eligible


def _partitions(folds):
    """Validate complete protocol partitions before eligibility can remove trees."""
    groups, train, test, _ = load_protocol()
    if any(type(t) is not int for pair in groups for t in pair):
        raise ValueError("Invalid tree ID")
    assignments = {t: i for i, pair in enumerate(groups, 1) for t in pair}
    # Never let filtering hide invalid or missing trees in the original protocol.
    for rows in (train, test):
        if {r["tree"] for r in rows} != set(assignments) or any(
            type(r["tree"]) is not int or type(r["fold"]) is not int
            or tree(r["fruit_id"]) != r["tree"] or r["fold"] != assignments[r["tree"]]
            for r in rows
        ):
            raise ValueError("Incomplete or misassigned protocol trees")
    folds = tuple(folds)
    if not folds or any(type(f) is not int or not 1 <= f <= len(groups) for f in folds):
        raise ValueError("Invalid requested folds")
    splits = {f: split_fold(train, test, f) for f in folds}
    if len(splits) != len(folds):
        raise ValueError("Duplicate requested folds")
    return splits


def _filter_partitions(splits, history, supervision):
    coverage = {}
    for f, (fit, held) in splits.items():
        # Both calls fail on an empty partition, before any training or checkpoint.
        tr = _eligible(fit, supervision, training=True)
        te = _eligible(held, history, training=False)
        splits[f] = tr, te
        # Include zeros explicitly. No metric is estimable on an absent tree.
        coverage[str(f)] = {
            str(t): dict(role=role, n=sum(r["tree"] == t for r in eligible))
            for role, all_rows, eligible in (("train", fit, tr), ("test", held, te))
            for t in sorted({r["tree"] for r in all_rows})
        }
    return splits, coverage


def plan_folds(folds, data):
    """Only reviewed manifests can return filtered windows for a real run."""
    splits = _partitions(folds)
    if data is None:
        return splits, {}
    return _filter_partitions(splits, *_approved_keys(data))


def preview_counts(folds, policies, *, supervision=None):
    """Metadata-only diagnostic. No manifest, labels, frames, or runnable split."""
    splits = _partitions(folds)
    history = development_keys(policies, None, 10)
    keys = history if supervision is None else supervision_subset(history, supervision)
    _, counts = _filter_partitions(splits, history, keys)
    return counts
