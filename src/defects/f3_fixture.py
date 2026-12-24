"""Deterministic F3 review metadata only. No labels, feature arrays or executable grants."""
from dataclasses import replace
from hashlib import sha256
import json

from .bridge import WEIGHT_SHA256
from .d2_residuals import at_origin
from .subspace import Scope, fingerprint, tree


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _population():
    trees = (1, 4, 5, 6, 7, 9, 10)
    fruits = [f"{t}_{n}" for n in range(10001, 10009) for t in trees]
    windows = [(f, t) for f in fruits for t in range(3, 10)] + [("1_11000", 3), ("1_11000", 4)]
    history = {(f, f"week_{i:02d}") for f, t in windows for i in range(t-2, t+1)}
    # Reserve 32 additional keys solely for banks. Both versions must be visible
    # even in the earliest group after exclusion of any individual query tree.
    normal = [(f, f"week_{w:02d}") for w in range(1, 7) for f in fruits if tree(f) != 10][:153]
    normal += [(f"{trees[i % 6]}_{20001+i}", "week_01" if i < 24 else "week_07")
               for i in range(32)]
    needed = history.union(normal)
    inner = {k: fingerprint(["mock-inner", k]) for k in sorted(needed) if k[1] >= "week_07"}
    # The rest of the outer job has no consumer in these windows or banks.
    rest = [(f"{trees[(i // 10) % 7]}_{30001+i//10}", f"week_{1+i%10:02d}") for i in range(382)]
    changed = set(normal[:32])
    changed.update(sorted(needed.difference(inner, normal))[:42])
    changed.update(sorted(inner)[:71])
    changed.update(rest[:137])
    return frozenset(needed.union(rest)), changed, windows, frozenset(normal), inner


def _source_config(scope):
    return dict(commit=fingerprint("mock-original")[:40], component="largest_8_connected",
                allowlist_sha256=scope.allowlist_sha256, frozen_sha256=scope.frozen_sha256,
                groups_sha256=scope.groups_sha256, background_rgb=[124, 116, 104],
                cache_dtype="float16", coords="original_xy_patch_centres",
                dinov3_commit=fingerprint("mock-backbone")[:40], encoder_autocast="bfloat16",
                feature_dim=1024, image_size=512, insid3_commit=fingerprint("mock-segmenter")[:40],
                local_fraction=.6, patch_size=16, segmentation_size=1024,
                support_policy="training_tree_other_fruit_through_query_week",
                valid_min_fraction=.5, views=["full", "TL", "TR", "BL", "BR"])


def _stats(changed):
    return dict(total_patches=5120, valid_patches=3810 if changed else 3800,
                global_valid=700, background_invariant=True, mask_fraction=.5,
                peak_mib=1000.0, seconds=.125)


def _original(scope, changed):
    assets = {f"{w}__{f}": dict(fruit_id=f, week=w, image_sha256=fingerprint(["support", f]),
                                mask_sha256=fingerprint(["support-mask", f]))
              for f, w in sorted(scope.support, key=lambda k: tree(k[0]))}
    entries, checks, frames = [], [], []
    for f, w in sorted(scope.permitted, key=lambda k: k[::-1]):
        key = f"{w}__{f}"
        refs = [s for s, asset in assets.items() if asset["week"] <= w]
        support = [dict(week=assets[s]["week"], fruit_id=assets[s]["fruit_id"]) for s in refs]
        feature, mask, image = (fingerprint([name, key]) for name in ("feature", "mask", "image"))
        entries.append(dict(support=support, image_sha256=image, valid_patches=_stats(False)["valid_patches"],
                            fruit_id=f, week=w, role="train", is_pilot=False, status="review",
                            path=key+".npz", sha256=feature))
        checks.append(dict(key=key, feature_sha256=feature, mask_sha256=mask, bytes=10557968+4*len(key),
                           query_week=w, support_max_week=max(s["week"] for s in support), revision=False,
                           seg_seconds=.05, encode_seconds=.05, seg_peak_mib=1000.0, encode_peak_mib=800.0,
                           removed_fraction=0.0, boundary_mass=10.0, **_stats(False)))
        edit = (f, w) in changed
        frames.append(dict(key=key, fruit_id=f, week=w, role="train", image_sha256=image,
                           source_mask_sha256=mask, source_feature_sha256=feature, support=refs,
                           hand_edit=False, in_review_export=True,
                           action="reencode_pending" if edit else "reuse_pending",
                           target_mask_sha256=fingerprint(["revised-mask", key]) if edit else mask))
    job = dict(fold=3, cutoff=10, frames=frames, support_assets=assets,
               review_zip_sha256=fingerprint("mock-qc"), inner_overlap=71,
               reencode_keys=[r["key"] for r in frames if r["action"] == "reencode_pending"],
               reuse_pending_keys=[r["key"] for r in frames if r["action"] == "reuse_pending"])
    return entries, checks, job


def _mixed(original, job, config_pin):
    entries, checks = [], []
    old_pin = original["config_sha256"]
    for old, frame in zip(original["entries"], job["frames"]):
        key = frame["key"]
        changed = frame["action"] == "reencode_pending"
        stats = _stats(changed)
        row = dict(old, key=key, fold=3, cutoff=10, weights_sha256=WEIGHT_SHA256,
                   support_max_week=max(s["week"] for s in old["support"]), latest_input_week=old["week"],
                   priority="single_support" if len(old["support"]) == 1 else "normal",
                   config_sha256=config_pin if changed else old_pin,
                   source_config_sha256=old_pin, source_feature_sha256=old["sha256"],
                   source_mask_sha256=frame["source_mask_sha256"], mask_sha256=frame["target_mask_sha256"],
                   revision=changed, human_reviewed=frame["in_review_export"], time_verified=False,
                   origin="confirmed_mask_encoding" if changed else "original_bytes",
                   stats=stats, valid_patches=stats["valid_patches"],
                   sha256=fingerprint(["reencoded", key]) if changed else old["sha256"])
        entries.append(row)
        checks.append(dict(key=key, role=row["role"], feature_sha256=row["sha256"],
                           mask_sha256=row["mask_sha256"], bytes=10557968+4*len(key),
                           origin=row["origin"], config_sha256=row["config_sha256"], **stats))
    return entries, checks


def scale_fixture():
    """Return a W10 scope, five byte streams, independent pins and the planning inputs."""
    keys, changed, windows, normal_keys, inner_rows = _population()
    support = frozenset((f"{t}_40001", f"week_{w:02d}")
                        for t, w in zip((1, 3, 4, 5, 6, 7, 9, 10), (9, 1, 1, 4, 5, 8, 1, 7)))
    scope = at_origin(Scope(3, 10, "", frozenset({8, 2}), frozenset(), keys, support,
                            groups_sha256=fingerprint("mock-groups"), frozen_sha256=fingerprint("mock-a1"),
                            policy_pins=(fingerprint("mock-first"), fingerprint("mock-second"))), 10)
    old = _source_config(scope)
    entries, rows, job = _original(scope, changed)
    original = dict(schema=1, fold=3, cutoff=10, config=old, config_sha256=fingerprint(old),
                    weights_sha256=WEIGHT_SHA256, groups_sha256=scope.groups_sha256,
                    allowlist_sha256=scope.allowlist_sha256, frozen_sha256=scope.frozen_sha256,
                    entries=entries, training_allowed=False)
    # Original file pins refer to bytes, unlike the canonical configuration fingerprints.
    raw = json.dumps(original).encode()
    original_pin = sha256(raw).hexdigest()
    files = dict(original_index=raw, original_checks=_canonical(dict(index_sha256=original_pin, rows=rows)),
                 job=_canonical(job))
    new = dict(old, commit=fingerprint("mock-delta")[:40], component="confirmed_png_only",
               fold=3, cutoff=10, held=[8, 2], inner_trees=[], seed=17, purpose="outer282_mask_delta",
               weights_sha256=WEIGHT_SHA256, dependencies_sha256=fingerprint("mock-dependencies"),
               job_sha256=fingerprint(job), reuse_sha256=fingerprint("mock-reuse"))
    scope = replace(scope, config=fingerprint(new))
    entries, rows = _mixed(original, job, scope.config)
    index = dict(original, entries=entries, config=new, config_sha256=scope.config,
                 source_index_sha256=original_pin, source_config=old, source_config_sha256=fingerprint(old),
                 status="review", ready=0, time_verified=False, publication_allowed=False, inner_trees=[])
    files["index"] = _canonical(index)
    files["checks"] = _canonical(dict(index_sha256=sha256(files["index"]).hexdigest(), rows=rows))
    pins = {name: sha256(content).hexdigest() for name, content in files.items()}
    pins.update(source_config_sha256=fingerprint(old), config_sha256=scope.config)
    return scope, files, pins, windows, normal_keys, inner_rows


def stream_fixture(root):
    """Generate compact NPZs under an empty temporary root, in dependency order."""
    from .refit_fixture import _frames

    scope, files, _, windows, normal, inner = scale_fixture()
    docs = {k: json.loads(data) for k, data in files.items()}
    old, current, job = docs["original_index"], docs["index"], docs["job"]
    for changed in (False, True):
        if changed:
            # The revised execution pins the job. The job pins every original feature.
            current["config"]["job_sha256"] = fingerprint(job)
            current["config_sha256"] = fingerprint(current["config"])
            scope = replace(scope, config=current["config_sha256"])
        config = scope.config if changed else old["config_sha256"]
        indices = [i for i, r in enumerate(current["entries"]) if r["revision"] == changed]
        keys = [(current["entries"][i]["fruit_id"], current["entries"][i]["week"], "train")
                for i in indices]
        for n, (i, rec) in enumerate(zip(indices, _frames(root, config, [], keys, fold=3), strict=True)):
            row = current["entries"][i]
            feature = rec["sha256"]
            counts = dict(valid_patches=3+n%3, global_valid=1)
            qc = dict(bytes=(root / rec["path"]).stat().st_size, feature_sha256=feature, **counts)
            row["stats"].update(counts)
            row.update(sha256=feature, valid_patches=counts["valid_patches"], config_sha256=config)
            docs["checks"]["rows"][i].update(config_sha256=config, **qc)
            if not changed:
                row["source_feature_sha256"] = job["frames"][i]["source_feature_sha256"] = feature
                old["entries"][i].update(sha256=feature, valid_patches=counts["valid_patches"])
                docs["original_checks"]["rows"][i].update(qc)
    docs["original_checks"]["index_sha256"] = current["source_index_sha256"] = fingerprint(old)
    docs["checks"]["index_sha256"] = fingerprint(current)
    files = {k: _canonical(v) for k, v in docs.items()}
    pins = {k: sha256(data).hexdigest() for k, data in files.items()}
    pins.update(source_config_sha256=old["config_sha256"], config_sha256=scope.config)
    return scope, files, pins, windows, normal, inner


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .f3_versions import inspect_review, make_manifest, preview_dependencies

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        scope, files, pins, windows, normal, inner = stream_fixture(root)
        ledger = make_manifest(scope, files, pins)
        pin = fingerprint(ledger)
        stats = inspect_review(root, scope, ledger, pin)
        plan = preview_dependencies(scope, ledger, pin, windows, normal, inner)
        print(json.dumps(dict(stats, synthetic=True, groups=len(plan["groups"]), windows=len(plan["windows"]),
                              dependencies=plan["frames"], inner_pending=len(inner)), indent=2))
