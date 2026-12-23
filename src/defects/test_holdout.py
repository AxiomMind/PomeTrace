"""测试整果冻结与使用时的树折、周次和白名单边界，全程用虚构键。"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.defects import holdout as h

GROUPS = [[n, n + 1] for n in range(1, 11, 2)]


def weeks_fixture():
    return {f"{tree}_{i}": set(h.WEEKS) for tree in range(1, 11) for i in range(901, 911)}


class HoldoutTest(unittest.TestCase):
    def test_fixed_balanced_disjoint(self):
        weeks = weeks_fixture()
        excluded = {fid for fid in weeks if h.tree(fid) == 1}
        selected = h.select(weeks, excluded, GROUPS)
        self.assertEqual(selected, h.select(dict(reversed(list(weeks.items()))), excluded, GROUPS))
        self.assertFalse(excluded.intersection(selected))
        self.assertEqual(len(selected), 30)
        by_tree = h.folds(GROUPS)
        for role, n in (("L", 1), ("T", 2)):
            rows = [(fid, w) for fid, (r, w) in selected.items() if r == role]
            self.assertEqual(Counter(w for _, w in rows), dict.fromkeys(h.WEEKS[:10], n))
            self.assertEqual(Counter(by_tree[h.tree(fid)] for fid, _ in rows),
                             dict.fromkeys(range(1, 6), n * 2))

    def test_do_not_fill_from_unavailable_or_exposed(self):
        weeks = weeks_fixture()
        with self.assertRaises(ValueError):
            h.select(weeks, {fid for fid in weeks if h.tree(fid) in GROUPS[0]}, GROUPS)
        for fid in weeks:
            weeks[fid] = {h.WEEKS[-1]}
        with self.assertRaises(ValueError):
            h.select(weeks, set(), GROUPS)

    def test_exposure_at_any_week_excludes_all_weeks(self):
        f, g, k = list(weeks_fixture())[:3]
        keys = {(fid, h.WEEKS[-1]) for fid in (f, g, k)}
        src = dict(rows=[dict(fruit_id=f, week=h.WEEKS[-1])],
                   ai_viewed=[f"{g}@{h.WEEKS[-1]}"], peer_viewed=[f"{k}@{h.WEEKS[-1]}"])
        self.assertEqual(h.exposures([src], keys), {f, g, k})
        with self.assertRaises(ValueError):
            h.exposures([src], keys - {(k, h.WEEKS[-1])})
        with self.assertRaises(ValueError):
            h.exposures([dict(src, rows=src["rows"] * 2)], keys)

    def a1_fixture(self):
        items = {}
        for tree in range(1, 11):
            for i in range(4):
                items[f"{h.WEEKS[0]}__{tree}_{i+901}"] = dict(
                    tree=tree, role="support" if i == 0 else "evaluation")
        keys = {tuple(k.split("__")[::-1]) for k in items}
        parts = [{"support": [k for k, r in items.items() if r["role"] == "support" and r["tree"] not in pair],
                  "evaluation": [k for k, r in items.items() if r["role"] == "evaluation" and r["tree"] in pair]}
                 for pair in GROUPS]
        plan = dict(seed=h.SEED, per_tree=3, items=items, folds=parts)
        return plan, keys

    def test_a1_integer_contract(self):
        plan, keys = self.a1_fixture()
        for field in ("per_tree", "seed"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                h.vision_ids({**plan, field: float(plan[field])}, keys, GROUPS)
        with self.assertRaises(ValueError):
            h.vision_ids(plan, keys, GROUPS[:-1])
        item = plan["items"][f"{h.WEEKS[0]}__1_901"]
        for value in (True, 1.0):
            with self.subTest(tree=value), self.assertRaises(ValueError):
                item["tree"] = value
                h.vision_ids(plan, keys, GROUPS)

    def test_mixed_a1_roles(self):
        plan, keys = self.a1_fixture()
        parts = plan["folds"]
        self.assertEqual(len(h.vision_ids(plan, keys, GROUPS)), 40)
        parts[0]["support"][0] = parts[0]["evaluation"][0]
        with self.assertRaises(ValueError):
            h.vision_ids(plan, keys, GROUPS)

    def test_only_pinned_nonheld_past_keys(self):
        f, g = "1_901", "3_904"
        allowed = {fid: list(h.WEEKS[:10]) for fid in (f, g)}
        raw = h.encode(dict(version=h.VERSION, allowed=allowed, groups=GROUPS))
        with TemporaryDirectory() as tmp:
            protocol = Path(tmp) / "protocol"
            protocol.mkdir()
            (protocol / "folds.json").write_bytes(h.encode(GROUPS))
            path = Path(tmp) / "policy.json"
            path.write_bytes(raw)
            pin = h.digest(raw)
            keys = h.training_keys(path, pin, root=tmp, held_fold=1, cutoff=5)
            self.assertEqual(keys, {(g, w) for w in h.WEEKS[:5]})
            for fold, cutoff in ((0, 6), (6, 6), (2, 11), (1, 0)):
                with self.assertRaises(ValueError):
                    h.training_keys(path, pin, root=tmp, held_fold=fold, cutoff=cutoff)
            path.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                h.training_keys(path, pin, root=tmp, held_fold=1, cutoff=5)

    def test_pinned_but_old_folds_are_rejected(self):
        with TemporaryDirectory() as tmp:
            protocol = Path(tmp) / "protocol"
            protocol.mkdir()
            (protocol / "folds.json").write_bytes(h.encode(GROUPS))
            raw = h.encode(dict(version=h.VERSION, allowed={"1_901": list(h.WEEKS[:5])},
                                groups=[GROUPS[1], GROUPS[0], *GROUPS[2:]]))
            path = Path(tmp) / "old.json"
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "当前协议"):
                h.training_keys(path, h.digest(raw), root=tmp, held_fold=1, cutoff=5)

    def test_transition_never_restores_old_or_new_reservations(self):
        with TemporaryDirectory() as tmp:
            def make(name, allowed, groups=GROUPS):
                path = Path(tmp) / name
                raw = h.encode(dict(version=h.VERSION, groups=groups, allowed=allowed))
                path.write_bytes(raw)
                return path, h.digest(raw)
            week = list(h.WEEKS[:5])
            old = make("original", {"1_901": week, "3_901": week[:3]})
            new = make("candidate", {"1_902": week, "1_903": week, "3_901": week[1:]})
            valid = {(f, w) for f in weeks_fixture() for w in h.WEEKS}
            expected = h.encode(dict(version=h.VERSION, groups=GROUPS, allowed={"3_901": week[1:3]}))
            self.assertEqual(h.intersection(iter([new, old]), GROUPS, valid, set()), expected)
            stale = make("stale", {"3_901": week}, GROUPS[::-1])
            for versions in ([], [old], [old, old], [old, stale], [old, (new[0], old[1])],
                             [old, make("unknown", {"9_999": week})]):
                with self.assertRaises(ValueError):
                    h.intersection(versions, GROUPS, valid, set())
            with self.assertRaises(ValueError):
                h.intersection([old, new], GROUPS, valid, {"1_903"})

    def test_exactly_two_policies_even_when_a_third_would_not_change_keys(self):
        with TemporaryDirectory() as tmp:
            policies = []
            valid = {("3_901", w) for w in h.WEEKS[:4]}
            for size in (2, 3, 4):
                raw = h.encode(dict(version=h.VERSION, groups=GROUPS,
                                    allowed={"3_901": list(h.WEEKS[:size])}))
                path = Path(tmp) / str(size)
                path.write_bytes(raw)
                policies.append((path, h.digest(raw)))
            self.assertEqual(h.intersection(iter(policies[:2]), GROUPS, valid, set()),
                             policies[0][0].read_bytes())
            for invalid in (policies, policies[:1], [], None):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "两份"):
                    h.intersection(invalid, GROUPS, valid, set())
                with self.assertRaisesRegex(ValueError, "两份"):
                    h.transition(tmp, invalid, None, None)

    def test_duplicate_content_or_malformed_policy_pair(self):
        with TemporaryDirectory() as tmp:
            valid = {("3_901", w) for w in h.WEEKS[:2]}
            pair = []
            for i, weeks in enumerate((h.WEEKS[:2], h.WEEKS[1::-1])):
                raw = h.encode(dict(version=h.VERSION, groups=GROUPS, allowed={"3_901": list(weeks)}))
                path = Path(tmp) / str(i)
                path.write_bytes(raw)
                pair.append((path, h.digest(raw)))
            self.assertNotEqual(pair[0][1], pair[1][1])
            for second in (pair[1], pair[0], (), None, (None, pair[1][1]), (pair[1][0], "bad")):
                with self.subTest(second=second), self.assertRaises(ValueError):
                    h.intersection([pair[0], second], GROUPS, valid, set())

    def test_windows_mask_targets_before_standardization(self):
        f, g = "1_901", "3_904"
        permitted = {(f, w) for w in h.WEEKS[:5]}
        row = dict(fruit_id=f, origin=h.WEEKS[2], history=list(h.WEEKS[:3]),
                   target_weeks=list(h.WEEKS[3:7]))
        rows = [row, dict(row, fruit_id=g)]
        masked, = list(h.training_windows(rows, permitted))
        self.assertEqual(masked["target_weeks"], [*h.WEEKS[3:5], None, None])
        self.assertEqual(row["target_weeks"], list(h.WEEKS[3:7]))
        self.assertFalse(list(h.training_windows(rows, {(f, w) for w in h.WEEKS[:3]})))
        with self.assertRaises(ValueError):
            list(h.training_windows([dict(row, origin=h.WEEKS[9])], permitted))
        with self.assertRaises(ValueError):
            list(h.training_windows([dict(row, target_weeks=list(h.WEEKS[4:8]))], permitted))


if __name__ == "__main__":
    unittest.main()
