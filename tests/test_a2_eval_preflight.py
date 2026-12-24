"""Regression for hash-only support metadata in an ordered evaluation job."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.vision import a2_inner_run as runner


class EvalPreflight(TestCase):
    def test_frozen_key_supplies_identity_but_cannot_override_mismatch(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            masks = root / "local/a1/masks"
            masks.mkdir(parents=True)
            key = "week_01__1_1"
            mask = masks / (key + ".png")
            mask.write_bytes(b"mask")
            folder = root / "附件1"
            support = folder / "week_01/01/1_1.jpg"
            query = folder / "week_08/07/7_1.jpg"
            for path in (support, query):
                path.parent.mkdir(parents=True)
                path.write_bytes(path.name.encode())
            row = dict(week="week_08", fruit_id="7_1", image_sha256=runner.sha256(query))
            record = dict(row, readable=True, in_target_set=False, path=query.relative_to(root).as_posix())
            (root / "local/attachment1_index.jsonl").write_text(json.dumps(record), encoding="utf8")
            pins = dict(image_sha256=runner.sha256(support), mask_sha256=runner.sha256(mask))
            frozen = dict(items={key: dict(pins, path=support.relative_to(root).as_posix())})
            assets = dict(frames=[row], support_assets={key: pins.copy()})
            with patch.object(runner, "check_assets"):
                rows, _ = runner.preflight(root, root, root, assets, frozen)
                self.assertEqual(rows, [dict(row, path=record["path"])])
                self.assertEqual(assets["support_assets"][key], pins)
                for change in (dict(week="week_02"), dict(fruit_id="1_2"), dict(mask_sha256="0"*64)):
                    assets["support_assets"][key] = dict(pins, **change)
                    with self.assertRaises(ValueError):
                        runner.preflight(root, root, root, assets, frozen)
