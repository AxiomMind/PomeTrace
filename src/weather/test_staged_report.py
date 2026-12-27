"""Checks for the two approved comparisons under D2's split execution plan."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .gain import BASE_ARMS, RESIDUAL_ARMS, paired, staged_pairs
from .staged_report import rows
from .verify_gain import check_run, experiment


class StagedReport(unittest.TestCase):
    def test_scope_is_explicit_and_does_not_relax_the_legacy_lock(self):
        lock = dict(folds=[1],seeds=[17],suite="standard",variants=sorted(BASE_ARMS))
        experiment(lock,staged=True)
        with self.assertRaises(ValueError):
            experiment(lock)
        for variants in (["weather"], ["week_only","week_only"], ["full"], ["unknown"]):
            with self.assertRaises(ValueError):
                experiment(dict(lock,variants=variants),staged=True)
        with TemporaryDirectory() as path:
            root = Path(path)
            (root/"inner_predictions.json").touch()
            with self.assertRaisesRegex(ValueError,"inner validation"):
                check_run(root,root,"real",None,staged=True)

    def test_available_pairs_only_and_correct_sign(self):
        y = np.tile(np.arange(3)[:,None],(5,4))
        perfect = np.eye(3)[y]
        wrong = np.roll(perfect,1,axis=-1)
        y[3:,1] = -1
        y[y[:,2]==2,2] = -1
        y[:,3] = -1
        for names in ({"week_only"}, BASE_ARMS, RESIDUAL_ARMS, BASE_ARMS | RESIDUAL_ARMS):
            pred = {name:(perfect if name in ("weather","defects") else wrong) for name in names}
            scores, contrasts = paired(y,{17:pred},np.repeat(np.arange(1,6),3),staged=True,
                                       contrasts=staged_pairs(names))
            result = dict(suite="staged",mode="smoke",simulation=True,seeds=[17],
                          folds=[dict(fold=i) for i in range(1,6)],scope="five_outer",
                          scores=scores,contrasts=contrasts,active_trees=[5,1,5,0],
                          config_sha256="a"*64,predictions_sha256="b"*64)
            a,b,c,d = rows(result)
            for tag,name,delta in [("base","weather",1),("residual","full",-1)]:
                if name not in names:
                    self.assertEqual((a[tag+"_state"],a[tag+"_delta"]),("no_pair",None))
                    continue
                self.assertEqual((a[tag+"_delta"],a[tag+"_lo95"],a[tag+"_hi95"]),(delta,)*3)
                self.assertEqual((b[tag+"_state"],b[tag+"_lo95"]),("one_tree",None))
                self.assertEqual((c[tag+"_state"],c[tag+"_delta"]),("missing_class",None))
                self.assertEqual((d[tag+"_state"],d[tag+"_delta"]),("no_labels",None))
