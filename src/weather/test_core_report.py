"""Boundary cases specific to the four-arm outer report."""
import unittest
import numpy as np

from .core_report import rows
from .gain import CORE, CORE_PAIRS, paired
from .verify_gain import experiment


class CoreReport(unittest.TestCase):
    def test_outer_scope(self):
        lock = dict(suite="core", variants=list(CORE), folds=[1], seeds=[17])
        self.assertTrue(experiment(lock))
        self.assertTrue(experiment(dict(lock, folds=[1,2,3,4,5], seeds=[17,29,43])))
        for key, value in (("folds", [True]), ("folds", [1,2]), ("variants", list(CORE[1:])),
                           ("seeds", [17,29]), ("suite", "standard")):
            with self.assertRaises(ValueError):
                experiment(dict(lock, **{key:value}))

    def test_first_outer_and_pooled_have_distinct_reporting_rules(self):
        y = np.tile(np.arange(3)[:,None], (5,4))
        p = np.eye(3)[y]
        wrong = np.roll(p, 1, axis=2)
        by_seed = {17:dict(zip(CORE, (wrong, p, wrong, p)))}
        y[3:,1] = -1
        y[y[:,2]==1,2] = -1
        y[:,3] = -1
        for first in (True, False):
            trees = np.ones(len(y), dtype=int) if first else np.repeat(np.arange(1,6),3)
            scores, table = paired(y, by_seed, trees, core=True, contrasts=CORE_PAIRS,
                                   draws=0 if first else 5000)
            result = dict(mode="smoke", simulation=True, seeds=[17], suite="core", scores=scores,
                          contrasts=table, scope="first_outer" if first else "five_outer",
                          folds=[{"fold":f} for f in range(1,2 if first else 6)],
                          d_paired_verified=0 if first else 12)
            a,b,c,d = rows(result)
            self.assertEqual([a[k] for k in ("m1","m2","m3","m4","d21","d32","d43")],
                             [0,1,0,1,1,-1,1])
            self.assertEqual(a["lo95"], None if first else 1)
            self.assertEqual(b["state"], "first_descriptive" if first else "one_tree")
            self.assertEqual((b["lo95"], c["m1"], d["d43"]), (None,None,None))
            self.assertEqual((c["state"], d["state"]), ("missing_class", "no_labels"))
