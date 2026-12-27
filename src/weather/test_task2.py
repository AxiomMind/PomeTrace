"""Public tests use fabricated summaries only. No group files are opened."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .task2_inputs import FACTORS, FIGURES, check_counts, check_models, load_inputs


def models():
    summary = {"models": {}, "unavailable": {}}
    lag = {}
    diag = dict(passed=True, rhat_max=1.001, ess_tail_min=890, ess_bulk_min=975, divergences=0)

    def one(factor, spec, pairs, **kw):
        return dict(factor=factor, spec=spec, pairs=pairs, diagnostic=dict(diag),
                    intervals={"week": [-1, 0, 1]}, **kw)

    m = summary["models"]
    for f in FACTORS:
        for spec in range(1, 6):
            if spec >= 3 or f in ("rh", "temp"):
                m[f"{f}_{spec}"] = one(f, spec, 258 if f == "rh" else 260)
        m[f+"_complete"] = one(f, 5, 234 if f == "rh" else 260)
        for t in range(1, 15):
            n = sum(18 if f == "rh" and w == 14 else 20
                    for w in range(2, 15) if t not in (w-1, w))
            m[f"{f}_omit_{t:02d}"] = one(f, 5, n)
            if f in ("rh", "precip_rate"):
                lag[f"{f}_{t}"] = one(f, 4, n, omitted_week=t)
    return summary, lag


class Task2Tests(unittest.TestCase):
    def test_mismatched_fit(self):
        r, lag = models()
        check_models(r, lag)
        lag["rh_4"], lag["rh_5"] = lag["rh_5"], lag["rh_4"]
        with self.assertRaises(ValueError):
            check_models(r, lag)

    def test_invalid_diagnostics_or_counts(self):
        for change in (dict(pairs=259), dict(factor="rh"),
                       dict(intervals={"x": [2, 0, 1]})):
            r, lag = models()
            r["models"]["temp_4"].update(change)
            with self.assertRaises(ValueError):
                check_models(r, lag)
        r, lag = models()
        lag["rh_1"]["diagnostic"]["divergences"] = 1
        with self.assertRaises(ValueError):
            check_models(r, lag)

    def test_transition_margins(self):
        d = dict(weekly=[dict(week=i, n=20, counts=[20, 0, 0], worse=0,
                              paired=20 if i>1 else 0) for i in range(1, 15)],
                 transitions=[[260,0,0], [0,0,0], [0,0,0]])
        check_counts(d)
        d["transitions"][0] = [259,1,0]
        with self.assertRaises(ValueError):
            check_counts(d)

    def test_mixed_sources(self):
        with TemporaryDirectory() as folder:
            src = Path(folder)
            report = dict(simulated=False, n_rows=280, n_pairs=260, masked=0, failed=[],
                          source={"panel_sha256":"test"}, description={})
            (src/"summary.json").write_text(json.dumps(report))
            for name in FIGURES:
                (src/(name+".svg")).write_text("首轮审定样本",encoding="utf8")
                (src/(name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n")
            pins = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}
            (src/"figures.json").write_text(json.dumps(pins))
            (src/"lag.json").write_text(json.dumps(dict(summary_sha256="different", models={})))
            with self.assertRaisesRegex(ValueError, "主分析"):
                load_inputs(src)
            (src/"lag.json").write_text(json.dumps(dict(summary_sha256=pins["summary.json"], models={})))
            (src/"effects.png").write_bytes(b"other")
            with patch("src.weather.task2_inputs.check_models"), patch("src.weather.task2_inputs.check_counts"):
                with self.assertRaisesRegex(ValueError, "effects.png"):
                    load_inputs(src)
