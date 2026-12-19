"""Paired local timings for the same complete, seeded permutation report."""
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import pandas as pd

if not sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quantlab1 import Costs, Lab, demo, engine


def benchmark():
    if engine()!="native":
        raise SystemExit("Native engine unavailable. Install the release or run python native/build.py.")
    with tempfile.TemporaryDirectory() as home:
        lab = Lab(home)
        prices = demo(250,42)
        prices.iloc[:,:4] *= 2
        lab.load("TEST",prices)
        lab.define("threshold","70")
        for study in ("ema5","ema20","rsi14"):
            lab.add(study)
        lab.level("stoploss",180)
        lab.costs = Costs(1,2,4)
        lab.strategy("trend","ema5>ema20 and rsi14<threshold","ema5<ema20 or close<stoploss")
        times = {"python":[],"native":[]}
        for trial in range(-4,40):
            reports = []
            for backend in (list(times) if trial%2 else list(reversed(times))):
                with patch.dict(os.environ,QUANTLAB1_ENGINE=backend):
                    assert engine()==backend
                    start = perf_counter()
                    result = lab.permutation("trend",200,seed=42)
                    elapsed = 1000*(perf_counter()-start)
                if trial >= 0:
                    times[backend].append(elapsed)
                reports.append(result)
            assert reports[0].metrics == reports[1].metrics
            pd.testing.assert_frame_equal(reports[0].table,reports[1].table,check_exact=True)
        py,cpp = map(median,times.values())
        print(f"250 bars, 200 shuffles, 40 pairs | Python {py:.3f} ms | native {cpp:.3f} ms | {py/cpp:.2f}x")


if __name__=="__main__":
    benchmark()
