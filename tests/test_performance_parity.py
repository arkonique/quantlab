"""Keep optimized research paths aligned with one full, independent replay per trial."""
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlab1 import Costs, Lab, demo, permutation, replay
from quantlab1.studies import BATCH_STUDIES, Indicator, Study


class Parity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.lab = lab = Lab(folder.name)
        lab.load("TEST", demo(250))
        lab.costs = Costs(1, 2, 4, 3)
        lab.define("threshold", "70")
        lab.level("stoploss", 90)
        for name in ("ema5", "ema20", "rsi14", "priorhigh20"):
            lab.add(name)
        lab.strategy("trend", ["ema5 > ema20 and rsi14 < threshold", "crossup(c,ema20)"],
                     "ema5 < ema20 or c < stoploss")

    def test_batched_studies_match_separate_histories(self):
        bars = self.lab.market.raw
        paths = [bars, bars.iloc[::-1].set_axis(bars.index)]
        fields = {k: pd.concat([p[k] for p in paths], axis=1, ignore_index=True) for k in bars}
        for name in sorted(BATCH_STUDIES):
            with self.subTest(name=name):
                study = Study(None, name)
                expected = np.column_stack([study.apply(p).iloc[:,0] for p in paths])
                np.testing.assert_array_equal(study.compute(fields).to_numpy(), expected)

    def test_rolling_gaps_and_cutoff_ties(self):
        bars = self.lab.market.raw.copy()
        bars.iloc[30:45] = bars.iloc[29].to_numpy()
        bars.iloc[70,3] = np.nan
        prices = bars.close.rolling(9)
        returns = bars.close.pct_change(fill_method=None).rolling(9)
        expected = {
            "es": -returns.apply(lambda x: x[x <= np.quantile(x, .25)].mean(), raw=True),
            "mad": prices.apply(lambda x: np.median(abs(x-np.median(x))), raw=True),
            "maxdd": prices.apply(lambda x: (x/np.maximum.accumulate(x)-1).min(), raw=True),
        }
        for name, values in expected.items():
            options = {"confidence":.75} if name=="es" else {}
            actual = Indicator.create(name, window=9, **options).compute(bars)
            np.testing.assert_array_equal(actual.to_numpy(), values.to_numpy())

    def test_permutation_matches_individual_reports(self):
        lab = self.lab
        lab.define("prior", "lag(c, 1)")
        lab.strategy("lagged", "prior > ema5 or close > priorhigh20", "crossdown(ema5,ema20)")
        for name in ("trend","lagged"):
            def score(bars):
                sig = lab.signals(name, lab.market.calculate(bars))
                return replay(bars, sig, cash=450, costs=lab.costs, qty=3).metrics["Net return %"]
            single = permutation(lab.market.raw, score, runs=13, seed=51)
            batch = lab.permutation(name, runs=13, seed=51, cash=450, qty=3)
            self.assertEqual(single.metrics, batch.metrics)
            pd.testing.assert_frame_equal(single.table, batch.table, check_exact=True)

    def test_walk_starts_flat_and_retries_unaffordable_buys(self):
        lab = self.lab
        lab.strategy("hold", "c > 0", "c < 0")
        for cash in (1,100,5000):
            rows = lab.walk(["hold"], 50, 20, cash).table
            for i,row in rows.iterrows():
                for offset,steps,field in [(0,50,"train"),(50,20,"test")]:
                    start = i*20+offset
                    bars = lab.market.raw.iloc[start:start+steps]
                    signals = pd.DataFrame({"buy":True,"sell":False},index=bars.index)
                    expected = replay(bars, signals, cash, lab.costs)
                    self.assertEqual(row[field], expected.metrics["Net return %"])

    def test_session_pivots_use_previous_session(self):
        bars = self.lab.market.raw
        for method in ("classic","woodie","fibonacci","camarilla","demark"):
            piv = Indicator.create("piv",method=method,freq="D").compute(bars)
            self.assertTrue(piv.iloc[0].isna().all())
            if method=="classic":
                expected = (bars.high+bars.low+bars.close).shift()/3
                pd.testing.assert_series_equal(piv.pp,expected,check_names=False)

    def test_weighted_windows_and_pivot_ties(self):
        bars = self.lab.market.raw.copy()
        bars.iloc[11:20] = bars.iloc[10].to_numpy()
        bars.iloc[50,3] = np.nan
        for w in (4,20,300):
            weights = np.arange(1,w+1)
            expected = bars.close.rolling(w).apply(lambda x: np.dot(x,weights)/weights.sum(),raw=True)
            result = Indicator.create("wma",window=w).compute(bars)
            pd.testing.assert_series_equal(expected,result,check_names=False)
        for left,right in ((2,2),(24,3),(3,20)):
            piv = Indicator.create("phl",left=left,right=right,min_periods=1).compute(bars)
            for field,compare in (("high",np.greater),("low",np.less)):
                x = bars[field].to_numpy()
                expected = np.full(len(x),np.nan)
                for i in range(left,len(x)-right):
                    if compare(x[i],x[i-left:i]).all() and compare(x[i],x[i+1:i+1+right]).all():
                        expected[i] = x[i]
                np.testing.assert_array_equal(piv[field],expected)
