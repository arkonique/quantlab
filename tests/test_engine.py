"""Compare native results to the portable implementation. No broker connection needed."""
import os
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

from core.indicators import _engine
from core.indicators.trend.ema import EMA
from core.indicators.momentum.rsi import RSI
from core.indicators.trend.mgd import MGD
from quantlab1 import Costs, Lab, demo, engine


class Portable(unittest.TestCase):
    def test_disabled_and_unavailable(self):
        with patch.dict(os.environ, QUANTLAB1_ENGINE="python"):
            self.assertEqual(engine(),"python")
            self.assertIsNone(_engine.moving(pd.Series([1.,2.]),1))
        for lib in (OSError(), Mock()):
            with patch.object(_engine,"library_name",return_value="test.dll"), \
                 patch.object(_engine.ct,"CDLL",side_effect=[lib]):
                self.assertIsNone(_engine._load.__wrapped__())

    def test_mgd_gaps_and_seeds(self):
        frame = demo(100)
        frame.iloc[80,3] = np.nan
        for seed in ("sma","price"):
            result = MGD(5,seed=seed).compute(frame)
            self.assertTrue(result.iloc[80:].isna().all())
            expected = frame.close.rolling(5).mean().iloc[4] if seed=="sma" else frame.close.iloc[4]
            for i in range(4,80):
                if i>4:
                    price = frame.close.iloc[i]
                    expected += (price-expected)/(5*(price/expected)**4)
                self.assertEqual(result.iloc[i],expected)


@unittest.skipUnless(engine()=="native","optional native library disabled or unavailable")
class Native(unittest.TestCase):
    def test_simulation_paths(self):
        from quantlab1.research import _paths
        growth = np.random.default_rng(3).uniform(.8,1.2,(91,124))[:,::2]
        with patch.dict(os.environ, QUANTLAB1_ENGINE="python"):
            expected = _paths(growth, 87.21)
        actual = _engine.paths(growth, 87.21)
        if actual is None:
            self.skipTest("Older library without simulation kernel")
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)
        for x in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                _paths(np.array([[1.,x]]), 100)

    def test_indicator_parity(self):
        series = demo(320).close
        for prices in (series, series*0+50, series.cummax(), series.cummin(),
                       pd.concat([series,series[::-1].to_numpy()*pd.Series(1.,index=series.index)],axis=1)):
            for study in (EMA(5), EMA(20), RSI(2), RSI(3), RSI(14), RSI(20), RSI(31)):
                with patch.dict(os.environ, QUANTLAB1_ENGINE="python"):
                    expected = study.compute({"close":prices})
                value = _engine.moving(prices,study.window,rsi=isinstance(study,RSI))
                self.assertIsNotNone(value)
                np.testing.assert_array_equal(value.to_numpy(),expected.to_numpy())

    def test_unsupported_inputs(self):
        series = pd.Series([10.,np.nan,12.])
        self.assertIsNone(_engine.moving(series,2))
        self.assertIsNone(_engine.moving(series.fillna(1),3,rsi=True))
        for study in (EMA(5,adjust=True),RSI(5,min_periods=2)):
            frame = demo(100)
            with patch.dict(os.environ, QUANTLAB1_ENGINE="python"):
                expected = study.compute(frame)
            pd.testing.assert_series_equal(study.compute(frame),expected,check_exact=True)
        a = np.ones((4,8))
        sig = a>0
        self.assertIsNone(_engine.returns(a,a,sig[:,:1],sig,100,1,.01,None))
        self.assertIsNone(_engine.returns(a*0,a,sig,sig,100,1,.01,None))

    def test_complete_reports_across_batches(self):
        with tempfile.TemporaryDirectory() as home:
            lab = Lab(home)
            lab.load("TEST",demo(250))
            lab.costs = Costs(1,2,4,3)
            for study in ("ema5","ema20","rsi14"):
                lab.add(study)
            lab.level("stoploss",95)
            lab.strategy("trend","ema5 > ema20 and rsi14 < 70","ema5 < ema20 or close < stoploss")
            lab.strategy("overlap","close > open","close > lag(close,1)")
            for name,cash,qty in (("trend",10000,None),("overlap",100,3),("trend",1,1)):
                args = name,405,42,cash,qty
                with patch.dict(os.environ,QUANTLAB1_ENGINE="python"):
                    ref = lab.permutation(*args)
                calls = []
                implementation = _engine.returns
                def checked(*values):
                    result = implementation(*values)
                    self.assertIsNotNone(result)
                    calls.append(len(result))
                    return result
                with patch.object(_engine,"returns",checked):
                    result = lab.permutation(*args)
                self.assertEqual(calls,[401,5])
                self.assertEqual(ref.metrics,result.metrics)
                pd.testing.assert_frame_equal(ref.table,result.table,check_exact=True)
                for (_,a,_),(_,b,_) in zip(ref.panels,result.panels):
                    pd.testing.assert_frame_equal(a,b,check_exact=True)
