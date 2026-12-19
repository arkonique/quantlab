"""Independent arithmetic examples, price distribution checks and front-end parity."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlab1 import Book, Lab, catalog, demo, profile, trades
from quantlab1.display import terminal
from quantlab1.shell import Shell
from quantlab1.studies import Study

ROOT = Path(__file__).resolve().parents[1]


def values(name, data, *args, **kwargs):
    return Study(None, name, *args, **kwargs).apply(data)


class Calculations(unittest.TestCase):
    def test_paths(self):
        for path, expected in [
            ([100,102,104,106,108,110],-1), ([100,99,98,97,96,110],.6),
            ([100,98,96,94,92,90],-1), ([100,100,101,101,101,102],-.4),
            ([100,101,102,103,104,100],0),
        ]:
            frame = pd.DataFrame({"close":path+[500]})
            score = values("fitp5",frame,skip=1).fitp5
            self.assertTrue(score.iloc[:-1].isna().all())
            self.assertAlmostEqual(score.iat[-1],expected)
            self.assertAlmostEqual(values("formation5",frame,1).iat[-1,0],path[-1]/100-1)
        self.assertEqual(values("fitp",demo()).iloc[:,0].first_valid_index(),demo().index[252])
        for args in ({"skip":-1},{"skip":.5},{"window":0},{"window":True}):
            with self.assertRaises(ValueError):
                values("fitp",demo(),**args)

    def test_directional_and_regression(self):
        d = demo(45)
        d["close"] = np.arange(1.,46.)
        d["high"],d["low"] = d.close+.5,d.close-.5
        self.assertEqual(values("adx",d).iloc[:,0].first_valid_index(),d.index[27])
        for name,result in (("adx",100),("slope",1),("linreg",45),("tsf",46),
                            ("rsquared",1),("maxdd",0),("er",1),("cmo",100)):
            self.assertAlmostEqual(values(name,d,14).iat[-1,0],result)
        np.testing.assert_allclose(values("di",d).iloc[-1],[100/1.5,0])

    def test_sessions(self):
        d = demo(6)
        d.index = pd.to_datetime(["2025-01-01 09:30","2025-01-01 09:31","2025-01-01 09:32",
                                  "2025-01-02 09:30","2025-01-02 09:31","2025-01-02 09:32"])
        d["high"] = [4,5,99,6,8,90]
        d["low"] = [2,3,1,5,4,1]
        d["close"] = [3,4,50,5,6,40]
        d["volume"] = [1,3,10,5,30,50]
        result = values("orb2",d)
        np.testing.assert_allclose(result.orb2_high,[np.nan,5,5,np.nan,8,8])
        np.testing.assert_allclose(result.orb2_low,[np.nan,2,2,np.nan,4,4])
        self.assertEqual(values("prevday",d).prevday_high.iat[3],99)
        self.assertAlmostEqual(values("dvwap",d).iat[1,0],3.75)
        self.assertAlmostEqual(values("dvwap",d).iat[3,0],16/3)
        self.assertEqual(values("todvol",d,1).iat[4,0],10)

    def test_candle_and_flow(self):
        d = pd.DataFrame(dict(open=[4,2,6],close=[3,5,1],low=[2,1,1],high=[5,6,7],volume=[1,2,4]))
        np.testing.assert_allclose(values("engulfing",d).iloc[:,0],[np.nan,1,-1])
        np.testing.assert_allclose(values("obv",d).iloc[:,0],[0,2,-2])
        self.assertEqual(values("rvol2",d).iat[2,0],4/1.5)
        self.assertEqual(values("vwma2",d).iat[2,0],14/6)

    def test_new_studies_on_short_and_flat_history(self):
        studies = [(k,v) for k,(_,v) in catalog().items() if hasattr(v,"suffixes")]
        self.assertGreaterEqual(len(studies),180)
        flat = demo(70)
        flat.loc[:,:] = 100
        flat["volume"] = 0
        for k, factory in studies:
            with self.subTest(k=k):
                for frame in (flat.iloc[:2],flat):
                    data = frame[list(factory().required_columns())]
                    result = values(k,data)
                    self.assertTrue(result.index.equals(frame.index))
                    self.assertFalse(np.isinf(result.to_numpy()).any())


class Profiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.lab = Lab(folder.name)
        self.lab.load("TEST",demo())
        self.shell = Shell(self.lab,batch=True)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_bars_at_boundaries_and_partial_overlap(self):
        bars = pd.DataFrame(dict(low=[9,10,12,14], high=[15,10,12,14], volume=[60,2,3,4]))
        result = profile(bars,4,low=10,high=14)
        np.testing.assert_allclose(result,[12,10,13,14])
        self.assertEqual(result.attrs["poc"],13.5)
        self.assertEqual(profile(bars,4,window=1).attrs["poc"],14)
        equal = profile(bars.iloc[:1],4,low=10,high=14)
        self.assertEqual(equal.attrs["poc"],11.5)
        with self.assertRaisesRegex(ValueError,"No volume"):
            profile(bars,10,low=1,high=8)

    def test_compare_independent_density_integral(self):
        bars = demo(800)
        for n in (1,3,23,500):
            edges = np.linspace(90,120,n+1)
            def volume(a,b):
                diff = np.minimum(bars.high,b)-np.maximum(bars.low,a)
                return (bars.volume*diff.clip(lower=0)/(bars.high-bars.low)).sum()
            expected = [volume(a,b) for a,b in zip(edges[:-1],edges[1:])]
            np.testing.assert_allclose(profile(bars,n,low=90,high=120),expected,atol=1e-7)

    def test_sources_and_poc(self):
        m = self.lab.market
        m.tape = trades(ROOT/"examples/tape.csv")
        m.book = Book(pd.read_csv(ROOT/"examples/depth.csv"))
        vp = self.lab.add("vp",55.985,56.035,bins=5,panel="vl")
        np.testing.assert_allclose(vp,[30,20,50,75,5])
        self.assertAlmostEqual(self.lab.add("poc"),56.02)
        report = self.lab.chart()
        self.assertAlmostEqual(report.poc,56.02)
        self.assertEqual(report.side_profile[0],"vl")
        self.assertIn("Ask depth", terminal(report))
        self.assertNotIn("poc",self.lab.frame)
        self.assertNotIn("poc",m.levels)
        self.assertEqual(self.lab.profile(source="bars").attrs["source"],"Bar estimate")
        depth = self.lab.profile(source="book")
        self.assertEqual(depth.name,"depth")
        self.assertNotIn("poc",depth.attrs)
        self.assertEqual(depth.sum(),sum(s.sum() for s in m.book.sides.values()))
        with self.assertRaisesRegex(ValueError,"Resting"):
            self.lab.poc()
        m.tape = None
        self.assertIsNone(self.lab.chart().poc)

    def test_render_and_change(self):
        for side in ("vl","vr"):
            self.shell.execute(f"a profile 90 115 25 PANEL={side}; a poc; show")
            report = self.lab.chart()
            self.assertEqual(report.side_profile[0],side)
            self.assertEqual(report.poc,report.side_profile[1].attrs["poc"])
            for ext in ("html","png","pdf"):
                path = report.export(self.lab.home/("sample."+ext))
                if ext=="html":
                    html = path.read_text(encoding="utf8")
                    self.assertIn('"xaxis":"x3"',html)
                    self.assertIn('"yaxis":"y"',html)
                    self.assertIn('"domain":[0,0.19]' if side=="vl" else '"domain":[0.81,1]',html)
            self.assertIn("#",terminal(report,True))
            self.assertIn("POC",terminal(report))
        self.shell.execute("vp 110 115 5; pc; rm profile")
        self.assertIsNone(self.lab.chart().side_profile)
        self.assertGreater(self.lab.chart().poc,110)
        self.lab.load("TEST",demo(5))
        self.assertIsNone(self.lab.chart().poc)
        self.assertIn("unavailable",self.lab.chart().note)
        self.shell.execute("rm poc; a volume profile 24; clear")
        self.assertIsNone(self.lab.chart().side_profile)

    def test_invalid_inputs_keep_working_chart(self):
        self.shell.execute("vp 24; pc")
        before = self.lab.chart().poc
        for cmd in ("vp 0","vp 501","vp 5 4","vp panel=z","pc panel=vl","vp source=unknown",
                    "vp source=tape","vp source=book","vp 24 bins=2","vp low=-5"):
            with self.subTest(cmd=cmd),self.assertRaisesRegex(ValueError,"help"):
                self.shell.execute(cmd)
            self.assertEqual(self.lab.chart().poc,before)
            self.assertEqual(self.lab.market.bins,24)

    def test_directory_and_script(self):
        self.shell.execute("il groups; il frog in the pan; il candles; h i di; h poc; il overlays")
        for phrase in ("fitp","engulfing","di_plus","Point of control","Volume by price"):
            self.assertIn(phrase,self.out.getvalue())
        self.shell.run(ROOT/"examples/indicators.ql1")
        self.assertIn("Final equity",self.shell.last.metrics)
        self.assertTrue(self.lab.signals("gradual").buy.any())
        self.lab.permutation("gradual",runs=3)
