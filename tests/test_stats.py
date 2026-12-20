"""Statistics checks with known results and deliberately mismatched calendars."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlab1 import Lab, demo, stats, statistics
from quantlab1.shell import Shell
from quantlab1.diagnostics import Diagnostic


class Measurements(unittest.TestCase):
    def test_summary(self):
        x = [2,4,6,8]
        d = stats.describe(x)
        for key,value in dict(count=4,mean=5,median=5,variance=20/3,std=np.sqrt(20/3),
                              min=2,max=8,range=6,iqr=3,mad=2,p5=2.3,p95=7.7,
                              stderr=np.sqrt(5/3),skew=0,kurtosis=-1.2,autocorr=1).items():
            self.assertAlmostEqual(d[key],value,msg=key)
        self.assertAlmostEqual(stats.calculate("quantile",x,q=.9),7.4)
        self.assertAlmostEqual(stats.calculate("zscore",x),3/np.sqrt(20/3))
        self.assertAlmostEqual(stats.std(x),np.std(x,ddof=1))
        self.assertAlmostEqual(stats.variance(x),np.var(x,ddof=1))
        self.assertEqual(stats.mean(x,window=2),7)
        self.assertEqual(stats.calculate("sum",x),20)

    def test_joint_sample_and_rank_ties(self):
        x = pd.Series([1,2,np.nan,4,5],index=[0,1,2,3,4])
        y = pd.Series([8,6,4,2],index=[4,3,2,1])
        self.assertAlmostEqual(stats.corr(x,y),1)
        self.assertAlmostEqual(stats.cov(x,y),14/3)
        self.assertEqual(stats.mean([1,np.inf,2,np.nan,3],window=2),2.5)
        self.assertAlmostEqual(stats.calculate("spearman",[1,2,2,4],[4,3,2,1]),-3/np.sqrt(10))

    def test_named_api(self):
        x = [1,3,5,7]
        self.assertEqual(stats.median(x),4)
        self.assertEqual(stats.quantile(x,.75),5.5)
        self.assertAlmostEqual(stats.spearman(x,x[::-1]),-1)
        self.assertAlmostEqual(stats.beta(x,x[::-1]),-1)
        self.assertAlmostEqual(stats.autocorr(x,lag=2),1)

    def test_regression_direction(self):
        y,x = [9,7,5,3],[1,2,3,4]
        fit = stats.regress(y,x)
        for key,value in dict(intercept=11,slope=-2,r2=1,rmse=0).items():
            self.assertAlmostEqual(fit[key],value)
        self.assertAlmostEqual(stats.calculate("beta",x,y),-.5)

    def test_rolling_missing_rows_and_no_future_values(self):
        s = pd.Series([1.,2.,3.,np.nan,5.,6.])
        np.testing.assert_allclose(stats.rolling("mean",s,window=2),[np.nan,1.5,2.5,np.nan,np.nan,5.5])
        np.testing.assert_allclose(stats.rolling("beta",2*s,s,window=2).dropna(),2)
        for name in stats.ROLLING:
            v = pd.Series([1.,3.,2.,4.,5.,10.])
            cols = [v,v**2] if name in stats.PAIR else [v]
            self.assertAlmostEqual(stats.rolling(name,*cols,window=4).iloc[4],
                                   stats.calculate(name,*[c.iloc[1:5] for c in cols]),msg=name)

    def test_undefined_and_invalid(self):
        self.assertTrue(np.isnan(stats.describe([1])["std"]))
        self.assertEqual(stats.std([2,2]),0)
        self.assertEqual(stats.cov([1,1],[1,2]),0)
        for fun in (lambda: stats.corr([1,1],[1,2]),lambda: stats.mean([]),
                    lambda: stats.regress([2,4],[0,0]),lambda: stats.std([4]),
                    lambda: stats.mean([1,2],3),lambda: stats.mean(["1","2"]),
                    lambda: stats.cov([1,2],[1,2,3]),lambda: stats.mean([1],0),
                    lambda: stats.corr(pd.Series([1,2]),[1,2]),
                    lambda: stats.calculate("quantile",[1,2],q=10)):
            with self.assertRaises(ValueError):
                fun()


class Session(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lab = Lab(self.folder)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.sh = Shell(self.lab,batch=True)

    def test_calendar_alignment(self):
        a,b,c = demo(30,1),demo(30,2).iloc[::2],demo(30,3).iloc[1:]
        for name,bars in zip(("A","B","BRK.B"),(a,b,c)):
            self.lab.load(name,bars)
        common = pd.concat([a.close,b.close,c.close],axis=1,join="inner")
        common.columns = ["A","B","BRK.B"]
        returns = common.pct_change().dropna().tail(9)
        for method,expected in (("cov",returns.cov()),("corr",returns.corr()),
                                ("spearman",returns.rank().corr())):
            pd.testing.assert_frame_equal(self.lab.matrix(*common.columns,method=method,window=9),expected)
        r = pd.concat([a.close,b.close],axis=1,join="inner").pct_change().dropna()
        self.assertAlmostEqual(self.lab.stat("corr","A","B"),r.iloc[:,0].corr(r.iloc[:,1]))
        self.assertAlmostEqual(self.lab.stat("mean","BRK.B.close"),c.close.mean())
        self.assertAlmostEqual(self.lab.stat("mean","logreturns"),np.log(c.close).diff().mean())
        self.assertEqual(self.lab.symbol,"BRK.B")
        self.assertEqual(self.lab.stats("B")["observations"],len(common)-1)
        self.assertTrue(callable(statistics))
        self.sh.execute("stats B 60% 1; stats corr A B 10; mt cov A B BRK.B 9")

    def test_indicator_and_formula(self):
        self.sh.execute("m; a rsi14; d diff=close-open; d avg=mean(close,20); d rho=corr(close,volume,20)")
        f = self.lab.frame
        np.testing.assert_allclose(self.lab.value("avg"),f.close.rolling(20).mean())
        np.testing.assert_allclose(self.lab.value("rho"),f.close.rolling(20).corr(f.volume))
        self.assertAlmostEqual(self.lab.stat("mean","rsi14",window=9),f.rsi14.tail(9).mean())
        self.assertAlmostEqual(self.lab.describe("diff")["mean"],(f.close-f.open).mean())
        self.sh.execute("strategy cross; b close>avg; x close<avg; end; bt cross")
        self.sh.execute("h stats; h cc; z; ds logreturns 60; qu rsi14 90% 60; ac close 2 50")
        self.assertIn("cov X Y",self.out.getvalue())

    def test_vector_commands_and_exports(self):
        self.sh.execute("d sample=[2,4,6,8]; d other=[1,2,3,4]; mn sample; dv sample; cy sample other; cc sample other; rg sample other")
        self.assertAlmostEqual(self.sh.last.metrics["slope"],2)
        self.sh.execute("variance sample; stats mean sample 2")
        self.assertEqual(self.sh.last.metrics["mean"],7)
        for cmd,n in (("describe sample",1),("ro std sample 2",4),("matrix corr sample other",2)):
            self.sh.execute(cmd)
            for ext in ("csv","html","png","pdf"):
                path = self.folder/("result."+ext)
                self.sh.execute(f'rp "{path}"')
                self.assertGreater(path.stat().st_size,10)
            self.assertEqual(len(pd.read_csv(self.folder/"result.csv")),n)

    def test_bad_commands(self):
        self.sh.execute("m")
        for cmd in ("qu close 120%","ro corr close 5","std close 1","corr close",
                    "cov close volume 9000","mn unknown","ro bogus close 20","matrix cov close close"):
            with self.subTest(cmd=cmd),self.assertRaises(Diagnostic):
                self.sh.execute(cmd)
