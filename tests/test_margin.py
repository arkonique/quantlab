"""Cash flows, signal timing and shell units for simulated margin accounts."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlab1 import Costs, Lab, demo, replay, sizing
from quantlab1.shell import Shell


def bars(prices, opens=None):
    prices = np.asarray(prices, dtype=float)
    start = prices if opens is None else np.asarray(opens,dtype=float)
    return pd.DataFrame(dict(open=start,high=np.maximum(start,prices),low=np.minimum(start,prices),
                             close=prices,volume=100),index=pd.date_range("2025-01-01",periods=len(prices)))


class Margin(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.lab = Lab(home.name)
        self.shell = Shell(self.lab,batch=True)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.err = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_units(self):
        run = self.shell.execute
        run("fee 1; slippage 0.02%; spread 4bps; commission 0.03%; leverage 3; margin maintenance 25%; interest 6%; borrow 2%")
        c = self.lab.costs
        self.assertAlmostEqual(c.charge(10000),8)
        self.assertEqual((c.leverage,c.maintenance,c.interest,c.borrow),(3,.25,.06,.02))
        self.assertEqual(self.err.getvalue(),"")
        run("interest 7")
        self.assertIn("7%",self.err.getvalue())
        self.assertAlmostEqual(self.lab.costs.interest,.07)
        run("costs 1 2 4 3")
        self.assertIn("legacy basis points",self.err.getvalue())
        self.assertAlmostEqual(self.lab.costs.charge(10000),8)
        self.assertEqual(self.lab.costs.leverage,3)
        run("cr; co 1 0.02% 0.04% 3bps 6% 2%; le 3; mg 25%")
        self.assertEqual(self.lab.costs,c)
        run("costs fee=0 borrow=5% leverage=2; cost commission 2bps")
        self.assertEqual(self.lab.costs.commission,2)
        self.assertAlmostEqual(self.lab.costs.borrow,.05)
        before = self.lab.costs
        for cmd in ("costs fee=4 borrow=oops","fee 5%","leverage 3%","leverage 0",
                    "mg 101%","mg 0%","borrow -1%","interest nan","commission 120%","costs 1 2"):
            with self.subTest(cmd=cmd),self.assertRaises(ValueError):
                run(cmd)
            self.assertEqual(before,self.lab.costs)
        run("costs reset")
        self.assertEqual(self.lab.costs,Costs())

    def test_short_cash_flows_and_cover(self):
        d = bars([100,100,90,80])
        sig = pd.DataFrame(dict(short=[1,0,0,0],cover=[0,0,1,0]),index=d.index)
        result = replay(d,sig,1000,Costs(fee=1,borrow=.10),periods=10,qty=5)
        # Entry fee 1, two loans of 5 and 4.50, cover fee 1.
        self.assertEqual(list(result.table.side),["short","cover"])
        self.assertAlmostEqual(result.table.net_pnl.iloc[-1],88.5)
        self.assertAlmostEqual(result.metrics["Final equity"],1088.5)
        self.assertAlmostEqual(result.metrics["Borrow fees"],9.5)
        self.assertAlmostEqual(result.metrics["Total costs"],11.5)
        self.assertEqual(result.metrics["Short trades"],1)
        self.assertEqual(result.metrics["Short win %"],100)
        self.assertEqual(result.metrics["Long trades"],0)
        self.assertEqual(result.metrics["Open shares"],0)

    def test_compounding_and_unlevered_comparison(self):
        sig = pd.DataFrame(dict(buy=[1,0,0],sell=[0,0,0]))
        d = bars([100,100,110])
        sig.index = d.index
        r = replay(d,sig,1000,Costs(leverage=2,interest=.10),periods=10)
        self.assertEqual(r.metrics["Open shares"],20)
        self.assertAlmostEqual(r.metrics["Margin interest"],20.1)
        self.assertAlmostEqual(r.metrics["Final equity"],1179.9)
        self.assertAlmostEqual(r.metrics["Buy & hold %"],10)
        self.assertEqual(Costs(leverage=3,fee=1).capacity(1000,100),29)
        self.assertEqual(Costs(leverage=6,maintenance=.25).capacity(1000,100),40)

    def test_gap_and_close_margin_calls(self):
        c = Costs(leverage=3,maintenance=.25)
        for side,prices,reason,exit_price in [
                ("long",[100,100,80],"margin open",80),
                ("short",[100,120,110],"margin close",120)]:
            with self.subTest(side=side):
                d = bars(prices,[100,100,prices[-1]])
                name,exit_side = ("buy","sell") if side=="long" else ("short","cover")
                sig = pd.DataFrame({name:[1,0,0],exit_side:[0,0,0]},index=d.index)
                r = replay(d,sig,1000,c)
                self.assertEqual(r.metrics["Liquidations"],1)
                self.assertEqual(r.table.reason.iloc[-1],reason)
                self.assertEqual(r.table.price.iloc[-1],exit_price)
                self.assertEqual(r.metrics["Open shares"],0)
                self.assertEqual(r.metrics["Final equity"],400)

    def test_conflicts_and_rule_errors(self):
        self.lab.load("X",bars([10,10,10]))
        self.shell.execute("s both; lo c>0; sn c>0; xl c<0; cv c<0; e")
        self.assertTrue(self.lab.backtest("both").table.empty)
        self.shell.execute("s only; short if c>0; exit short if c<0; end")
        self.assertFalse(self.shell.done)
        self.assertLess(self.lab.backtest("only").metrics["Open shares"],0)
        with self.assertRaisesRegex(ValueError,"cover"):
            self.shell.execute("s bad; sn c>0; e")
        with self.assertRaisesRegex(ValueError,"clsoe"):
            self.shell.execute("cancel; s bad; short if clsoe>0; cv c<0; e")

    def test_walk_and_permutation(self):
        lab = self.lab
        lab.load("X",demo(90))
        lab.costs = Costs(1,2,4,3,interest=.06,borrow=.03,leverage=2)
        lab.strategy("two",long="c>o",exit_long="c<o",short="c<o",cover="c>o")
        lab.strategy("down",short="c<o",cover="c>o")
        for name in ("two","down"):
            actual = lab.permutation(name,runs=9,seed=55,cash=5000)
            self.assertAlmostEqual(actual.metrics["Observed net %"],lab.backtest(name,5000).metrics["Net return %"])
            from quantlab1 import permutation
            def score(data):
                return replay(data,lab.signals(name,data),5000,lab.costs).metrics["Net return %"]
            pd.testing.assert_frame_equal(actual.table,permutation(lab.market.raw,score,9,55).table,check_exact=True)
            folds = lab.walk([name],30,15,5000).table
            for i,row in folds.iterrows():
                self.assertAlmostEqual(row["test"],score(lab.market.raw.iloc[30+15*i:45+15*i]))

    def test_paper_short_persistence_and_mark(self):
        lab = self.lab
        d = bars([100,100,90,80])
        lab.load("X",d.iloc[:2])
        lab.reset(1000)
        lab.periods = 10
        self.shell.execute("borrow 10%; fee 1; paper short 5")
        with self.assertRaises(ValueError):
            lab.trade("buy",1)
        with self.assertRaises(ValueError):
            lab.trade("cover",6)
        lab.load("X",d)
        self.shell.execute("mk; paper mark")
        self.assertEqual(lab.account()["borrow"],8.5)
        self.assertEqual(lab.account()["positions"]["X"]["shares"],-5)
        pnl = lab.trade("cover",2)["pnl"]
        self.assertAlmostEqual(pnl,35.2)
        self.shell.execute("paper cover 3")
        self.assertAlmostEqual(Lab(lab.home).account()["cash"],1088.5)

    def test_paper_open_and_close(self):
        lab = self.lab
        lab.reset(1000)
        lab.costs = Costs(leverage=3)
        lab.load("X",bars([100,120],[100,100]))
        lab.strategy("fade",short="c>0",cover="c<0")
        self.assertEqual(lab.step("fade",30)["reason"],"margin close")
        self.assertEqual(lab.account()["cash"],400)
        self.assertIn("Already",lab.step("fade",30))
        self.assertEqual(len(lab.account()["trades"]),2)

    def test_paper_long_interest_and_gap(self):
        lab = self.lab
        d = bars([100,100,100,80])
        lab.load("X",d.iloc[:2])
        lab.reset(1000)
        lab.periods = 10
        lab.costs = Costs(interest=.10,leverage=3)
        lab.trade("buy",30)
        lab.load("X",d)
        self.assertEqual(lab.mark()["reason"],"margin open")
        self.assertAlmostEqual(lab.account()["interest"],20)
        self.assertAlmostEqual(lab.account()["cash"],380)

    def test_paper_and_replay_match_on_each_bar(self):
        lab = self.lab
        d = bars([100,102,111,107,90,83,89,110],[100,101,109,109,99,85,87,108])
        lab.load("X",d)
        lab.reset(1000)
        lab.costs = Costs(fee=1,slippage=2,commission=3,interest=.05,borrow=.02,leverage=3)
        lab.strategy("both",long="c<=102",exit_long="c>105",short="c>105",cover="c<100")
        expected = lab.backtest("both",1000,qty=18)
        for i in range(2,len(d)+1):
            lab.load("X",d.iloc[:i])
            lab.step("both",18)
            self.assertAlmostEqual(lab.paper_status()["Equity"],expected.panels[0][1].Net.iloc[i-1])
        self.assertEqual([t["side"] for t in lab.account()["trades"]],expected.table.side.tolist())

    def test_portfolio_margin_and_restricted_proceeds(self):
        lab = self.lab
        lab.reset(1000)
        lab.costs = Costs(leverage=3)
        lab.load("A",bars([100,100]))
        lab.trade("short",10)
        lab.load("B",bars([100,100]))
        self.assertEqual(lab.paper_status()["Buying power"],2000)
        with self.assertRaises(ValueError):
            lab.trade("buy",21)
        lab.trade("buy",20)
        self.assertEqual(lab.paper_status()["Margin loan"],1000)
        lab.load("A",bars([100,100,130]))
        lab.mark()
        self.assertEqual(lab.paper_status()["Gross exposure"],0)
        self.assertEqual(lab.paper_status()["Equity"],700)

    def test_risk_and_reports(self):
        self.assertEqual(sizing(1000,100,50,55,40,short=True)["shares"],20)
        self.shell.execute("demo; rk 1000 100 50 55 40; risk vol 300 20%; risk stress 10 56 -12%")
        self.assertIn("1,500",self.out.getvalue())
        self.shell.execute("le 2; bo 2%; ir 6%; s fade; sn c>o; cv c<o; e; bt fade")
        for ext in ("csv","html","png","pdf"):
            path = Path(self.lab.home)/("result."+ext)
            self.shell.last.export(path)
            self.assertGreater(path.stat().st_size,100)
        self.assertIn("Borrow fees",(Path(self.lab.home)/"result.html").read_text(encoding="utf8"))
