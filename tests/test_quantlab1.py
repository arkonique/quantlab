import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from PIL import Image
import requests

from quantlab1 import (Lab, demo, Costs, sizing, replay, bootstrap, monte_carlo, condition, Book,
                       profile, trades, normalize)
from quantlab1.data import setup, fetch, quote, save, get_json
from quantlab1.display import chart, terminal, LiveChart
from quantlab1.research import shuffled
from quantlab1.shell import Shell, main, MANUAL
from quantlab1.studies import Study, catalog, Indicator
from quantlab1.commands import COMMANDS, reference

ROOT = Path(__file__).resolve().parents[1]


class Session(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.lab = Lab(self.home)
        self.shell = Shell(self.lab,batch=True)
        self.lab.load("LAB",demo(),source="Synthetic")

    def run_line(self,line):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.shell.execute(line)
        return output.getvalue()

    def test_bracketed_multiline_paste(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from prompt_toolkit import PromptSession
        block = ('# first line\r\ndefine label="a;b #test"\r\n\r\nadd ema5; add ema20\n'
                 'strategy trend\n  buy if ema5 > ema20\n  sell if ema5 < ema20\nend\n')
        with create_pipe_input() as pipe,create_app_session(input=pipe,output=DummyOutput()):
            pipe.send_text("\x1b[200~"+block+"\x1b[201~\r")
            self.run_line(PromptSession().prompt())
        self.assertEqual(self.lab.value("label"),"a;b #test")
        self.assertIn("trend",self.lab.rules)
        np.testing.assert_array_equal(self.lab.signals("trend").buy,self.lab.frame.ema5>self.lab.frame.ema20)

    def test_multiline_stop_on_failure_or_exit(self):
        with self.assertRaisesRegex(ValueError,"input:3"):
            self.run_line("define a1=3\r\n# comment\r\nadd missingstudy\r\npaper buy 2")
        self.assertEqual(self.lab.value("a1"),3)
        self.run_line("show\nq\npaper buy 2")
        self.assertEqual(self.lab.account()["trades"],[])

    def test_block_commands(self):
        self.run_line("boot block 5 12 13 42")
        result = self.shell.last
        self.assertEqual(result.metrics["Sampling"],"moving")
        self.assertEqual(result.metrics["Block length"],5)
        self.assertEqual(len(result.table),12)
        self.run_line("bboot 5 12 13 42 circular")
        pd.testing.assert_frame_equal(self.shell.last.table,self.lab.bootstrap(block=5,paths=12,steps=13,seed=42).table)
        self.assertEqual(self.shell.last.metrics["Sampling"],"circular")
        self.assertEqual(self.shell.last_path.name,"blockboot.html")
        self.run_line("boot 10 12")
        self.assertEqual(self.shell.last.metrics["Sampling"],"independent")
        with self.assertRaises(ValueError):
            self.run_line("bboot 0")

    def test_moving_blocks(self):
        from quantlab1 import block_bootstrap
        bars = normalize(demo(9))
        returns = bars.close.pct_change().dropna().to_numpy()
        result = block_bootstrap(bars,block=3,steps=7,paths=20,seed=1)
        starts = np.random.default_rng(1).integers(6,size=(20,3))
        paths = [np.concatenate([returns[i:i+3] for i in row])[:7] for row in starts]
        expected = bars.close.iloc[-1]*np.prod(1+np.array(paths),axis=1)
        np.testing.assert_allclose(result.table.final,expected)
        with self.assertRaises(ValueError):
            block_bootstrap(bars,block=9)
        with self.assertRaises(ValueError):
            block_bootstrap(bars,method="typo")

    def test_catalog_and_historical_prefix(self):
        for name in catalog(self.lab.custom):
            with self.subTest(name=name):
                s = Study(self.lab.custom,name)
                if name in Indicator.available():
                    self.assertEqual(Indicator._registry[name].meta()["slug"],name)
                bars = self.lab.frame
                if name=="orb":
                    # A three-bar opening range cannot complete on once-daily data.
                    bars = bars.set_axis(pd.date_range("2024-01-01", periods=len(bars), freq="15min"))
                values = s.apply(bars)
                self.assertFalse(values.dropna(how="all").empty)
                for i in (81,180,290):
                    pd.testing.assert_frame_equal(values.iloc[:i],s.apply(bars.iloc[:i]))

    def test_legacy_and_levels(self):
        out = self.run_line("i ema:5; add ema20; i bol:20,mult=2.5; add sl 100; add support 99 floor; show")
        self.assertIn("bol20_upper",out)
        self.assertEqual(self.lab.market.levels,{"stoploss":100,"floor":99})
        self.run_line("i rm 1; rm floor; i clear")
        self.assertEqual(list(self.lab.frame),["open","high","low","close","volume"])
        self.assertEqual(self.lab.market.levels,{"stoploss":100})

    def test_custom_and_reload(self):
        path = self.lab.custom/"moving.py"
        path.write_text("def compute(df,n=4): return df.close.rolling(n).mean()",encoding="utf8")
        self.run_line("add moving 3 as mean3")
        pd.testing.assert_series_equal(self.lab.frame.mean3,self.lab.frame.close.rolling(3).mean(),check_names=False)
        self.lab.remove("mean3")
        path.write_text("def compute(df): return df.close*2")
        self.run_line("add moving")
        np.testing.assert_allclose(self.lab.frame.moving,self.lab.frame.close*2)
        path.write_text("def compute(df): return df.iloc[:-1]")
        with self.assertRaises(ValueError):
            self.lab.add("moving",alias="invalid")
        self.assertNotIn("invalid",self.lab.market.studies)

    def test_rsi_wilder(self):
        d = demo(5)
        d["close"] = [10,11,10,13,12]
        r = Study(self.lab.custom,"rsi3").apply(d)
        self.assertAlmostEqual(r.rsi3.iloc[3],80)
        self.assertAlmostEqual(r.rsi3.iloc[4],100*8/13)

    def test_data_integrity(self):
        df = demo()
        self.assertTrue(normalize(df.iloc[::-1]).index.is_monotonic_increasing)
        for bad in (df.iloc[:1],pd.concat([df,df]),df.assign(high=0),df.assign(low=np.nan),df.assign(volume=-1)):
            with self.assertRaises(ValueError):
                self.lab.load("LAB",bad)
        self.assertEqual(len(self.lab.frame),320)

    def test_variable_types_and_references(self):
        self.run_line("""define var1=3.2; define enabled=true; define empty=null;
            define title="Abc; xyz #1"; define xs=[1,2,3]; let weights=xs*var1; define avg=mean(weights);
            define mixed=['hello',3]; define cfg={'qty':2}; define item=(1,2); define n=5;add ema $n""".replace("\n"," "))
        self.assertIs(self.lab.value("enabled"),True)
        self.assertIsNone(self.lab.value("empty"))
        self.assertEqual(self.lab.value("cfg"),{"qty":2})
        self.assertEqual(self.lab.value("item"),(1,2))
        self.assertEqual(self.lab.value("mixed"),["hello",3])
        self.assertEqual(self.lab.value("title"),"Abc; xyz #1")
        self.assertAlmostEqual(self.lab.value("avg"),6.4)
        self.assertIn("ema5",self.lab.frame)

    def test_formula_recalculation(self):
        self.run_line("add ema20; define spread = close-ema20; strategy t; buy if spread>0; sell if spread<0; end")
        self.lab.load("LAB",demo(66,8))
        d = self.lab.frame
        np.testing.assert_allclose(self.lab.value("spread"),d.close-d.ema20)
        np.testing.assert_array_equal(self.lab.signals("t").buy,d.close>d.ema20)
        with self.assertRaises(ValueError):
            self.lab.define("spread","spread*2")

    def test_rules_and_guardrails(self):
        self.run_line("i rsi; add ema5; add ema20; add stoploss 12.56; start strategy one; buy if ema20>ema5 and ema5<c; buy if rsi=10; sell if stoploss>c; end strategy one")
        d = self.lab.frame
        np.testing.assert_array_equal(self.lab.signals("one").buy,((d.ema20>d.ema5)&(d.ema5<d.close))|(d.rsi==10))
        for expression in ("__import__('os')","close.iloc[2]","lag(close,-1)>1","foo>c","close.mean()>1"):
            with self.assertRaises(ValueError):
                condition(expression,d,{})
        with self.assertRaises(ValueError):
            self.lab.add("dma",displacement=-1)

    def test_paper_persistence(self):
        self.lab.costs = Costs(1)
        self.lab.trade("buy",2,10)
        self.assertEqual(Lab(self.home).account()["cash"],9979)
        self.assertEqual(self.lab.trade("sell",1,13)["pnl"],1.5)
        with self.assertRaises(ValueError):
            self.lab.trade("sell",2)
        self.assertEqual(len(self.lab.account()["trades"]),2)
        self.lab.reset(90)
        with self.assertRaises(ValueError):
            self.lab.trade("buy",1,90)

    def test_step_once(self):
        self.lab.strategy("step","close>0","close<0")
        trade = self.lab.step("step",2)
        self.assertEqual(trade["price"],self.lab.frame.open.iloc[-1])
        self.assertIn("Already",self.lab.step("step",2))
        self.assertEqual(len(self.lab.account()["trades"]),1)

    def test_walk_and_permutation(self):
        self.lab.add("sma",14)
        self.lab.strategy("r","close>sma14","close<=sma14")
        test = self.lab.permutation("r",runs=9)
        self.assertAlmostEqual(test.metrics["Observed net %"],self.lab.backtest("r").metrics["Net return %"])
        self.assertTrue(.1<=test.metrics["One-sided p"]<=1)
        self.assertEqual(len(self.lab.walk(["r"],120,40).table),5)

    def test_stats_alignment(self):
        self.lab.load("TWIN",demo().iloc[10:])
        stats = self.lab.stats("LAB")
        self.assertEqual(stats["observations"],309)
        self.assertAlmostEqual(stats["correlation"],1)
        self.assertAlmostEqual(stats["portfolio_vol"],stats["annual vol"])

    def test_script_paths_and_prompt_after_script(self):
        f = self.home/"test.ql1"
        demo().rename_axis("date").to_csv(self.home/"one two.csv")
        f.write_text('load ABC "one two.csv"\nadd ema10\n')
        out = io.StringIO()
        with contextlib.redirect_stdout(out),patch("builtins.input",side_effect=["show","exit"]):
            self.assertEqual(main(["--home",str(self.home),str(f)]),0)
        self.assertIn("Fields open",out.getvalue())
        self.assertIn("ema10",out.getvalue())
        f.write_text("demo\nadd nosuchstudy")
        with contextlib.redirect_stdout(out),self.assertRaisesRegex(ValueError,"test.ql1:2"):
            self.shell.run(f)

    def test_manual_help(self):
        self.assertTrue(MANUAL.read_bytes().startswith(b"%PDF"))
        for k in COMMANDS:
            self.assertTrue(reference(k),k)

    def test_exports(self):
        self.lab.add("macd")
        self.lab.level("entry",105)
        self.lab.market.bins = 10
        for result in (chart(self.lab),monte_carlo(.05,.1,paths=5)):
            for ext in ("html","pdf","png","jpg"):
                p = result.export(self.home/("result."+ext))
                if ext=="html":
                    self.assertIn("Plotly.newPlot",p.read_text(encoding="utf8"))
                elif ext=="pdf":
                    self.assertTrue(p.read_bytes().startswith(b"%PDF"))
                else:
                    with Image.open(p) as image:
                        image.verify()
            self.assertTrue(terminal(result,True).isascii())
            self.assertFalse(terminal(result).isascii())

    def test_chart_refresh(self):
        path = self.home/"prices.csv"
        demo(20).rename_axis("date").to_csv(path)
        self.lab.file("FILE",path)
        live = self.shell.live = LiveChart(self.home)
        self.lab.add("ema5")
        revision = live.path.parent/"revision.js"
        old = revision.read_bytes()
        demo(30).rename_axis("date").to_csv(path)
        self.lab.refresh()
        self.assertNotEqual(revision.read_bytes(),old)
        self.assertEqual(len(self.lab.frame.ema5),30)

    def test_provider_storage(self):
        store = MagicMock()
        with patch.dict(sys.modules,{"keyring":store}),patch("builtins.input",side_effect=["3","sip"]),\
             patch("getpass.getpass",side_effect=["mock-id","mock-secret"]),contextlib.redirect_stdout(io.StringIO()):
            setup(self.home)
        self.assertEqual(store.set_password.call_count,2)
        self.assertEqual(json.loads((self.home/"provider.json").read_text()),{"provider":"alpaca","feed":"sip"})

    def test_provider_bars(self):
        with patch("yfinance.Ticker") as ticker:
            ticker.return_value.history.return_value = demo(20)
            bars,provider = fetch(self.home,"DEMO",count=10)
            self.assertEqual((len(bars),provider),(10,"yahoo"))
        save(self.home/"provider.json",dict(provider="twelve"))
        with patch("quantlab1.data.secret",return_value="dummy"),patch("quantlab1.data.get_json") as get:
            get.return_value = {"values":demo(5).rename_axis("datetime").reset_index().to_dict("records")}
            self.assertEqual(len(fetch(self.home,"LAB","5m",count=5)[0]),5)
            self.assertEqual(get.call_args.args[1]["interval"],"5min")
            save(self.home/"provider.json",dict(provider="alpaca",feed="iex"))
            get.return_value = {"bars":{"LAB":[dict(t="2024-01-0"+str(i),o=5,h=6,l=4,c=5,v=4) for i in (2,1)]}}
            self.assertEqual(len(fetch(self.home,"LAB",count=2)[0]),2)
            self.assertEqual(get.call_args.args[1]["timeframe"],"1Day")
            get.return_value = {"quotes":{"LAB":dict(bp=9,ap=10,bs=6,**{"as":4},t="now")}}
            self.assertEqual(quote(self.home,"LAB")["spread"],1)

    def test_provider_error_hides_key(self):
        with patch("requests.get",side_effect=requests.ConnectionError("secret")),self.assertRaises(ValueError) as e:
            get_json("https://example.invalid")
        self.assertNotIn("secret",str(e.exception))


class Methods(unittest.TestCase):
    def test_position_sizing(self):
        plan = sizing(3000,30,56,52,64)
        self.assertEqual(plan["shares"],7)
        self.assertEqual(plan["net reward/risk"],2)
        self.assertEqual(sizing(50,30,56,52,64)["shares"],0)
        self.assertEqual(sizing(3000,30,56,52,64,Costs(1,2,4))["shares"],6)

    def test_next_open_and_costs(self):
        d = demo(4)
        d["open"] = [5.,10.,12.,20.]
        d["close"] = [6.,11.,13.,21.]
        sig = pd.DataFrame(dict(buy=[True,False,False,True],sell=[False,True,False,False]),index=d.index)
        r = replay(d,sig,100,Costs(1),qty=4)
        self.assertEqual(r.table.price.tolist(),[10,12])
        self.assertEqual(r.metrics["Final equity"],106)
        self.assertEqual(r.metrics["Expectancy / trade"],6)
        self.assertEqual(r.metrics["Total costs"],2)
        self.assertAlmostEqual(r.metrics["Buy & hold %"],98)

    def test_simulation(self):
        self.assertAlmostEqual(monte_carlo(.1,0,5).metrics["Mean final"],100*np.exp(.1))
        self.assertAlmostEqual(monte_carlo(.01,0,5,10,log_inputs=True).metrics["Mean final"],100*np.exp(.1))
        pd.testing.assert_frame_equal(monte_carlo(.1,.3).table,monte_carlo(.1,.3).table)
        with self.assertRaises(ValueError):
            monte_carlo(.1,-1)

    def test_bootstrap_and_shuffle(self):
        bars = normalize(demo(55))
        r = bootstrap(bars,10,54,54)
        np.testing.assert_allclose(r.table.final,bars.close.iloc[-1]**2/bars.close.iloc[0])
        sample = shuffled(bars,np.random.default_rng(3))
        normalize(sample)
        np.testing.assert_allclose(sorted(bars.close.pct_change().dropna()),sorted(sample.close.pct_change().dropna()))

    def test_depth_and_volume(self):
        book = Book(pd.read_csv(ROOT/"examples/depth.csv"))
        self.assertAlmostEqual(book.summary()["imbalance"],1/3)
        self.assertAlmostEqual(book.sweep("buy",300)["vwap"],(100*56.01+150*56.02+50*56.05)/300)
        self.assertEqual(book.sweep("sell",1200)["unfilled"],200)
        tape = trades(ROOT/"examples/tape.csv")
        self.assertEqual(tape.delta.sum(),80)
        self.assertEqual(profile(demo(),8,tape).sum(),180)
        # Fractional bar overlaps accumulate a few rounding errors across bins.
        bars = demo()
        for bins in (1, 3, 24, 100, 500):
            with self.subTest(bins=bins):
                self.assertAlmostEqual(profile(bars, bins).sum(), bars.volume.sum(), delta=1e-7)


if __name__=="__main__":
    unittest.main()
