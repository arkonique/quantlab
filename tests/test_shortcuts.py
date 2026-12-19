"""Exercise shell abbreviations in a private account, without fetching prices."""
import contextlib
import io
from pathlib import Path
import string
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from quantlab1 import Lab
from quantlab1.commands import COMMANDS, GROUPS, SHORTCUTS, reference
from quantlab1.shell import Shell, main


class Shortcuts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.shell = Shell(Lab(self.home),batch=True)
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))

    def test_appendix_matches_parser_and_help(self):
        self.assertEqual(set(string.ascii_lowercase), {s for s in SHORTCUTS if len(s)==1})
        self.assertTrue(set(SHORTCUTS).issubset(COMMANDS))
        with patch.object(self.shell,"dispatch") as dispatch:
            for entries in GROUPS.values():
                for entry in entries:
                    with self.subTest(usage=entry.usage):
                        self.assertRegex(entry.short, "^[a-z]{1,2}$")
                        self.assertIn(entry.usage,reference(entry.short))
                        self.assertEqual(reference(entry.short),reference(entry.command))
                        tail = ' fast = [5, 10]' if entry.command=="define" else ' "Arg One" arg2'
                        self.shell.execute(entry.command+tail)
                        expected = dispatch.call_args
                        self.shell.execute(entry.short.upper()+tail)
                        self.assertEqual(dispatch.call_args, expected)
                        self.assertEqual(dispatch.call_count,2)
                        dispatch.reset_mock()

    def test_script_and_long_form_agree(self):
        script = self.home/"example with spaces.ql1"
        script.write_text('''m 320 42
d label = "a; b # c"
d fast=5
a ema $fast; a ema20; a rsi14
sl 95
s trend
  b ema5 > ema20 and rsi14 < 70
  x ema5 < ema20 or close < stoploss
e
co 1 2 4
bt trend 10000
rp fills.csv
od prices.csv
''',encoding="utf8")
        self.shell.execute(f'j "{script}"')
        self.assertEqual(self.shell.lab.value("label"),"a; b # c")
        expected = self.shell.last
        self.assertAlmostEqual(expected.metrics["Final equity"],9106.606,places=3)
        self.assertEqual(len(pd.read_csv(self.home/"fills.csv")),len(expected.table))
        self.assertIn("ema5",pd.read_csv(self.home/"prices.csv"))
        self.shell.execute("""start strategy other
buy if ema5 > ema20 and rsi14 < 70
sell if ema5 < ema20 or close < stoploss
end strategy other
backtest other 10000""")
        pd.testing.assert_frame_equal(expected.table,self.shell.last.table)
        self.assertEqual(expected.metrics,self.shell.last.metrics)
        self.shell.execute("ss alt; b if c > o; x if c < o; e alt; g alt 2; q")
        self.assertTrue(self.shell.done)

    def test_short_paper_actions_preserve_reset_confirmation(self):
        self.shell.execute("m; co 1 2 4; pb 10 56; px 4 58; pp; ph")
        with self.assertRaises(ValueError):
            self.shell.execute("pr 10000")
        self.assertEqual(self.shell.lab.account()["positions"]["DEMO"]["shares"],6)
        self.shell.execute("pr 10000 confirm")
        self.assertEqual(self.shell.lab.account()["trades"],[])

    def test_compact_prices_and_indicator_lookup(self):
        with patch.object(self.shell,"ticker") as ticker:
            self.shell.execute("m; tA; tP; tAAPL; t MSFT:5m:300; p1")
            self.assertEqual([c.args[0] for c in ticker.call_args_list],
                             [["A"],["P"],["AAPL"],["MSFT:5m:300"]])
        (self.shell.lab.custom/"sl.py").write_text("def compute(df): return df.close\n")
        self.shell.execute("h sl; h indicator sl; h bb; h rv; h add stoploss")
        text = self.output.getvalue()
        for term in ("add stoploss PRICE","sl.py","bol (window","volatility rv"):
            self.assertIn(term,text)

    def test_startup_flags(self):
        self.assertEqual(main(["-H",str(self.home),"-b","-c","m; a ema5; p1"]),0)
        self.assertIn("ema5",self.output.getvalue())
        with patch("quantlab1.shell.data.setup") as setup:
            self.assertEqual(main(["-s","-H",str(self.home)]),0)
            setup.assert_called_once_with(self.home)
