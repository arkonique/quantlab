"""Offline checks of the shell, diagnostics and rendering contracts."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from quantlab1 import Lab
from quantlab1 import console
from quantlab1.diagnostics import Diagnostic
from quantlab1.shell import Shell, main


class Terminal(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.err = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.shell = Shell(Lab(self.home),batch=True)

    def error(self,cmd):
        with self.assertRaises(Diagnostic) as raised:
            self.shell.execute(cmd)
        diagnostic = str(raised.exception)
        self.assertIn("help ",diagnostic)
        self.assertNotIn("Traceback",diagnostic)
        self.assertNotIn("\033",diagnostic)
        return diagnostic

    def test_semicolons_and_paste(self):
        message = self.error('d label = "a; b #x"\nm; a emma20; pb 1')
        self.assertIn("input:2:6",message)
        self.assertIn("2 | m; a emma20; pb 1\n  |      ^^^^^^",message)
        self.assertIn("Did you mean 'ema20'?",message)
        self.assertEqual(self.shell.lab.account()["trades"],[])

    def test_rule_error_uses_actual_line_in_nested_script(self):
        (self.home/"outer.ql1").write_text("j inner.ql1")
        (self.home/"inner.ql1").write_text(
            "m\ns trend\n  b c > o\n  b clsoe > o\n  x c < o\ne\n")
        message = self.error(f'run "{self.home}/outer.ql1"')
        self.assertIn("inner.ql1:4:5",message)
        self.assertNotIn("outer.ql1",message)
        self.assertIn("Did you mean 'close'?",message)
        self.assertIn("cancel",message)
        self.assertEqual(message.count("error  "),1)
        self.shell.execute("cancel; s valid; b c>o; x c<o; e")
        self.assertIn("valid",self.shell.lab.rules)

    def test_known_mistakes(self):
        self.assertIn("No symbol",self.error("show"))
        self.shell.execute("m; d fast=5; s trend; b c>o; x c<o; e")
        cases = [
            ("backtset trend","'backtest'"),("bt trned","'trend'"),
            ("a ema $fas","'fast'"),("sl","add stoploss PRICE"),
            ("a ema0","positive lookback"),("a rsi winow=14","'window'"),
            ("il trnd","'trend'"),("pb","Missing QTY"),("px 2","holds 0 shares"),
            ("pr 200","deletes"),("co 1 2","spread"),("ri 1000 50 80 90 105","below entry"),
            ("mc .1 -.2","volatility"),("bl 400","319"),("p0","positive whole"),
            ("load LAB","FILE"),('run "abc',"Unclosed quote"),("q unexpected","Unexpected"),
            ("rp","export"),("d name =","name and a value"),("oc","--chart FILE"),
        ]
        for cmd,text in cases:
            with self.subTest(cmd=cmd):
                self.assertIn(text,self.error(cmd))
        self.assertFalse(self.shell.done)

    def test_catalog_and_colors(self):
        (self.shell.lab.custom/"mine.py").write_text("raise AssertionError('must not run')")
        self.shell.execute("il")
        text = self.out.getvalue()
        for item in ("Code","Category","Indicator","Relative Strength Index","mine.py","custom"):
            self.assertIn(item,text)
        self.assertNotIn("\033",text)
        self.assertEqual(console.PROMPT.strip(),"quantlab>>")
        with patch.dict(os.environ,NO_COLOR="1"),patch.object(self.out,"isatty",return_value=True):
            self.assertFalse(console.colors())
        with patch("quantlab1.console.colors",return_value=True):
            self.shell.execute("il momentum; m; ri 3000 30 56 52 64; h bt")
        self.assertIn("\033[",self.out.getvalue())

    def test_redirected_batch_failure(self):
        status = main(["-b","-H",str(self.home),"-c","m; sl bad"])
        self.assertEqual(status,1)
        self.assertIn("positive price",self.err.getvalue())
        self.assertNotIn("\033",self.err.getvalue())
        self.assertNotIn("error  ",self.out.getvalue())
        self.assertIn("DEMO",self.out.getvalue())
        with self.assertRaises(SystemExit) as raised:
            main(["--bacth"])
        self.assertEqual(raised.exception.code,2)
        self.assertIn("Did you mean '--batch'?",self.err.getvalue())

    def test_file_and_hidden_values(self):
        self.assertIn("File or folder",self.error(f'j "{self.home}/missing.ql1"'))
        self.assertNotIn("sensitive123",self.error("mistake api_key=sensitive123"))
        self.assertNotIn("\033",self.error("mistake \033[31m"))
