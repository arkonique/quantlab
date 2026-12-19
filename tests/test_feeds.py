"""Exercise provider selection without user credentials, billable calls or broker sessions."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd

from quantlab1 import Lab, data, feeds, routing
from quantlab1.shell import Shell

AT = "2025-01-06T15:00:00Z"


def ladder(depth=1):
    return feeds.make_book([(side,100+i*sign,i+1) for i in range(1,depth+1)
                            for side,sign in (("bid",-1),("ask",1))],AT)


class Feeds(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.lab = Lab(self.home)
        self.lab.load("AAPL",data.demo(6))
        self.enterContext(patch("quantlab1.data.secret",side_effect=ValueError("no key")))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def cfg(self,*order,**kwargs):
        data.save(self.home/"provider.json",dict(provider=order[0],order=list(order),**kwargs))

    def test_default_without_accounts(self):
        with patch("builtins.input",return_value=""),patch("getpass.getpass") as key,\
             patch("subprocess.call") as pip:
            data.setup(self.home)
            key.assert_not_called()
            pip.assert_not_called()
        self.assertEqual(self.lab.sources(),["yahoo","coinbase"])
        with patch("yfinance.Ticker") as yahoo:
            yahoo.return_value.history.return_value = data.demo(4)
            yahoo.return_value.info = dict(bid=10,ask=11)
            self.lab.ticker("AAPL",count=4)
            self.assertEqual(self.lab.quote()["spread"],1)
            with self.assertRaisesRegex(ValueError,"book FILE.csv"):
                self.lab.book()
        self.assertIsNone(self.lab.market.book)
        self.lab.load("BTC-USD",data.demo(4))
        with patch("quantlab1.depth.get_json",return_value={"bids":[["9","2"]],"asks":[["10","3"]]}):
            self.assertEqual(self.lab.book().source,"coinbase")
        with patch("quantlab1.data.get_json",return_value=[dict(time=AT,price="10",size="2",side="sell")]):
            self.assertEqual(self.lab.tape().delta.iloc[0],2)

    def test_yahoo_checks_only_requested_bars(self):
        history = data.demo(500)
        history.iloc[0,0] = 0
        with patch("yfinance.Ticker") as ticker:
            call = ticker.return_value.history
            call.return_value = history.rename(columns=str.title).iloc[::-1]
            self.lab.ticker("AAPL")
            self.assertEqual(call.call_args.kwargs["period"],"2y")
            self.assertEqual(len(self.lab.frame),250)
            self.assertEqual(self.lab.frame.index[-1],history.index[-1])
            with self.assertRaisesRegex(ValueError,"invalid timestamps, prices or volume"):
                self.lab.ticker("AAPL",count=500)
            with self.assertRaisesRegex(ValueError,"invalid timestamps, prices or volume"):
                self.lab.ticker("AAPL",start="2024-01-01",end="2025-01-01")
            self.assertNotIn("period",call.call_args.kwargs)

    def test_yahoo_actionable_errors(self):
        with patch("yfinance.Ticker") as ticker:
            call = ticker.return_value.history
            for error,label in [(TimeoutError("Resolving timed out"),"DNS lookup failed"),
                                (TimeoutError(),"request timed out"),
                                (ValueError("429 secret"),"rate limited"),
                                (ValueError("secret"),"history request failed")]:
                call.side_effect = error
                with self.assertRaisesRegex(ValueError,label) as err:
                    self.lab.ticker("AAPL")
                self.assertIn("Yahoo needs no key",str(err.exception))
                self.assertNotIn("secret",str(err.exception))
            call.side_effect = None
            call.return_value = pd.DataFrame()
            with self.assertRaisesRegex(ValueError,"empty response"):
                self.lab.ticker("AAPL")

    def test_multiselect_and_discovery(self):
        store = MagicMock()
        with patch.dict(sys.modules,{"keyring":store}),patch("builtins.input",side_effect=[
                "5,6,1","4002","82","0.15","y"]),patch("getpass.getpass",return_value="private"),\
                patch("quantlab1.data.install_feeds") as install:
            data.setup(self.home)
            install.assert_called_once_with(["ibkr","databento","yahoo"])
        cfg = data.config(self.home)
        self.assertEqual((cfg["ibkr_port"],cfg["ibkr_client"],cfg["db_limit"],cfg["db_live"]),
                         (4002,82,.15,True))
        store.set_password.assert_called_once()
        Shell(self.lab,batch=True).execute("sources")
        self.assertNotIn("private",self.output.getvalue()+str(cfg))
        with patch("quantlab1.data.secret",return_value="stored"):
            self.assertEqual(self.lab.sources(),["ibkr","databento","yahoo","alpaca","twelve","coinbase"])

    def test_optional_sdk_install_failure_preserves_fallback(self):
        with patch("importlib.util.find_spec",return_value=None),patch.object(sys,"prefix",str(self.home)),\
                patch("subprocess.call",return_value=1) as pip,patch("builtins.input",side_effect=["5","",""]):
            (self.home/".quantlab1-managed").touch()
            data.setup(self.home)
            self.assertIn("ib_async",pip.call_args.args[0][-1])
        self.assertEqual(self.lab.sources(),["ibkr","yahoo","coinbase"])

    def test_offline_blocks_even_explicit_provider(self):
        self.cfg("offline",ibkr_port=7497)
        with patch("quantlab1.routing._query") as query:
            for kind in routing.CAPABILITIES["databento"]:
                with self.assertRaisesRegex(ValueError,"Offline"):
                    routing.resolve(self.home,kind,"BTC-USD",only="coinbase")
            query.assert_not_called()

    def test_fallback_whole_frames_and_depth(self):
        self.cfg("ibkr","databento","yahoo")
        with patch("quantlab1.routing._query",side_effect=[data.demo(3),data.demo(5),data.demo(2)]):
            self.lab.ticker("AAPL",count=6)
            self.assertEqual(len(self.lab.frame),5)
            self.assertIn("databento",self.lab.market.source)
        with patch("quantlab1.routing._query",side_effect=[ladder(5),ladder(10)]):
            self.assertIn("databento",self.lab.book(10).source)
        with patch("quantlab1.routing._query",side_effect=[TimeoutError(),dict(bid=12,ask=5),dict(bid=1,ask=2)]):
            self.assertEqual(self.lab.quote()["source"],"yahoo")
        with patch("quantlab1.routing._query",side_effect=RuntimeError("secret in URL")):
            with self.assertRaisesRegex(ValueError,"ibkr .*databento") as err:
                self.lab.book()
            self.assertNotIn("secret",str(err.exception))

    def test_symbol_and_time_boundaries(self):
        self.cfg("yahoo","ibkr","databento")
        with patch("quantlab1.routing._query",return_value=ladder()) as query:
            self.lab.book(at=AT)
            self.assertEqual(query.call_args.args[2],"databento")
            query.assert_called_once()
            routing.resolve(self.home,"book","TD.TO")
            self.assertEqual(query.call_args.args[2],"ibkr")
            routing.resolve(self.home,"book","BTC-USD")
            self.assertEqual(query.call_args.args[2],"coinbase")

    def test_refresh_live_and_pinned(self):
        self.cfg("ibkr")
        first,second,pinned = ladder(),ladder(),ladder()
        with patch("quantlab1.data.fetch",return_value=(data.demo(6),"yahoo")),\
                patch("quantlab1.lab.resolve",side_effect=[(x,"ibkr") for x in (first,second,pinned)]) as q:
            self.lab.ticker("AAPL")
            self.lab.book()
            self.lab.refresh()
            self.assertIs(self.lab.market.book,second)
            self.lab.book(at=AT)
            self.lab.refresh()
            self.assertIs(self.lab.market.book,pinned)
            self.assertEqual(q.call_count,3)

    def test_ibkr_readonly_and_cleanup(self):
        self.cfg("ibkr",ibkr_port=4002)
        ib = MagicMock()
        ib.connectAsync = AsyncMock()
        ib.qualifyContractsAsync = AsyncMock(return_value=["contract"])
        ib.reqMktDepth.return_value = NS(domBids=[NS(price=10,size=2)],domAsks=[NS(price=11,size=4)])
        ib.reqMktData.return_value = NS(bid=10,ask=11,bidSize=2,askSize=4,time=AT)
        ib.reqHistoricalDataAsync = AsyncMock(return_value=[
            NS(date=d,open=9,high=11,low=8,close=10,volume=2) for d in pd.date_range(AT,periods=3)])
        mod = NS(IB=lambda:ib,Stock=MagicMock())
        with patch.dict(sys.modules,{"ib_async":mod,"ib_async.ib":NS(StartupFetchNONE=0)}):
            self.lab.ticker("TD.TO",count=3)
            self.assertEqual(self.lab.quote()["ask"],11)
            self.assertEqual(self.lab.book(1).bid,10)
        ib.connectAsync.assert_awaited_with("127.0.0.1",4002,clientId=71,timeout=4,readonly=True,fetchFields=0)
        mod.Stock.assert_called_with("TD","SMART","CAD",primaryExchange="TSE")
        ib.cancelMktDepth.assert_called_once_with("contract",isSmartDepth=True)
        ib.cancelMktData.assert_called_once()
        self.assertEqual(ib.disconnect.call_count,3)

    def test_databento_budget_and_history(self):
        self.cfg("databento")
        db = MagicMock()
        client = db.Historical.return_value
        cost = client.metadata.get_cost
        fetch = client.timeseries.get_range
        with patch.dict(sys.modules,{"databento":db}),patch("quantlab1.feeds.secret",return_value="key"):
            with self.assertRaisesRegex(ValueError,"disabled"):
                self.lab.book()
            db.Live.assert_not_called()
            for price in (.01,float("nan"),-1):
                cost.return_value = price
                with self.assertRaisesRegex(ValueError,"request limit"):
                    self.lab.book(at=AT)
            fetch.assert_not_called()
            cost.return_value = 0
            convert = fetch.return_value.to_df
            convert.return_value = pd.DataFrame([dict(bid_px_00=101,bid_sz_00=3,ask_px_00=102,ask_sz_00=5)],
                                                index=[pd.Timestamp(AT)])
            Shell(self.lab,batch=True).execute(f"book at {AT} 10; quote at {AT}")
            self.assertEqual(self.lab.market.book.ask,102)
            self.assertEqual(cost.call_args,fetch.call_args)
            self.assertEqual(fetch.call_args.kwargs["limit"],1)
            convert.return_value = pd.DataFrame(dict(price=[10,11],size=[2,5],side=["A","B"]))
            self.assertEqual(self.lab.tape(at=AT).delta.sum(),3)
            convert.return_value = data.demo(5)
            client.metadata.get_dataset_range.return_value = {"end":AT}
            self.lab.ticker("AAPL",count=5)
            self.assertEqual(fetch.call_args.kwargs["schema"],"ohlcv-1d")

    def test_databento_live(self):
        self.cfg("databento",db_live=True)
        client = MagicMock()
        db = NS(Live=lambda **k:client,MBP10Msg=NS,MBP1Msg=NS,TradeMsg=NS,ErrorMsg=RuntimeError)
        record = NS(ts_event=1,levels=[NS(bid_px=9500000000,ask_px=10000000000,bid_sz=5,ask_sz=6)])
        client.start.side_effect = lambda:client.add_callback.call_args.args[0](record)
        with patch.dict(sys.modules,{"databento":db}),patch("quantlab1.feeds.secret",return_value="key"):
            self.assertEqual(self.lab.book().bid,9.5)
        client.terminate.assert_called_once()
        client.subscribe.assert_called_once_with(dataset="XNAS.ITCH",symbols=["AAPL"],schema="mbp-10")
