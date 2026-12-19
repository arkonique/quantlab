"""Read-only stock adapters. Historical and live depth are separate operations."""
import asyncio
import concurrent.futures
from contextlib import suppress
import math
import threading

import numpy as np
import pandas as pd

from .data import secret
from .depth import Book, classified_trades


class Unavailable(ValueError):
    """A provider failure whose text is safe to display."""


def timestamp(value):
    return pd.to_datetime(value,utc=True)


def make_book(rows,when):
    book = Book(pd.DataFrame(rows,columns=["side","price","size"]))
    book.time = str(when)
    return book


IB_INTERVALS = {
    "1m":"1 min","2m":"2 mins","3m":"3 mins","5m":"5 mins","10m":"10 mins",
    "15m":"15 mins","20m":"20 mins","30m":"30 mins","1h":"1 hour","2h":"2 hours",
    "3h":"3 hours","4h":"4 hours","8h":"8 hours","1d":"1 day","1wk":"1 week","1mo":"1 month"
}
DB_INTERVALS = {"1m":"ohlcv-1m","1h":"ohlcv-1h","1d":"ohlcv-1d"}


def calendar_days(interval,count):
    # Request enough calendar time for weekends and market closures.
    if interval=="1wk":
        return count*8
    if interval=="1mo":
        return count*32
    units = {"m":1,"h":60,"d":390}
    minutes = int(interval[:-1])*units[interval[-1]]
    return max(5,math.ceil(count*minutes/390*1.55)+3)


async def _ib_request(cfg,kind,symbol,interval,count,start,end,levels):
    from ib_async import IB, Stock
    from ib_async.ib import StartupFetchNONE
    client = int(cfg.get("ibkr_client",71))
    if client<=0:
        raise Unavailable("Choose a positive client ID in setup")
    ib = IB()
    try:
        await ib.connectAsync("127.0.0.1",cfg.get("ibkr_port",7497),clientId=client,
                              timeout=4,readonly=True,fetchFields=StartupFetchNONE)
        if symbol.endswith(".TO"):
            contract = Stock(symbol[:-3],"SMART","CAD",primaryExchange="TSE")
        else:
            contract = Stock(symbol,"SMART","USD")
        matches = await ib.qualifyContractsAsync(contract)
        if not matches or not matches[0]:
            raise Unavailable("No unambiguous stock contract")
        contract = matches[0]
        if kind=="bars":
            if interval not in IB_INTERVALS:
                raise Unavailable("Unsupported bar size")
            days = (max(1,math.ceil((timestamp(end)-timestamp(start)).total_seconds()/86400))
                    if start else calendar_days(interval,count))
            duration = f"{days} D" if days<=365 else f"{math.ceil(days/365)} Y"
            records = await ib.reqHistoricalDataAsync(
                contract,endDateTime=timestamp(end).to_pydatetime() if end else "",
                durationStr=duration,barSizeSetting=IB_INTERVALS[interval],whatToShow="TRADES",
                useRTH=True,formatDate=2,timeout=10)
            return pd.DataFrame([(b.date,b.open,b.high,b.low,b.close,b.volume) for b in records],
                                columns=["date","open","high","low","close","volume"])
        depth = kind=="book"
        ticker = (ib.reqMktDepth(contract,numRows=levels,isSmartDepth=True) if depth
                  else ib.reqMktData(contract))
        try:
            for _ in range(60):
                await asyncio.sleep(.1)
                if depth:
                    if ticker.domBids and ticker.domAsks:
                        # Allow the initial row updates to settle before copying the ladder.
                        await asyncio.sleep(.25)
                        rows = [(side,float(r.price),float(r.size))
                                for side,ladder in (("bid",ticker.domBids),("ask",ticker.domAsks))
                                for r in ladder[:levels] if r.price>0 and r.size>0]
                        return make_book(rows,pd.Timestamp.now(tz="UTC"))
                elif ticker.bid and ticker.ask and ticker.bid>0 and ticker.ask>=ticker.bid:
                    return dict(bid=ticker.bid,ask=ticker.ask,bid_size=ticker.bidSize,
                                ask_size=ticker.askSize,time=str(ticker.time),feed="SMART")
            raise Unavailable("No two-sided data. Check TWS market data permissions and session hours")
        finally:
            if depth:
                ib.cancelMktDepth(contract,isSmartDepth=True)
            else:
                ib.cancelMktData(contract)
    finally:
        ib.disconnect()


def ibkr(cfg,kind,symbol,**opts):
    # A private loop avoids disturbing a Jupyter or prompt_toolkit event loop.
    async def run():
        return await asyncio.wait_for(_ib_request(cfg,kind,symbol,**opts),timeout=22)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(lambda: asyncio.run(run())).result()


def _history(client,params,limit_usd):
    cost = float(client.metadata.get_cost(**params))
    if not math.isfinite(cost) or cost<0 or not math.isfinite(limit_usd) or cost>limit_usd:
        raise Unavailable(f"Estimated USD {cost:.8g} exceeds the USD {limit_usd:g} request limit")
    return client.timeseries.get_range(**params).to_df(price_type="float",pretty_ts=True,map_symbols=False)


def db_book(row,when):
    rows = []
    for i in range(10):
        for side in ("bid","ask"):
            px = row.get(f"{side}_px_{i:02}")
            size = row.get(f"{side}_sz_{i:02}")
            if pd.notna(px) and pd.notna(size) and px>0 and size>0:
                rows.append((side,px,size))
    return make_book(rows,when)


def db_trades(frame):
    df = frame[["price","size","side"]].copy()
    df["side"] = df.side.map({"B":"buy","A":"sell"})
    return classified_trades(df.dropna(subset=["side"]))


def _live_record(record,kind):
    when = pd.Timestamp(record.ts_event,unit="ns",tz="UTC")
    if kind=="tape":
        side = getattr(record.side,"value",record.side)
        if side not in ("A","B"):
            return None
        return when,record.price/1e9,record.size,side
    rows = []
    for level in record.levels:
        for side in ("bid","ask"):
            px = getattr(level,side+"_px")
            size = getattr(level,side+"_sz")
            if size and 0<px<2**63-1:
                rows.append((side,px/1e9,size))
    if len({r[0] for r in rows})!=2:
        return None
    book = make_book(rows,when)
    return book if kind=="book" else book.quote()


def _live(db,key,kind,symbol,schema):
    ready = threading.Event()
    results = []
    client = db.Live(key=key)

    def receive(record):
        if ready.is_set():
            return
        if isinstance(record,db.ErrorMsg):
            ready.set()
            return
        if not isinstance(record,{"book":db.MBP10Msg,"quote":db.MBP1Msg,"tape":db.TradeMsg}[kind]):
            return
        try:
            value = _live_record(record,kind)
        except (ValueError,TypeError):
            return
        if value is not None:
            results.append(value)
            if kind!="tape" or len(results)>=100:
                ready.set()

    try:
        client.add_callback(receive)
        client.subscribe(dataset="XNAS.ITCH",schema=schema,symbols=[symbol])
        client.start()
        ready.wait(8)
    finally:
        with suppress(Exception):
            client.terminate()
    if not results:
        raise Unavailable("No live Nasdaq data. Check subscription and session hours")
    if kind=="tape":
        return db_trades(pd.DataFrame(results,columns=["time","price","size","side"]).set_index("time"))
    return results[0]


def databento(folder,cfg,kind,symbol,*,interval,count,start,end,at):
    import databento as db
    key = secret(folder,"DATABENTO_API_KEY")
    params = dict(dataset="XNAS.ITCH",symbols=[symbol])
    if kind=="bars":
        if interval not in DB_INTERVALS:
            raise Unavailable("Nasdaq history supports 1m, 1h and 1d")
        schema = DB_INTERVALS[interval]
    else:
        schema = {"quote":"mbp-1","book":"mbp-10","tape":"trades"}[kind]
        if at is None:
            if not cfg.get("db_live"):
                raise Unavailable("Live subscription disabled. Use an explicit historical timestamp")
            return _live(db,key,kind,symbol,schema)

    client = db.Historical(key=key)
    if kind=="bars":
        if not end:
            bounds = client.metadata.get_dataset_range(dataset="XNAS.ITCH")
            end = bounds.get("schema",{}).get(schema,{}).get("end") or bounds["end"]
        finish = timestamp(end)
        begin = timestamp(start) if start else finish-pd.Timedelta(days=calendar_days(interval,count))
        params.update(start=begin,end=finish)
    else:
        begin = timestamp(at)
        params.update(start=begin,end=begin+pd.Timedelta(minutes=1),limit=1000 if kind=="tape" else 1)
    frame = _history(client,dict(params,schema=schema),float(cfg.get("db_limit",0)))
    if frame.empty:
        raise Unavailable("No Nasdaq events in this time window")
    if kind=="bars":
        return frame
    if kind=="tape":
        return db_trades(frame)
    book = db_book(frame.iloc[0],frame.index[0])
    return book if kind=="book" else book.quote()
