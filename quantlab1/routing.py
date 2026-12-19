"""Select the first usable market feed without mixing instruments, times or book sides."""
import math
import re

import pandas as pd

from . import data, feeds
from .depth import Book, classified_trades
from .feeds import Unavailable

CAPABILITIES = {
    "yahoo": ("bars","quote"),
    "twelve": ("bars",),
    "alpaca": ("bars","quote"),
    "ibkr": ("bars","quote","book"),
    "databento": ("bars","quote","book","tape"),
    "coinbase": ("bars","quote","book","tape"),
}


def sources(folder,cfg=None):
    """Preserve explicit priorities and discover additional credentials without printing them."""
    cfg = data.config(folder) if cfg is None else cfg
    if cfg["provider"]=="offline":
        return []
    order = list(cfg.get("order",[cfg["provider"]]))
    if "ibkr_port" in cfg:
        order.append("ibkr")
    for name in ("alpaca","twelve","databento"):
        if name not in order:
            try:
                for key in data.PROVIDERS[name][2]:
                    data.secret(folder,key)
            except ValueError:
                continue
            order.append(name)
    return list(dict.fromkeys(order+["yahoo","coinbase"]))


def canonical(interval):
    m = re.fullmatch(r"([1-9]\d{0,3})(min|m|h|day|d|wk|week|mo|month)",interval.lower())
    if not m:
        raise ValueError("Use an interval such as 5m, 1h or 1d")
    n,u = m.groups()
    return n+{"min":"m","day":"d","week":"wk","month":"mo"}.get(u,u)


def _coinbase(kind,product,interval,start,end):
    url = "https://api.exchange.coinbase.com/products/"+product
    if kind in ("quote","book"):
        result = Book.coinbase(product)
        return result.quote() if kind=="quote" else result
    if kind=="tape":
        tick = pd.DataFrame(data.get_json(url+"/trades",{"limit":100}))
        # Coinbase reports maker side. Volume delta uses the opposite aggressor side.
        tick["side"] = tick.side.map({"sell":"buy","buy":"sell"})
        return classified_trades(tick.set_index("time").sort_index())
    seconds = {"1m":60,"5m":300,"15m":900,"1h":3600,"6h":21600,"1d":86400}.get(interval)
    if seconds is None:
        raise Unavailable("Unsupported Coinbase interval")
    query = dict(granularity=seconds)
    if start:
        query.update(start=feeds.timestamp(start).isoformat(),end=feeds.timestamp(end).isoformat())
    result = pd.DataFrame(data.get_json(url+"/candles",query),
                          columns=["time","low","high","open","close","volume"])
    result.time = pd.to_datetime(result.time,unit="s",utc=True)
    return result


def _query(folder,cfg,name,kind,symbol,interval,count,start,end,levels,at):
    if name=="ibkr":
        return feeds.ibkr(cfg,kind,symbol,interval=interval,count=count,start=start,end=end,
                          levels=min(5,levels))
    if name=="databento":
        return feeds.databento(folder,cfg,kind,symbol,interval=interval,count=count,
                               start=start,end=end,at=at)
    if name=="coinbase":
        return _coinbase(kind,symbol.replace("/","-"),interval,start,end)
    if kind=="bars":
        return data.standard_bars(folder,cfg,name,symbol,interval,count,start,end)
    if name=="alpaca":
        return data.alpaca_quote(folder,symbol,cfg)
    if name=="yahoo":
        import yfinance as yf
        info = yf.Ticker(symbol).info
        return dict(bid=info["bid"],ask=info["ask"],bid_size=info.get("bidSize"),
                    ask_size=info.get("askSize"),feed="Reported quote, may be delayed")
    raise Unavailable("Unsupported request")


def _validate(kind,result,count,start,end):
    if kind=="bars":
        try:
            frame = data.normalize(result)
        except (ValueError,TypeError,KeyError):
            raise Unavailable("invalid timestamps, prices or volume in returned bars") from None
        if start:
            lo,hi = [feeds.timestamp(t).tz_localize(None) for t in (start,end)]
            frame = frame.loc[(frame.index>=lo)&(frame.index<hi)]
        if len(frame)<2:
            raise Unavailable("Fewer than two bars in range")
        return frame.tail(count)
    if kind=="quote":
        bid,ask = float(result["bid"]),float(result["ask"])
        if not (0<bid<=ask and math.isfinite(ask)):
            raise Unavailable("Invalid top quote")
        return dict(result,bid=bid,ask=ask,spread=ask-bid)
    if kind=="book" and not isinstance(result,Book):
        raise Unavailable("No two-sided depth")
    if kind=="tape" and (result is None or result.empty):
        raise Unavailable("No classified trades")
    return result


def resolve(folder,kind,symbol,*,interval="1d",count=250,start=None,end=None,levels=5,at=None,
            only=None):
    symbol = (symbol or "").upper()
    if not re.fullmatch(r"[A-Z0-9.^=/_-]{1,60}",symbol) or symbol=="ALL_SYMBOLS":
        raise ValueError("Select one ticker")
    if kind not in ("bars","book","quote","tape"):
        raise ValueError("Unknown data request")
    if not 2<=count<=10000 or not 1<=levels<=500:
        raise ValueError("Use 2..10000 bars and 1..500 depth levels")
    if bool(start)!=bool(end) or (start and not feeds.timestamp(start)<feeds.timestamp(end)):
        raise ValueError("Use an increasing date range")
    if at is not None and (kind=="bars" or pd.isna(feeds.timestamp(at))):
        raise ValueError("Expected a historical depth, quote or tape timestamp")
    interval = canonical(interval)
    cfg = data.config(folder)
    order = sources(folder,cfg)
    if not order:
        raise ValueError("Offline mode. Use setup to enable feeds or load a file")
    crypto = bool(re.fullmatch(r"[A-Z0-9]+[-/](USD|USDT|USDC|EUR|GBP|BTC|ETH)",symbol))
    failures = []
    partial = None
    best = 0
    for name in order:
        if (only and name!=only) or kind not in CAPABILITIES.get(name,()):
            continue
        if at is not None and name!="databento":
            continue
        if name=="coinbase" and not crypto:
            continue
        if name in ("alpaca","ibkr","databento") and (crypto or not re.fullmatch(r"[A-Z][A-Z0-9.]{0,15}",symbol)):
            continue
        if name in ("alpaca","databento") and "." in symbol and not symbol.endswith((".A",".B")):
            continue
        if name=="ibkr" and "." in symbol and not symbol.endswith(".TO"):
            continue
        label = name
        if name=="databento":
            label += " XNAS.ITCH "+("historical" if kind=="bars" or at is not None else "live")
        elif name=="alpaca":
            label += " "+cfg.get("feed","iex")
        try:
            result = _query(folder,cfg,name,kind,symbol,interval,count,start,end,levels,at)
            result = _validate(kind,result,count,start,end)
            if kind=="book":
                result.source = label
            if kind=="tape":
                result.attrs["source"] = label
            if kind=="bars" and not start:
                size,target = len(result),count
            elif kind=="book" and at is None:
                size,target = min(map(len,result.sides.values())),levels
            else:
                return result,label
            if size<target:
                if size>best:
                    partial,best = (result,label),size
                continue
            return result,label
        except Unavailable as exc:
            failures.append(f"{name} ({exc})")
        except ImportError:
            failures.append(f"{name} (missing dependency, rerun installer)")
        except Exception as exc:
            # Provider exceptions can contain URLs, account IDs and credentials.
            failures.append(f"{name} ({type(exc).__name__})")
    if partial:
        return partial
    detail = ", ".join(failures) or "no compatible provider configured"
    hint = {"book":"Try book FILE.csv (side,price,size), or quote for a top quote only.",
            "tape":"Try tape FILE.csv (price,size,side)."}.get(kind,"")
    if kind=="bars" and len(failures)==1 and failures[0].startswith("yahoo ("):
        raise ValueError(f"No bars for {symbol}. {detail}. Yahoo needs no key. Retry, use demo or run setup for another feed.")
    raise ValueError(f"No {kind} for {symbol}. {detail}. Check sources, setup and data permissions. {hint}".strip())
