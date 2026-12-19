"""Local state and read-only market data adapters."""
import getpass
import importlib.util
import json
import subprocess
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

PROVIDERS = {
    "yahoo": ("Yahoo Finance via yfinance | no key", "", ()),
    "twelve": ("Twelve Data | bars", "https://twelvedata.com/account/api-keys",
               ("TWELVE_DATA_API_KEY",)),
    "alpaca": ("Alpaca | US bars and top quote",
               "https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data",
               ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")),
    "offline": ("Offline | demo and files only", "", ()),
    "ibkr": ("IBKR | stock bars, quotes and live Level 2 via local TWS or Gateway",
             "https://www.interactivebrokers.com/docs/market-data/requirements", ()),
    "databento": ("Databento | Nasdaq history, trades and subscribed live depth",
                  "https://databento.com/portal/keys", ("DATABENTO_API_KEY",)),
    "coinbase": ("Coinbase Exchange | public crypto bars, quotes, book and trades", "", ()),
}
OHLC = ["open", "high", "low", "close"]


def home():
    if os.getenv("QUANTLAB1_HOME"):
        return Path(os.environ["QUANTLAB1_HOME"]).expanduser().resolve()
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "QuantLab1" / "state"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/QuantLab1/state"
    return Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "quantlab1"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(json.dumps(value, allow_nan=False, indent=2).encode())
        except Exception:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def config(folder):
    path = folder / "provider.json"
    return json.loads(path.read_text()) if path.exists() else {"provider": "yahoo"}


def secret(folder, key):
    if os.getenv(key):
        return os.environ[key]
    try:
        import keyring
        value = keyring.get_password("QuantLab1:" + str(folder), key)
    except Exception:
        value = None
    if not value:
        raise ValueError(f"Run setup or set {key} in your environment")
    return value


def install_feeds(order):
    extras = {"ibkr":("ib_async","ib_async>=3.1,<4"),
              "databento":("databento","databento>=0.80,<1")}
    for name in order:
        if name not in extras:
            continue
        module,spec = extras[name]
        if importlib.util.find_spec(module) is not None:
            continue
        if (Path(sys.prefix)/".quantlab1-managed").is_file():
            print("Installing optional market data SDK:",name,flush=True)
            if subprocess.call([sys.executable,"-I","-m","pip","install",spec])==0:
                importlib.invalidate_caches()
                continue
        print(f'{name} unavailable. To enable it run "{sys.executable}" -m pip install "{spec}".')
        print("Other sources remain available.")


def setup(folder):
    current = config(folder)
    print("\n  QuantLab 1   /   Market data\n")
    for i, (name, (title, link, keys)) in enumerate(PROVIDERS.items(), 1):
        print(f"  {i}  {title}")
        if link:
            print("     Setup:",link)
    print("\nNo account? Choose 1 for Yahoo and public Coinbase data, or 4 for offline use.")
    print("In the installer environment, selecting 5 or 6 also installs its optional SDK.")
    previous = current.get("order",[current["provider"]])
    print("\nEnter numbers or names in priority order, e.g. 5,6,1. Offline disables network access.")
    print("Other available credentials and compatible public feeds are automatic fallbacks.")
    raw = input("Providers ["+", ".join(previous)+"] > ").strip().lower()
    if not raw:
        order = previous
    else:
        labels = {str(i):name for i,name in enumerate(PROVIDERS,1)}
        order = list(dict.fromkeys(labels.get(v,v) for v in re.split(r"[,\s]+",raw) if v))
    if not order or any(n not in PROVIDERS for n in order) or ("offline" in order and len(order)>1):
        raise ValueError("Choose listed providers or offline by itself")
    cfg = {"provider":order[0]}
    if len(order)>1:
        cfg["order"] = order
    if "alpaca" in order:
        default = current.get("feed","iex")
        feed = input(f"Alpaca US feed (iex or sip per subscription) [{default}] > ").strip() or default
        if feed not in ("sip","iex"):
            raise ValueError("Expected iex or sip")
        cfg["feed"] = feed
    elif "feed" in current:
        cfg["feed"] = current["feed"]
    if "ibkr" in order:
        print("Enable socket clients and Read-Only API in TWS or Gateway. QuantLab uses localhost.")
        print("Default ports: TWS paper 7497, live 7496. Gateway paper 4002, live 4001.")
        port = current.get("ibkr_port",7497)
        client = current.get("ibkr_client",71)
        port = int(input(f"IBKR API port [{port}] > ").strip() or port)
        client = int(input(f"Unique positive client ID [{client}] > ").strip() or client)
        if not 1<=port<=65535 or not 1<=client<2**31:
            raise ValueError("Invalid IBKR port or client ID")
        cfg.update(ibkr_port=port,ibkr_client=client)
    elif "ibkr_port" in current:
        cfg.update(ibkr_port=current["ibkr_port"],ibkr_client=current.get("ibkr_client",71))
    if "databento" in order:
        print("Historical requests use XNAS.ITCH. Each download is estimated first.")
        print("Positive limits allow repeated charges, including fallbacks and watch. Credits may be used.")
        cap = float(input("Maximum estimated USD per historical request [0 = free only] > ").strip() or 0)
        if not np.isfinite(cap) or cap<0:
            raise ValueError("Enter a nonnegative USD limit")
        live = input("Use an existing Nasdaq TotalView live subscription? [y/N] > ").lower().strip()
        cfg.update(db_limit=cap,db_live=live in ("y","yes"))
    # A new preference list never implicitly renews permission for metered requests.
    keys = [k for name in order for k in PROVIDERS[name][2]]
    pending = {}
    for key in keys:
        print(f"Use the system keyring, or leave blank to use {key} / an existing key.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass(key + " > ").strip()
        if value:
            pending[key] = value
            if os.getenv(key):
                print(f"Environment variable {key} takes precedence.")
    if pending:
        try:
            import keyring
            for key, value in pending.items():
                keyring.set_password("QuantLab1:" + str(folder), key, value)
        except Exception:
            raise ValueError("Keyring unavailable. Set environment variables and leave prompts blank.") from None
    install_feeds(order)
    save(folder / "provider.json", cfg)
    print("Selected", " > ".join(order), "|", folder)


def normalize(frame):
    d = frame.copy()
    d.columns = [str(c).lower().strip() for c in d]
    if d.columns.has_duplicates:
        name = d.columns[d.columns.duplicated()][0]
        raise ValueError(f"Duplicate column {name!r}. Give each field a distinct column name.")
    for name in ("datetime", "timestamp", "date", "time"):
        if name in d:
            d = d.set_index(name)
            break
    if not isinstance(d.index, pd.DatetimeIndex):
        if pd.api.types.is_numeric_dtype(d.index):
            raise ValueError("Supply a datetime index or date column")
        d.index = pd.to_datetime(d.index, utc=True)
    if d.index.tz is not None:
        d.index = d.index.tz_convert("UTC").tz_localize(None)
    d.index.name = "datetime"
    if d.index.has_duplicates:
        duplicate = d.index[d.index.duplicated()][0]
        raise ValueError(f"Duplicate timestamp {duplicate}. Keep one bar per timestamp.")
    if d.index.hasnans or len(d) < 2:
        raise ValueError("Need two or more distinct, valid timestamps")
    if not set(OHLC).issubset(d):
        missing = ", ".join(key for key in OHLC if key not in d)
        raise ValueError(f"Missing price columns: {missing}. Supply open, high, low and close for each bar.")
    if "volume" not in d:
        d["volume"] = 0
    d = d[OHLC + ["volume"]].astype(float).sort_index()
    if (not np.isfinite(d.values).all() or (d[OHLC] <= 0).any().any()
            or (d.volume < 0).any() or (d.high < d[OHLC].max(axis=1)).any()
            or (d.low > d[OHLC].min(axis=1)).any()):
        # Only inspect individual cells if the vectorized validation failed.
        for stamp,bar in d.iterrows():
            for key,value in bar.items():
                if not np.isfinite(value) or value<0 or (key!="volume" and value==0):
                    expected = "nonnegative volume" if key=="volume" else "a positive price"
                    raise ValueError(f"Invalid {key} at {stamp}: {value}. Supply {expected}.")
            if bar.high<max(bar.open,bar.close,bar.low) or bar.low>min(bar.open,bar.close):
                raise ValueError(f"Prices at {stamp} fall outside the bar. Low {bar.low:g} and high {bar.high:g} must contain open {bar.open:g} and close {bar.close:g}.")
    return d


def demo(n=320, seed=42):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(rng.normal(.0007, .016, n).cumsum())
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, .004, n))
    return pd.DataFrame(dict(open=o, high=np.maximum(o,c)*1.008, low=np.minimum(o,c)*.992,
                             close=c, volume=rng.integers(1000, 50000, n)),
                        index=pd.bdate_range("2024-01-02", periods=n))


def get_json(url, params=None, headers=None):
    import requests
    try:
        response = requests.get(url, params=params, headers=headers, timeout=15, allow_redirects=False)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as error:
        code = getattr(getattr(error, "response", None), "status_code", "network/JSON")
        raise ValueError(f"Data request failed ({code}). Check connection, plan and credentials.") from None


def alpaca(folder, endpoint, **params):
    keys = PROVIDERS["alpaca"][2]
    headers = dict(zip(("APCA-API-KEY-ID", "APCA-API-SECRET-KEY"),
                       [secret(folder, k) for k in keys]))
    return get_json("https://data.alpaca.markets/v2/stocks/" + endpoint, params, headers)


def alpaca_quote(folder,symbol,cfg):
    feed = cfg.get("feed","iex")
    q = alpaca(folder, "quotes/latest", symbols=symbol, feed=feed)["quotes"][symbol]
    return dict(time=q["t"], bid=q["bp"], ask=q["ap"], bid_size=q["bs"],
                ask_size=q["as"], feed=feed)


def quote(folder,symbol,at=None):
    from .routing import resolve
    result, source = resolve(folder,"quote",symbol,at=at)
    return dict(result,source=source)


def fetch(folder, symbol, interval="1d", count=250, start=None, end=None):
    from .routing import resolve
    return resolve(folder,"bars",symbol,interval=interval,count=count,start=start,end=end)


def _yahoo_period(n,unit,count):
    if unit=="m":
        return "5d" if n=="1" else "1mo"
    if unit=="h":
        return "1y"
    # Leave room for holidays and missing sessions without fetching decades by default.
    sessions = count*int(n)*{"d":1,"wk":5,"mo":21}[unit]
    return next((period for capacity,period in ((110,"6mo"),(225,"1y"),(450,"2y"),
                                                (1125,"5y"),(2250,"10y"))
                 if sessions<=capacity),"max")


def _yahoo_bars(symbol,n,unit,count,start,end):
    import yfinance as yf
    from .feeds import Unavailable

    dates = dict(start=start,end=end) if start else dict(period=_yahoo_period(n,unit,count))
    try:
        # Request per-call exceptions without changing yfinance's global debug settings.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="'raise_errors' deprecated",category=DeprecationWarning)
            frame = yf.Ticker(symbol).history(interval=n+unit,auto_adjust=True,actions=False,
                                              timeout=15,raise_errors=True,**dates)
    except Exception as error:
        # Never print an upstream URL, cookie or credential in the shell.
        reason = (type(error).__name__+" "+str(error)).lower()
        if "ratelimit" in reason or "too many requests" in reason or "429" in reason:
            message = "rate limited, retry later"
        elif "resolv" in reason or "getaddrinfo" in reason:
            message = "DNS lookup failed, check connectivity"
        elif "timeout" in reason or "timed out" in reason:
            message = "request timed out, retry or check connectivity"
        elif "certificate" in reason or "sslerror" in reason:
            message = "TLS certificate verification failed"
        elif "connection" in reason:
            message = "connection failed, check network or proxy"
        elif "401" in reason or "403" in reason:
            message = "Yahoo rejected the request, retry later"
        elif "missingerror" in reason:
            message = "no prices returned, check symbol, dates and Yahoo connectivity"
        else:
            message = f"history request failed with {type(error).__name__}"
        raise Unavailable(message) from None
    if frame is None or frame.empty:
        raise Unavailable("empty response, check symbol, period and Yahoo connectivity")
    if not start:
        frame = frame.sort_index().tail(count)
    return frame


def standard_bars(folder,cfg,provider,symbol,interval,count,start,end):
    unit = re.fullmatch(r"(\d+)(min|m|h|day|d|wk|week|mo|month)", interval.lower())
    if not unit or not 1 <= count <= 10000:
        raise ValueError("Expected interval such as 5m, 1h, 1d and 1..10000 bars")
    n, suffix = unit.groups()
    u = {"min":"m","day":"d","week":"wk","month":"mo"}.get(suffix,suffix)
    if provider == "yahoo":
        return _yahoo_bars(symbol,n,u,count,start,end)
    elif provider == "twelve":
        size = n + dict(m="min",h="h",d="day",wk="week",mo="month")[u]
        params = dict(symbol=symbol, interval=size, timezone="UTC", outputsize=min(count,5000),
                      apikey=secret(folder,"TWELVE_DATA_API_KEY"))
        if start:
            params.update(start_date=start, end_date=end)
        result = get_json("https://api.twelvedata.com/time_series", params)
        if not result.get("values"):
            raise ValueError("No Twelve Data bars. Check symbol, interval, quota and key.")
        d = pd.DataFrame(result["values"])
    elif provider == "alpaca":
        size = n + dict(m="Min",h="Hour",d="Day",wk="Week",mo="Month")[u]
        params = dict(symbols=symbol, timeframe=size, sort="desc", feed=cfg.get("feed","iex"),
                      limit=count, adjustment="all", start=start or "2016-01-01")
        if end:
            params["end"] = end
        bars = alpaca(folder, "bars", **params)["bars"].get(symbol, [])
        d = pd.DataFrame(bars).rename(columns=dict(t="time",o="open",h="high",l="low",c="close",v="volume"))
    else:
        raise ValueError("Offline provider selected. Use demo, load or setup.")
    if d.empty:
        raise ValueError("No bars returned. Check symbol, interval and provider access.")
    return d
