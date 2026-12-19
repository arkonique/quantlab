"""Local state and read-only market data adapters."""
import getpass
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import requests

PROVIDERS = {
    "yahoo": ("Yahoo Finance via yfinance | no key", "", ()),
    "twelve": ("Twelve Data | bars", "https://twelvedata.com/account/api-keys",
               ("TWELVE_DATA_API_KEY",)),
    "alpaca": ("Alpaca | US bars and top quote",
               "https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data",
               ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")),
    "offline": ("Offline | demo and files", "", ()),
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


def setup(folder):
    current = config(folder)
    print("\n  QuantLab 1   /   Market data\n")
    for i, (name, (title, link, keys)) in enumerate(PROVIDERS.items(), 1):
        print(f"  {i}  {title}")
        if link:
            print(f"     Get keys at {link}")
    choice = input(f"\nProvider [{current['provider']}] > ").strip().lower()
    if choice in ("1", "2", "3", "4"):
        choice = list(PROVIDERS)[int(choice)-1]
    choice = choice or current["provider"]
    if choice not in PROVIDERS:
        raise ValueError("Choose a provider from the menu")
    cfg = {"provider": choice}
    if choice == "alpaca":
        feed = input("US feed (iex or sip per subscription) [iex] > ").strip() or "iex"
        if feed not in ("sip", "iex"):
            raise ValueError("Expected iex or sip")
        cfg["feed"] = feed
    keys = PROVIDERS[choice][2]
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
    save(folder / "provider.json", cfg)
    print("Selected", choice, cfg.get("feed",""), "|", folder)


def normalize(frame):
    d = frame.copy()
    d.columns = [str(c).lower().strip() for c in d]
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
    if d.index.has_duplicates or d.index.hasnans or len(d) < 2:
        raise ValueError("Need two or more distinct, valid timestamps")
    if not set(OHLC).issubset(d):
        raise ValueError("Supply open, high, low, close columns")
    if "volume" not in d:
        d["volume"] = 0
    d = d[OHLC + ["volume"]].astype(float).sort_index()
    if (not np.isfinite(d.values).all() or (d[OHLC] <= 0).any().any()
            or (d.volume < 0).any() or (d.high < d[OHLC].max(axis=1)).any()
            or (d.low > d[OHLC].min(axis=1)).any()):
        raise ValueError("Invalid OHLC range, price or volume")
    return d


def demo(n=320, seed=42):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(rng.normal(.0007, .016, n).cumsum())
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, .004, n))
    return pd.DataFrame(dict(open=o, high=np.maximum(o,c)*1.008, low=np.minimum(o,c)*.992,
                             close=c, volume=rng.integers(1000, 50000, n)),
                        index=pd.bdate_range("2024-01-02", periods=n))


def get_json(url, params=None, headers=None):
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


def quote(folder, symbol):
    cfg = config(folder)
    if cfg["provider"] != "alpaca":
        raise ValueError("Top quotes require Alpaca. Use book FILE for recorded depth.")
    q = alpaca(folder, "quotes/latest", symbols=symbol, feed=cfg["feed"])["quotes"][symbol]
    return dict(time=q["t"], bid=q["bp"], ask=q["ap"], bid_size=q["bs"],
                ask_size=q["as"], spread=q["ap"]-q["bp"], feed=cfg["feed"])


def fetch(folder, symbol, interval="1d", count=250, start=None, end=None):
    cfg = config(folder)
    provider = cfg["provider"]
    unit = re.fullmatch(r"(\d+)(min|m|h|day|d|wk|week|mo|month)", interval.lower())
    if not unit or not 1 <= count <= 10000:
        raise ValueError("Expected interval such as 5m, 1h, 1d and 1..10000 bars")
    n, suffix = unit.groups()
    u = {"min":"m","day":"d","week":"wk","month":"mo"}.get(suffix,suffix)
    if provider == "yahoo":
        import yfinance as yf
        period = {"m":"5d" if n == "1" else "1mo", "h":"1y"}.get(u,"max")
        dates = dict(start=start, end=end) if start else dict(period=period)
        d = yf.Ticker(symbol).history(interval=n+u, auto_adjust=True, timeout=15, **dates)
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
        params = dict(symbols=symbol, timeframe=size, sort="desc", feed=cfg["feed"],
                      limit=count, adjustment="all", start=start or "2016-01-01")
        if end:
            params["end"] = end
        bars = alpaca(folder, "bars", **params)["bars"].get(symbol, [])
        d = pd.DataFrame(bars).rename(columns=dict(t="time",o="open",h="high",l="low",c="close",v="volume"))
    else:
        raise ValueError("Offline provider selected. Use demo, load or setup.")
    if d.empty:
        raise ValueError("No bars returned. Check symbol, interval and provider access.")
    return normalize(d).tail(count), provider + (" "+cfg["feed"] if "feed" in cfg else "")
