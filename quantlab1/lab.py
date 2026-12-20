"""Public session API shared by the interactive shell and Python."""
from bisect import bisect_left
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

from core.indicators import _engine
from . import data, stats
from .depth import profile, profile_args
from .routing import resolve, sources
from .research import action, directions, simulate, _validate, execute, orders, Costs, Report, panel, permutation, replay, statistics, bootstrap, block_bootstrap
from .studies import SHORT_FIELDS, batchable, Study, TEMPLATE, RESERVED, Variables, signals


@dataclass
class Market:
    raw: pd.DataFrame
    source: str
    reload: object = None
    studies: dict = field(default_factory=dict)
    levels: dict = field(default_factory=dict)
    bins: int = 0
    placement: str = "vr"
    profile_options: dict = field(default_factory=dict)
    poc_options: dict | None = None
    tape: object = None
    book: object = None
    live_levels: int = 0
    live_provider: str | None = None
    live_tape: bool = False

    def calculate(self, bars):
        d = bars
        for item in self.studies.values():
            d = d.join(item.apply(d))
        return d

    @property
    def aliases(self):
        return {s.slug:s.name for s in self.studies.values() if s.name in self.frame}

    def update(self, bars):
        frame = self.calculate(bars)
        self.raw, self.frame = bars, frame

    def distribution(self, *, bins=24, source="auto", **options):
        if source not in ("auto","bars","book","tape"):
            raise ValueError("Choose source=auto, bars, tape or book")
        if source=="book" and self.book is None:
            raise ValueError("Load a book first with book FILE.csv, book auto or book at TIME")
        if source=="tape" and self.tape is None:
            raise ValueError("Load trades first with tape FILE.csv, tape auto or tape at TIME")
        return profile(self.raw, bins, self.tape if source in ("auto","tape") else None,
                       book=self.book if source=="book" else None, **options)

    def volume_profile(self):
        return self.distribution(bins=self.bins, **self.profile_options)


class Lab:
    def __init__(self, home=None):
        self.home = Path(home).resolve() if home else data.home()
        self.custom = self.home/"custom_indicators"
        self.custom.mkdir(exist_ok=True,parents=True)
        sample = self.custom/"_example.py"
        if not sample.exists():
            sample.write_text(TEMPLATE,encoding="utf8")
        self.markets = {}
        self.symbol = None
        self.rules = {}
        self.variables = Variables()
        self.costs = Costs()
        self.periods = 252
        self.on_change = None

    def changed(self):
        if self.on_change:
            self.on_change(self)

    @property
    def market(self):
        if self.symbol is None:
            raise ValueError("Start with demo, load or t SYMBOL")
        return self.markets[self.symbol]

    @property
    def frame(self):
        return self.market.frame

    def use(self, symbol):
        symbol = symbol.upper()
        if symbol not in self.markets:
            raise ValueError("Unknown ticker")
        self.symbol = symbol
        self.changed()
        return self.frame

    def load(self, symbol, bars, source="Python", reload=None):
        symbol = symbol.upper()
        if not re.fullmatch(r"[A-Z0-9.^=/_:-]{1,60}",symbol):
            raise ValueError("Invalid ticker")
        raw = data.normalize(bars)
        m = self.markets.get(symbol,Market(raw,source))
        m.update(raw)
        m.source,m.reload = source,reload
        self.markets[symbol] = m
        self.symbol = symbol
        if m.live_levels:
            m.book = None
        if m.live_tape:
            m.tape = None
        failures = []
        try:
            if m.live_levels:
                try:
                    m.book,_ = resolve(self.home,"book",symbol,levels=m.live_levels,only=m.live_provider)
                except ValueError as exc:
                    failures.append(str(exc))
            if m.live_tape:
                try:
                    m.tape,_ = resolve(self.home,"tape",symbol)
                except ValueError as exc:
                    failures.append(str(exc))
        finally:
            self.changed()
        if failures:
            raise ValueError("Bars refreshed. "+" ".join(failures))
        return self.frame

    def file(self, symbol, path):
        p = Path(path).expanduser().resolve()
        def read():
            return pd.read_excel(p) if p.suffix.lower()==".xlsx" else pd.read_csv(p)
        return self.load(symbol,read(),p.name,lambda:self.file(symbol,p))

    def ticker(self, symbol, interval="1d", count=250, start=None, end=None):
        symbol = symbol.upper()
        bars,source = data.fetch(self.home,symbol,interval,count,start,end)
        return self.load(symbol,bars,source+" "+interval,
                         lambda:self.ticker(symbol,interval,count,start,end))

    def refresh(self):
        if not self.market.reload:
            raise ValueError("Use a provider ticker or file to refresh")
        return self.market.reload()

    def add(self, spec, *args, alias=None, **params):
        m = self.market
        if spec.lower() in ("vp","volumeprofile","profile","poc"):
            if alias:
                raise ValueError("Profiles and POC are chart layers. Omit the field alias")
            method = self.poc if spec.lower()=="poc" else self.profile
            return method(**profile_args(args,params))
        study = Study(self.custom,spec,*args,**params)
        if alias:
            study.name = alias.lower()
        name = study.name
        if not name.isidentifier() or name in RESERVED or name in self.variables or name in m.levels:
            raise ValueError("Use a unique identifier, e.g. as fast")
        if name in m.studies:
            raise ValueError(f"{name} already exists. Use 'as NAME' or remove it.")
        result = study.apply(m.frame)
        if set(result).intersection(m.levels) or set(result).intersection(self.variables):
            raise ValueError("Level and indicator names overlap")
        m.frame = m.frame.join(result)
        m.studies[name] = study
        self.changed()
        return list(result)

    def level(self, name, price):
        name = name.lower()
        if (not name.isidentifier() or name in RESERVED or name in self.frame
                or name in self.variables or name in self.market.aliases or not math.isfinite(price) or price<=0):
            raise ValueError("Use a distinct name and positive price")
        self.market.levels[name] = float(price)
        self.changed()

    def remove(self, name):
        m = self.market
        if name in m.levels:
            del m.levels[name]
        elif name in ("profile","vp","volumeprofile"):
            m.bins = 0
            m.profile_options = {}
        elif name=="poc" and m.poc_options is not None:
            m.poc_options = None
        elif name=="book":
            m.book = None
            m.live_levels = 0
            m.live_provider = None
        else:
            if name.isdigit() and 1<=int(name)<=len(m.studies):
                name = list(m.studies)[int(name)-1]
            if name not in m.studies:
                name = next((k for k,v in reversed(m.studies.items()) if v.slug==name),None)
            if name is None:
                raise ValueError("No such study or level")
            before = m.studies.copy()
            del m.studies[name]
            try:
                m.update(m.raw)
            except Exception:
                m.studies = before
                raise
        self.changed()

    def chart(self):
        from .display import chart
        return chart(self)

    def profile(self, bins=24, *, low=None, high=None, window=None, panel="vr", source="auto"):
        if panel not in ("vl","vr"):
            raise ValueError("Use panel=vl for left or panel=vr for right")
        m = self.market
        options = dict(low=low, high=high, window=window, source=source)
        vp = m.distribution(bins=bins, **options)
        m.bins, m.placement, m.profile_options = bins, panel, options
        self.changed()
        return vp

    def poc(self, bins=None, *, low=None, high=None, window=None, panel=0, source=None):
        """Overlay the selected distribution's POC. Never expose the final bin to earlier rules."""
        if panel != 0:
            raise ValueError("POC is a price line. Use panel=0")
        m = self.market
        options = dict(bins=m.bins, **m.profile_options) if m.bins else {}
        options.update({k:v for k,v in dict(bins=bins,low=low,high=high,window=window,
                                            source=source).items() if v is not None})
        if options.get("source")=="book":
            raise ValueError("Resting depth has no traded POC. Use source=bars or source=tape")
        value = m.distribution(**options).attrs["poc"]
        m.poc_options = options
        self.changed()
        return value

    def sources(self):
        return sources(self.home)

    def quote(self,at=None):
        return data.quote(self.home,self.symbol,at=at)

    def book(self,levels=5,*,at=None,only=None):
        m = self.market
        result,_ = resolve(self.home,"book",self.symbol,levels=levels,at=at,only=only)
        m.book = result
        m.live_levels = levels if at is None else 0
        m.live_provider = only
        self.changed()
        return result

    def tape(self,*,at=None):
        m = self.market
        result,_ = resolve(self.home,"tape",self.symbol,at=at)
        m.tape = result
        m.live_tape = at is None
        self.changed()
        return result

    def export_data(self, path):
        path = Path(path).expanduser().resolve()
        d = self.frame.reset_index()
        ext = path.suffix.lower()
        if ext in (".json",".jsonl",".ndjson"):
            d.to_json(path,orient="records",date_format="iso",lines=ext!=".json")
        elif ext in (".html",".htm"):
            d.to_html(path,index=False)
        elif ext in (".md",".markdown"):
            d.to_markdown(path,index=False)
        elif ext==".xlsx":
            d.to_excel(path,index=False)
        elif ext==".csv":
            d.to_csv(path,index=False)
        elif ext==".parquet":
            d.to_parquet(path,index=False)
        elif ext==".feather":
            d.to_feather(path)
        elif ext in (".pkl",".pickle"):
            d.to_pickle(path)
        else:
            raise ValueError("Expected CSV, XLSX, HTML, Markdown, JSON, JSONL, Parquet, Feather or pickle")
        return path

    def context(self):
        if self.symbol:
            return self.frame,self.market.levels,self.market.aliases
        return None,{},{}

    def define(self, name, expression):
        return self.variables.define(name,str(expression),*self.context())

    def value(self, name):
        return self.variables.resolve(name.lower(),*self.context())

    def strategy(self, name, buy=None, sell=None, *, short=None, cover=None, long=None, exit_long=None):
        if (long is not None and buy is not None) or (exit_long is not None and sell is not None):
            raise ValueError("Use either buy/sell or long/exit_long for the long rules")
        sides = dict(buy=long if long is not None else buy, sell=exit_long if exit_long is not None else sell,
                     short=short, cover=cover)
        rules = {k:[v] if isinstance(v,str) else list(v or []) for k,v in sides.items()}
        if not rules["short"] and not rules["cover"]:
            del rules["short"], rules["cover"]
        elif not rules["buy"] and not rules["sell"]:
            del rules["buy"], rules["sell"]
        signals(rules,self.frame,self.market.levels,self.market.aliases,self.variables)
        self.rules[name] = rules
        return rules

    def signals(self, name, frame=None):
        if name not in self.rules:
            raise ValueError(f"Define strategy {name} first")
        return signals(self.rules[name],self.frame if frame is None else frame,
                       self.market.levels,self.market.aliases,self.variables)

    def stats(self, other=None, **kwargs):
        return statistics(self.frame,self.markets[other.upper()].raw if other else None,self.periods,**kwargs)

    def _samples(self, sources):
        """Resolve field names without changing the active market.

        Match price timestamps before taking returns. This keeps the start and
        end dates identical even when one exchange has a holiday.
        """
        values, transforms = [], {}
        for i,source in enumerate(sources):
            if not isinstance(source,str):
                values.append(source)
                continue
            name = source.lower()
            ticker = source.upper()
            market = self.markets.get(self.symbol)
            if name in self.variables:
                values.append(self.value(name))
                continue
            if ticker in self.markets and (source.isupper() or name not in SHORT_FIELDS
                    and (market is None or name not in market.frame)):
                market, name = self.markets[ticker], "returns"
            elif "." in source:
                symbol, name = name.rsplit(".",1)
                if symbol.upper() not in self.markets:
                    raise ValueError(f"Unknown loaded symbol '{symbol.upper()}'")
                market = self.markets[symbol.upper()]
            if market is None:
                raise ValueError("Start with demo, load or t SYMBOL")
            if name in ("returns","logreturns"):
                transforms[i] = name
                name = "close"
            key = SHORT_FIELDS.get(name,name)
            if key not in market.frame:
                key = market.aliases.get(key,key)
            if key not in market.frame:
                raise ValueError(f"Unknown field {source}. Use show to see names")
            values.append(market.frame[key])
        if transforms:
            if not all(isinstance(x,pd.Series) for x in values):
                raise ValueError("Cannot pair dated returns with an unindexed vector")
            joined = pd.concat(values,axis=1,join="inner",ignore_index=True)
            values = [joined[i] for i in range(len(values))]
            for i,kind in transforms.items():
                ratio = values[i]/values[i].shift()
                values[i] = ratio-1 if kind=="returns" else np.log(ratio.where(ratio>0))
        return values

    def stat(self, metric, *sources, window=None, lag=1, q=.5):
        """A scalar statistic on fields, indicators, variables or loaded symbols."""
        return stats.calculate(metric,*self._samples(sources or ("returns",)),
                               window=window,lag=lag,q=q)

    def describe(self, source="returns", window=None):
        return stats.describe(*self._samples([source]),window=window)

    def regress(self, y, x, window=None):
        return stats.regress(*self._samples([y,x]),window=window)

    def matrix(self, *sources, method="corr", window=None):
        if len(set(sources))!=len(sources):
            raise ValueError("Use distinct names for matrix columns")
        return stats.matrix(dict(zip(sources,self._samples(sources))),method,window)

    def rolling(self, metric, *sources, window):
        return stats.rolling(metric,*self._samples(sources),window=window)

    def label(self, result, name=""):
        result.title += f"   /   {self.symbol} {name}"
        result.note += " | " + self.market.source
        return result

    def backtest(self, name, cash=10000, qty=None):
        report = replay(self.market.raw,self.signals(name),cash,self.costs,self.periods,qty)
        return self.label(report,name)

    def bootstrap(self, **kwargs):
        return self.label(bootstrap(self.market.raw,**kwargs))

    def block_bootstrap(self, block=5, **kwargs):
        return self.label(block_bootstrap(self.market.raw,block,**kwargs))

    def permutation(self, name, runs=200, seed=42, cash=10000, qty=None):
        market = self.market
        _validate(cash,self.periods,len(market.raw),qty)
        def score(raw):
            sig = self.signals(name,market.calculate(raw))
            if "short" in sig or self.costs.leverage>1:
                return simulate(raw.open.to_numpy(),raw.close.to_numpy(),directions(sig),
                                cash,self.costs,self.periods,qty)
            return execute(raw.open.to_numpy(),raw.close.to_numpy(),orders(sig.buy,sig.sell),
                           cash,self.costs,qty)

        def score_many(block):
            # One column per shuffled path. Time remains the rolling/ewm axis.
            fields = {k:pd.DataFrame(block[:,:,i].T) for i,k in enumerate((*data.OHLC,"volume"))}
            for study in market.studies.values():
                values = study.compute(fields)
                if np.isinf(values.to_numpy()).any():
                    values = values.replace([np.inf,-np.inf],np.nan)
                fields[study.name] = values
            sig = self.signals(name,fields)
            if "short" in sig or self.costs.leverage>1:
                masks = directions(sig)
                return [simulate(path[:,0],path[:,3],tuple(x[:,j] for x in masks),
                                 cash,self.costs,self.periods,qty) for j,path in enumerate(block)]
            buy,sell = (sig[k].to_numpy().T for k in ("buy","sell"))
            if type(self.costs) is Costs:
                result = _engine.returns(block[:,:,0],block[:,:,3],buy,sell,cash,
                                         self.costs.fee,self.costs.rate,qty)
                if result is not None:
                    return result
            return [execute(path[:,0],path[:,3],orders(b,s),cash,self.costs,qty)
                    for path,b,s in zip(block,buy,sell)]

        use_batch = name in self.rules and batchable(market.studies.values(),self.rules[name],self.variables)
        r = permutation(market.raw,score,runs,seed,_batch_score=score_many if use_batch else None)
        r.note += f" | Capital {cash:g}, {self.costs}"
        return self.label(r,name)

    def walk(self, names, train, test, cash=10000):
        if min(train,test)<2 or train+test>len(self.frame) or not names:
            raise ValueError("Need candidates and enough bars for training and test windows")
        _validate(cash,self.periods,train,None)
        opening,close = self.market.raw.open.to_numpy(),self.market.raw.close.to_numpy()
        decisions = {}
        margin = {}
        first = {}
        # Each fold starts in cash. Search the affordable entries once per rule.
        affordable = (cash-self.costs.fee)/(opening[1:]*(1+self.costs.rate)) >= 1
        for name in names:
            sig = self.signals(name)
            if "short" in sig or self.costs.leverage>1:
                margin[name] = directions(sig)
                continue
            decisions[name] = orders(sig.buy,sig.sell)
            first[name] = np.flatnonzero(affordable & sig.buy.to_numpy()[:-1] &
                                         ~sig.sell.to_numpy()[:-1]).tolist()
        rows = []
        def score(name, lo, hi):
            if name in margin:
                return simulate(opening,close,margin[name],cash,self.costs,self.periods,lo=lo,hi=hi)
            entries = first[name]
            i = bisect_left(entries,lo)
            if i == len(entries) or entries[i] >= hi-1:
                return 0.0
            return execute(opening,close,decisions[name],cash,self.costs,lo=entries[i],hi=hi)
        opening,close = opening.tolist(),close.tolist()
        starts = range(train,len(self.frame)-test+1,test)
        for mid in starts:
            training = {n:score(n,mid-train,mid) for n in names}
            best = max(training,key=training.get)
            rows.append((best,training[best],score(best,mid,mid+test)))
        index = self.frame.index
        df = pd.DataFrame(rows,columns=["rule","train","test"])
        df.insert(0,"end",index.take(np.asarray(starts)+test-1))
        df.insert(0,"start",index.take(starts))
        return self.label(Report("Walk-forward",{"Folds":len(df),"Mean test %":df.test.mean(),
                    "Worst test %":df.test.min()},[panel("Net return by fold (%)",df[["train","test"]],"bar")],
                    df, f"Rank by training return. Each window starts flat with {cash:g}. Descriptive average."))

    @property
    def account_file(self):
        return self.home/"paper.json"

    def account(self):
        if self.account_file.exists():
            return json.loads(self.account_file.read_text(encoding="utf8"))
        return dict(cash=10000.,positions={},trades=[],seen={})

    def reset(self, cash):
        if not math.isfinite(cash) or cash<=0:
            raise ValueError("Cash must be positive")
        data.save(self.account_file,dict(cash=cash,positions={},trades=[],seen={}))

    def _portfolio(self, account):
        equity = account["cash"]
        gross = longs = restricted = 0.
        for symbol,pos in account["positions"].items():
            n = pos["shares"]
            if not n:
                continue
            if "mark" not in pos:  # Accounts saved before short positions were supported.
                pos["mark"] = (float(self.markets[symbol].raw.close.iloc[-1])
                               if symbol in self.markets else pos["basis"]/n)
            value = n*pos["mark"]
            equity += value
            gross += abs(value)
            longs += max(value,0)
            restricted += pos.get("proceeds",0)
        return equity, gross, longs, max(0,restricted-account["cash"])

    def paper_status(self):
        account = self.account()
        equity,gross,_,loan = self._portfolio(account)
        return {"Cash":account["cash"], "Equity":equity, "Gross exposure":gross,
                "Buying power":max(0,equity/self.costs.initial-gross), "Margin loan":loan,
                "Maintenance required":gross*self.costs.maintenance,
                "Interest paid":account.get("interest",0), "Borrow paid":account.get("borrow",0)}

    def _fill(self, account, symbol, side, qty, price, reason, time):
        pos = account["positions"].setdefault(symbol,{"shares":0,"basis":0.})
        held = pos["shares"]
        pos["mark"] = price
        fee = self.costs.charge(price*qty)
        delta = qty if side in ("buy","cover") else -qty
        debit = delta*price+fee
        pnl = None
        if side in ("buy","short"):
            if held*delta < 0:
                raise ValueError("Close the current position with sell or cover before changing direction")
            equity,gross,_,_ = self._portfolio(account)
            available = equity-gross*self.costs.initial
            maximum = self.costs.capacity(available,price)
            if qty>maximum:
                raise ValueError(f"Insufficient paper cash or margin. At {price:g} you can open at most {maximum} more shares including costs.")
            pos["basis"] += debit
            if side=="short":
                pos["proceeds"] = pos.get("proceeds",0.)+price*qty
        else:
            if held*delta>=0 or qty>abs(held):
                raise ValueError(f"Cannot {side} {qty} {symbol}. Your paper account holds {held} shares.")
            fraction = qty/abs(held)
            basis = pos["basis"]*fraction
            pnl = -debit-basis
            pos["basis"] -= basis
            if side=="cover":
                pos["proceeds"] *= 1-fraction
        account["cash"] -= debit
        pos.update(shares=held+delta, asof=str(time))
        trade = dict(symbol=symbol,time=str(time),side=side,shares=qty,price=price,
                     cost=fee,pnl=pnl,reason=reason)
        account["trades"].append(trade)
        return trade

    def _liquidate(self, account, time, phase):
        equity,gross,_,_ = self._portfolio(account)
        if not self.costs.breached(equity,gross):
            return None
        for symbol,pos in account["positions"].items():
            n = pos["shares"]
            if n:
                self._fill(account,symbol,"sell" if n>0 else "cover",abs(n),
                           pos["mark"],"margin "+phase,time)
        return account["trades"][-1]

    def _settle(self, account, time, price):
        pos = account["positions"].get(self.symbol)
        if not pos or not pos["shares"]:
            return None
        pos["mark"] = price
        if pos.get("charged")!=str(time):
            _,_,longs,debt = self._portfolio(account)
            value = pos["shares"]*price
            allocated = debt*value/longs if value>0 and longs else 0.
            interest,borrow = self.costs.financing(allocated,max(0,-value),self.periods)
            account["cash"] -= interest+borrow
            pos["basis"] += interest+borrow
            account["interest"] = account.get("interest",0.)+interest
            account["borrow"] = account.get("borrow",0.)+borrow
            pos["charged"] = str(time)
        pos["asof"] = str(time)
        return self._liquidate(account,time,"close")

    def _advance(self, account, before_open=False):
        """Accrue the active symbol's unprocessed bars, with no invented signals."""
        pos = account["positions"].get(self.symbol)
        if not pos or not pos["shares"]:
            return None
        bars = self.market.raw
        if "asof" not in pos:
            # An older ledger has no financing cursor. Start at this close without
            # retroactively applying new rates to bars from a previous session.
            pos.update(asof=str(bars.index[-1]),mark=float(bars.close.iloc[-1]))
        start = pd.Timestamp(pos["asof"])
        if start>bars.index[-1]:
            raise ValueError("Paper position is newer than this history. Load the latest bars.")
        first = bars.index.searchsorted(start,side="right")
        for row in bars.iloc[first:len(bars)-int(before_open)].itertuples():
            pos["mark"] = float(row.open)
            forced = self._liquidate(account,row.Index,"open") or self._settle(account,row.Index,float(row.close))
            if forced:
                return forced
        return None

    def mark(self):
        """Mark the active paper position through the latest loaded close."""
        a = self.account()
        result = self._advance(a)
        pos = a["positions"].get(self.symbol)
        if pos and pos["shares"]:
            # A live source may revise the last price without appending a bar.
            pos["mark"] = float(self.frame.close.iloc[-1])
            result = self._liquidate(a,self.frame.index[-1],"close")
        data.save(self.account_file,a)
        return result or self.paper_status()

    def trade(self, side, qty, price=None, *, account=None, reason="manual", time=None):
        if side not in ("buy","sell","short","cover") or int(qty)!=qty or qty<=0:
            raise ValueError("Use buy, sell, short or cover with positive whole shares")
        a = self.account() if account is None else account
        price = float(self.frame.close.iloc[-1] if price is None else price)
        if price<=0 or not math.isfinite(price):
            raise ValueError("Invalid price")
        time = self.frame.index[-1] if time is None else time
        forced = self._advance(a)
        if not forced:
            pos = a["positions"].get(self.symbol)
            if pos and pos["shares"]:
                pos["mark"] = price
                forced = self._liquidate(a,time,"order")
        result = forced or self._fill(a,self.symbol,side,int(qty),price,reason,time)
        data.save(self.account_file,a)
        return result

    def step(self, name, qty=1):
        """Act once at the latest open, then mark and finance at the close."""
        if int(qty)!=qty or qty<=0:
            raise ValueError("Use positive whole shares")
        sig = self.signals(name).iloc[-2]
        a = self.account()
        key = self.symbol+"|"+name
        now = self.frame.index[-1]
        if key in a["seen"] and pd.Timestamp(a["seen"][key])>=now:
            return "Already processed this bar"
        forced = self._advance(a,before_open=True)
        pos = a["positions"].get(self.symbol,{})
        held = pos.get("shares",0)
        price = float(self.frame.open.iloc[-1])
        if held and pos.get("asof")==str(now):
            return "Already marked this bar"
        a["seen"][key] = str(now)
        if held:
            pos["mark"] = price
            forced = self._liquidate(a,now,"open")
        result = forced
        if not forced:
            side = action(held,*(sig.get(k,False) for k in ("buy","sell","short","cover")))
            if side:
                result = self._fill(a,self.symbol,side,abs(held) or int(qty),price,name,now)
            result = self._settle(a,now,float(self.frame.close.iloc[-1])) or result
        data.save(self.account_file,a)
        return result or "Hold"
