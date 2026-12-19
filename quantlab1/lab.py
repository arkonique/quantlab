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
from . import data
from .depth import profile, profile_args
from .routing import resolve, sources
from .research import _validate, execute, orders, Costs, Report, panel, permutation, replay, statistics, bootstrap, block_bootstrap
from .studies import batchable, Study, TEMPLATE, RESERVED, Variables, signals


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

    def strategy(self, name, buy, sell):
        rules = {k:[v] if isinstance(v,str) else list(v) for k,v in (("buy",buy),("sell",sell))}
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
        first = {}
        # Each fold starts in cash. Search the affordable entries once per rule.
        affordable = (cash-self.costs.fee)/(opening[1:]*(1+self.costs.rate)) >= 1
        for name in names:
            sig = self.signals(name)
            decisions[name] = orders(sig.buy,sig.sell)
            first[name] = np.flatnonzero(affordable & sig.buy.to_numpy()[:-1] &
                                         ~sig.sell.to_numpy()[:-1]).tolist()
        rows = []
        def score(name, lo, hi):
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

    def trade(self, side, qty, price=None, *, account=None, reason="manual", time=None):
        if side not in ("buy","sell") or int(qty)!=qty or qty<=0:
            raise ValueError("Use buy or sell and positive whole shares")
        a = self.account() if account is None else account
        entry = a["positions"].setdefault(self.symbol,{"shares":0,"basis":0.})
        if price is None:
            price = float(self.frame.close.iloc[-1])
        if price<=0 or not math.isfinite(price):
            raise ValueError("Invalid price")
        fee = self.costs.charge(price*qty)
        pnl = None
        if side=="buy":
            debit = price*qty+fee
            if debit>a["cash"]:
                raise ValueError(f"Insufficient paper cash. Buying {qty} {self.symbol} costs {debit:,.2f} including fees. Available cash is {a['cash']:,.2f}.")
            a["cash"] -= debit
            entry["basis"] += debit
            entry["shares"] += qty
        else:
            if qty>entry["shares"]:
                raise ValueError(f"Cannot sell {qty} {self.symbol}. Your paper account holds {entry['shares']} shares.")
            basis = entry["basis"]*qty/entry["shares"]
            pnl = price*qty-fee-basis
            a["cash"] += price*qty-fee
            entry["shares"] -= qty
            entry["basis"] -= basis
        trade = dict(symbol=self.symbol,time=str(time or self.frame.index[-1]),side=side,
                     qty=qty,price=price,cost=fee,pnl=pnl,reason=reason)
        a["trades"].append(trade)
        data.save(self.account_file,a)
        return trade

    def step(self, name, qty=1):
        """One paper decision per symbol/strategy/newest open."""
        sig = self.signals(name).iloc[-2]
        a = self.account()
        key = self.symbol+"|"+name
        now = self.frame.index[-1]
        if key in a["seen"] and pd.Timestamp(a["seen"][key])>=now:
            return "Already processed this bar"
        a["seen"][key] = str(now)
        held = a["positions"].get(self.symbol,{}).get("shares",0)
        side = "sell" if sig.sell and held else "buy" if sig.buy and not held and not sig.sell else None
        if side:
            return self.trade(side,held or qty,float(self.frame.open.iloc[-1]),account=a,reason=name)
        data.save(self.account_file,a)
        return "Hold"
