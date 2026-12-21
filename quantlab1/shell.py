"""QuantLab 1 line-oriented shell. No broker order endpoints."""
import argparse
import inspect
import math
import os
from pathlib import Path
import re
import shlex
import sys
import time
import webbrowser

import numpy as np
import pandas as pd

from . import data, console, stats
from .arguments import check, Problem, COST_FIELDS
from .rates import settings, summary, fraction
from core.indicators._engine import engine
from .commands import ALIASES, COMMANDS, expand, reference
from .depth import Book, trades
from .display import LiveChart, chart, fmt, terminal
from .lab import Lab
from .routing import CAPABILITIES
from .research import Report, panel, monte_carlo, sizing
from .studies import ALIASES as STUDY_NAMES, catalog

STAT_COMMANDS = stats.SINGLE | stats.PAIR | {"describe","regress","matrix","rolling"}

MANUAL = Path(__file__).with_name("QuantLab1-Manual.pdf")
LEVELS = {"sl":"stoploss","stop":"stoploss","tp":"target","takeprofit":"target",
          "support":"support","resistance":"resistance","entry":"entry","target":"target","stoploss":"stoploss"}


def lines(line):
    # Keep literal quotes in definitions, paths with spaces and Windows separators.
    quote = None
    start = 0
    for i,ch in enumerate(line+";"):
        if quote:
            if ch==quote and line[i-1]!="\\":
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in ";#":
            raw = line[start:i]
            part = raw.strip()
            if part:
                yield start+len(raw)-len(raw.lstrip()),part
            if ch=="#":
                return
            start = i+1
    if quote:
        yield start,line[start:]


def tokenize(part):
    match = re.fullmatch(r"(\w+)\s+(\w+)\s*=\s*(.+)",part)
    if match and ALIASES.get(match[1].lower(), match[1].lower()) == "define":
        return ["define",match[2],match[3]]
    lexer = shlex.shlex(part,posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    try:
        return list(lexer)
    except ValueError as exc:
        raise Problem("Unclosed quote","Close the argument with the same quote character.",part[max(part.rfind('"'),part.rfind("'")):]) from exc


def pairs(mapping):
    return "  |  ".join(f"{key} {fmt(value)}" for key,value in mapping.items())


def positive(value):
    n = int(value)
    if n<1:
        raise Problem(f"Expected a positive whole number, got {value}", "Enter 1 or more.",value)
    return n


def datestring(value):
    if len(value)>10 and value[10]=="-":
        return value[:10]+" "+value[11:].replace("-",":")
    return value


class Shell:
    def __init__(self,lab=None,batch=False):
        self.lab = lab or Lab()
        self.lab.on_change = self.redraw
        self.batch = batch
        self.view = "browser"
        self.live = None
        self.draft = None
        self.last = None
        self.last_path = None
        self.files = []
        self.done = False
        self.startup_check = None

    def path(self,name):
        base = self.files[-1].parent if self.files else Path.cwd()
        return base / Path(name).expanduser()

    def redraw(self,lab):
        if self.live:
            self.live.update(lab)
        if self.view!="browser":
            print(terminal(chart(lab),self.view=="ascii",color=console.colors()))

    def run(self,path):
        path = path.resolve()
        if path in self.files or len(self.files)>20:
            raise ValueError("Recursive script")
        self.files.append(path)
        before = self.draft
        try:
            text = path.read_text(encoding="utf-8-sig")
            self.execute(text,source=path.name)
            if not self.done and self.draft is not None and before is None:
                from .diagnostics import diagnose
                issue = Problem(f"Unfinished strategy '{self.draft['name']}'","Add 'end' after the last rule or use 'cancel' to discard it.")
                raise diagnose(issue,self.lab,(path.name,len(text.splitlines())+1,"",0,"","end",[]))
        finally:
            self.files.pop()

    def execute(self,text,*,source=None):
        """Run one prompt submission, including bracketed pastes, in order."""
        for number,line in enumerate(text.splitlines(),1):
            if self.done:
                break
            for start,part in lines(line):
                if self.done:
                    break
                cmd,args = "",[]
                try:
                    words = tokenize(part)
                    cmd = words[0].lower()
                    args = words[1:]
                    if re.fullmatch(r"p[0-9]+",cmd):
                        args.insert(0,cmd[1:])
                        cmd = "print"
                    if cmd not in COMMANDS and words[0].startswith("t") and len(cmd)>1:
                        args.insert(0,words[0][1:])
                        cmd = "ticker"
                    cmd, args = expand(cmd,args)
                    if cmd not in ("define","vars","undef") and "$" in part:
                        args = [re.sub(r"\$([A-Za-z_]\w*)",self.substitute,arg) for arg in args]
                    self.dispatch(cmd,args)
                    if self.draft and cmd in ("buy","sell","short","cover"):
                        self.rule_sources[cmd].append((source or "input",number,line,start,part,cmd,args))
                except Exception as exc:
                    from .diagnostics import Diagnostic, diagnose
                    if isinstance(exc,Diagnostic):
                        raise
                    location = (source or "input",number,line,start,part,cmd,args)
                    if cmd=="end" and hasattr(exc,"rule_location"):
                        side,index = exc.rule_location
                        location = self.rule_sources[side][index]
                    raise diagnose(exc,self.lab,location) from None

    def substitute(self,match):
        value = self.lab.value(match.group(1))
        if isinstance(value,pd.Series):
            raise ValueError("Use a series by name in a rule")
        return str(value.tolist() if isinstance(value,np.ndarray) else value)

    def ticker(self,text):
        first,_,rest = text[0].partition(":")
        if first.upper().startswith("FAKE") and (rest or len(text)>1):
            self.lab.file(first,self.path(rest or text[1]))
        else:
            spec = text[0].split(":")+text[1:]
            if 3<=len(spec)<=4 and re.match(r"\d{4}-",spec[1]):
                self.lab.ticker(first,spec[3] if len(spec)>3 else "1d",10000,
                                datestring(spec[1]),datestring(spec[2]))
            elif len(spec)<=3:
                self.lab.ticker(first,spec[1] if len(spec)>1 else "1d",
                                int(spec[2]) if len(spec)>2 else 250)
            else:
                raise ValueError("Use tSYMBOL:1d:250 or tSYMBOL:START:END:1d")

    def dispatch(self,cmd,a):
        lab = self.lab
        sub = a[0].lower() if a else ""
        if cmd=="bootstrap" and sub=="block":
            return self.dispatch("blockboot",a[1:])
        if cmd=="stats" and a and sub.upper() not in lab.markets:
            if sub=="list":
                print(console.help_text(reference("stats")))
                return
            metric = stats.ALIASES.get(sub,sub)
            if metric in STAT_COMMANDS:
                return self.dispatch(metric,a[1:])
        check(cmd,a,sub)
        if cmd=="exit":
            self.done = True
        elif cmd=="help":
            study_only = sub in ("indicator","i") and len(a)==2
            name = a[1].lower() if study_only else sub
            usage = "" if study_only else reference(" ".join(a))
            if usage:
                print(console.help_text(usage))
                return
            topic = STUDY_NAMES.get(name,name)
            studies = catalog(lab.custom)
            if topic in studies:
                group,factory = studies[topic]
                signature = factory if group=="custom" else inspect.signature(factory)
                if group!="custom" and "df" in signature.parameters:
                    signature = signature.replace(parameters=[p for p in signature.parameters.values() if p.name!="df"])
                console.label(group,topic,signature)
                if hasattr(factory,"description"):
                    print(factory.description)
                    if factory.suffixes:
                        console.label("Fields",", ".join(topic+"_"+k for k in factory.suffixes))
                    if group=="candles":
                        print("1 match, 0 absent, -1 bearish (directional patterns).")
            elif topic in ("poc","profile","vp","volumeprofile"):
                print(console.help_text(reference("poc" if topic=="poc" else "profile")))
            else:
                from .diagnostics import unknown
                raise unknown("help topic",name,[*COMMANDS,*studies],"Type 'h' for all commands or 'il' for indicators.")
        elif cmd=="define":
            if len(a)!=2 or a[1]=="=":
                raise Problem("A definition needs a name and a value","Try 'd fast = 5' or 'd weights = [0.3, 0.7]'.")
            lab.define(a[0],a[1])
            self.dispatch("vars",[a[0]])
        elif cmd=="vars":
            for name in ([sub] if sub else lab.variables):
                v = lab.value(name)
                kind = "vector" if isinstance(v,np.ndarray) else type(v).__name__
                console.label(name,"("+kind+")",v.tail().to_string() if isinstance(v,pd.Series) else repr(v))
        elif cmd=="undef":
            del lab.variables[sub]
        elif cmd=="manual":
            print(MANUAL)
            if not self.batch:
                webbrowser.open(MANUAL.as_uri())
        elif cmd=="updates":
            from .updater import configure, preference
            if a:
                configure(lab.home,sub)
            self.startup_check = None
            console.label("Startup updates",preference(lab.home))
        elif cmd=="update":
            from .updater import update
            update()
            self.startup_check = None
        elif cmd=="setup":
            data.setup(lab.home)
        elif cmd=="paths":
            console.table(("Location","Path"),[("State",lab.home),("Indicators",lab.custom),("Reports",lab.home/"reports"),("Manual",MANUAL)],wrap_last=False)
            console.label("Calculation engine",engine())
        elif cmd=="run":
            self.run(self.path(a[0]))
        elif cmd in ("demo","ticker","load","use","refresh"):
            if cmd=="demo":
                if a and int(a[0])<2:
                    raise Problem("Demo needs at least two bars","Try 'm 320 42' for 320 simulated bars.",index=0)
                lab.load("DEMO",data.demo(*map(int,a)),"Synthetic")
            elif cmd=="ticker":
                self.ticker(a)
            elif cmd=="load":
                lab.file(a[0],self.path(a[1]))
            elif cmd=="use":
                lab.use(sub)
            else:
                lab.refresh()
            console.label(lab.symbol,lab.market.source,len(lab.frame),"bars |",lab.frame.index[-1],
                  "| close",console.style(fmt(lab.frame.close.iloc[-1]),"bold"))
        elif cmd in ("sources","request"):
            order = lab.sources()
            console.label("Search order"," > ".join(order) or "offline")
            cfg = data.config(lab.home)
            for name in order:
                info = ""
                if name=="ibkr":
                    info = f"localhost port {cfg.get('ibkr_port',7497)}"
                elif name=="databento":
                    info = f"XNAS.ITCH | live {cfg.get('db_live',False)} | USD {cfg.get('db_limit',0):g} per history request"
                elif name=="coinbase":
                    info = "crypto"
                elif name=="alpaca":
                    info = cfg.get("feed","iex")
                print(f"  {name:<12} {', '.join(CAPABILITIES[name]):<26} {info}")
            if lab.symbol:
                print(lab.symbol,lab.market.source,lab.frame.index[-1])
        elif cmd=="list":
            if not lab.markets:
                print("No symbols loaded.")
            else:
                console.table(("Symbol","Bars","Source"),[("* "+k if k==lab.symbol else "  "+k,len(v.raw),v.source)
                                                           for k,v in lab.markets.items()])
        elif cmd=="periods":
            lab.periods = positive(sub)
            print(lab.periods,"bars/year")
        elif cmd=="watch":
            seconds = float(sub or 30)
            if not math.isfinite(seconds) or seconds<1 or self.batch:
                raise ValueError("Interactive watch requires at least one second")
            print(f"Watching {lab.symbol}  |  Ctrl+C to stop")
            while True:
                lab.refresh()
                print(lab.symbol,lab.frame.index[-1],fmt(lab.frame.close.iloc[-1]))
                if len(a)>1:
                    print(lab.step(a[1],positive(a[2]) if len(a)>2 else 1))
                time.sleep(seconds)
        elif cmd=="indicator" and sub in ("list","current","active","show","added","rm","remove","del","delete","clear","reset"):
            action = ("indicators" if sub=="list" else "clear" if sub in ("clear","reset")
                      else "remove" if sub in ("rm","remove","del","delete") else "show")
            self.dispatch(action,a[1:])
        elif cmd in ("add","indicator"):
            if sub in ("volume","order") and len(a)>1 and a[1].lower()==("profile" if sub=="volume" else "book"):
                self.dispatch(a[1].lower(),a[2:])
            elif sub in ("ticker","t","indicator","i","book","profile","vp","poc","volumeprofile","orderbook"):
                action = {"vp":"profile","volumeprofile":"profile","orderbook":"book"}.get(sub,ALIASES.get(sub,sub))
                self.dispatch(action,a[1:])
            elif sub in LEVELS or sub=="level":
                topic = "add "+LEVELS.get(sub,sub)
                if len(a)<(3 if sub=="level" else 2):
                    hint = "Try 'add level floor 95'." if sub=="level" else f"Try '{topic} 95'."
                    raise Problem(f"Missing price for '{topic}'",hint,index=len(a),topic=topic)
                if len(a)>3:
                    raise Problem(f"Unexpected argument '{a[3]}'","Use one price and one name.",index=3,topic=topic)
                if sub=="level":
                    key,value = a[1],a[2]
                else:
                    key,value = a[2] if len(a)>2 else LEVELS[sub],a[1]
                try:
                    price = float(value)
                    if not math.isfinite(price) or price<=0:
                        raise ValueError
                except ValueError:
                    raise Problem(f"Expected a positive price, got '{value}'","Enter a number such as 12.56 without a currency sign.",value,topic=topic) from None
                lab.level(key,price)
                console.label(key,value)
            else:
                alias = None
                if len(a)>=3 and a[-2].lower()=="as":
                    alias = a[-1]
                    a = a[:-2]
                fields = lab.add(a[0],*a[1:],alias=alias)
                console.label("Added",", ".join(fields),role="good")
                added = next(reversed(lab.market.studies.values()))
                if added.slug in ("fitp","formation"):
                    options = added.options
                    required = options["window"]+options["skip"]+1
                    if len(lab.frame)<required:
                        console.label("Warm-up",f"{required} bars needed, {len(lab.frame)} loaded. "
                                      "Load more history or use a shorter window.",role="warn")
                elif added.slug=="orb" and lab.frame[fields[0]].isna().all():
                    console.label("Warm-up","Load intraday data with enough bars on one date.",role="warn")
        elif cmd=="indicators":
            items = catalog(lab.custom)
            console.indicators(items,STUDY_NAMES," ".join(a).lower())
        elif cmd=="show":
            console.label("Studies",", ".join(lab.market.studies))
            if lab.market.bins:
                console.label("Profile",lab.market.placement,lab.market.bins,lab.market.profile_options)
            if lab.market.poc_options is not None:
                console.label("POC",lab.market.poc_options)
            console.label("Fields",", ".join(lab.frame))
            console.label("Levels",pairs(lab.market.levels))
        elif cmd=="clear":
            lab.market.studies.clear()
            lab.market.bins = 0
            lab.market.profile_options = {}
            lab.market.poc_options = None
            lab.market.update(lab.market.raw)
            lab.changed()
        elif cmd=="remove":
            if "--all" in a:
                if not any(item.slug==sub for item in lab.market.studies.values()):
                    raise Problem(f"No active indicators named '{sub}'","Use 'show' for active names or 'rm ema --all' for all EMA studies.",sub)
                for name,item in list(reversed(lab.market.studies.items())):
                    if item.slug==sub:
                        lab.remove(name)
            else:
                lab.remove(sub)
        elif cmd in ("print","returns"):
            d = lab.frame
            if cmd=="returns":
                r = d.close.pct_change()
                d = pd.DataFrame({"simple":r,"log":np.log1p(r)})
            console.frame(d.tail(positive(sub or (5 if cmd=="print" else 10))).to_string())
        elif cmd in ("book","profile","poc","quote","tape","sweep"):
            self.liquidity(cmd,a)
        elif cmd in STAT_COMMANDS:
            self.statistic(cmd,a)
        elif cmd=="stats":
            console.metrics(lab.stats(sub,weight=fraction(a[1],"weight",bare="fraction") if len(a)>1 else .5,lag=positive(a[2]) if len(a)>2 else 1),"Return statistics")
        elif cmd in COST_FIELDS or cmd in ("costs","margin"):
            lab.costs = settings(lab.costs,cmd,a)
            console.metrics(summary(lab.costs),"Costs and margin")
        elif cmd=="risk":
            if sub=="vol":
                target,vol = float(a[1]),fraction(a[2],"volatility",bare="fraction")
                if not (vol>0 and target>0):
                    raise ValueError("Use positive volatility and dollar target")
                console.label("Position value",fmt(target/vol))
            elif sub=="stress":
                qty,price,gap = float(a[1]),float(a[2]),fraction(a[3],"gap",bare="fraction")
                if not (qty>0 and price>0 and gap>=-1):
                    raise ValueError("Invalid stress inputs")
                value = qty*price
                console.label("Net gap P&L",fmt(value*gap-lab.costs.charge(value)-lab.costs.charge(value*(1+gap))))
            else:
                short = sub=="short"
                inputs = a[1:] if short else a
                if inputs[1].endswith("%"):
                    inputs[1] = str(float(inputs[0])*fraction(inputs[1],"risk budget"))
                console.metrics(sizing(*map(float,inputs),costs=lab.costs,short=short),"Position size")
        elif cmd in ("strategy","start","buy","sell","short","cover","end","cancel","strategies","signals"):
            self.rules(cmd,a)
        elif cmd=="paper":
            self.paper(a)
        elif cmd in ("backtest","bootstrap","blockboot","permutation","montecarlo","walk","report"):
            self.research(cmd,a)
        elif cmd in ("ascii","unicode","browser"):
            self.view = cmd
            if lab.symbol and cmd!="browser":
                print(terminal(chart(lab),cmd=="ascii",color=console.colors()))
        elif cmd in ("chart","output","oc","od"):
            if cmd=="output":
                sub = '--'+sub.lstrip('-')
                if sub not in ("--chart","--dataframe"):
                    raise ValueError("Use output --chart or output --dataframe")
                self.dispatch("oc" if sub=="--chart" else "od",a[1:])
            elif cmd=="od":
                print(lab.export_data(self.path(a[0])))
            elif sub=="--out" or sub.startswith("--out="):
                print(chart(lab).export(self.path(a[1] if sub=="--out" else a[0].split("=",1)[1])))
            elif sub in ("ascii","unicode") or (not a and self.view!="browser"):
                print(terminal(chart(lab),(sub or self.view)=="ascii",color=console.colors()))
            elif a or self.batch:
                print(chart(lab).export(self.path(a[0] if a else "chart.html")))
            else:
                self.live = self.live or LiveChart(lab.home)
                print(self.live.open(lab))
        else:
            raise ValueError(f"Unknown command {cmd}. Try help")

    def liquidity(self,cmd,a):
        lab,m = self.lab,self.lab.market
        if cmd in ("profile","poc"):
            try:
                result = lab.add(cmd,*a)
            except (ValueError,TypeError) as exc:
                token = next((arg for arg in a if arg.split("=")[0].lower() in str(exc).lower()),"")
                example = "vp 90 110 20 panel=vl" if cmd=="profile" else "pc 90 110 20"
                raise Problem(str(exc),f"Try '{example}' or omit the prices to use the full range.",
                              token,topic=cmd) from None
            if cmd=="poc":
                console.label("POC",fmt(result),"| panel 0 | chart only")
            else:
                meta = result.attrs
                console.label(meta["source"],m.placement, "|", meta["observations"],"observations",
                              "| POC "+fmt(meta["poc"]) if "poc" in meta else "")
                print(result.to_string())
            return
        elif cmd=="book":
            n = positive(a[-1]) if a and a[-1].isdigit() else 5
            args = a[:-1] if a and a[-1].isdigit() else a
            if args and args[0].lower()=="coinbase":
                if len(args)!=2 or args[1].upper()!=lab.symbol:
                    raise ValueError("Product must match active ticker")
                book = lab.book(n,only="coinbase")
            elif args and args[0].lower()=="at":
                if len(args)!=2:
                    raise ValueError("Use book at 2025-01-06T15:00:00Z [N]")
                book = lab.book(n,at=args[1])
            elif args and args[0].lower()!="auto":
                path = self.path(args[0])
                book = Book(pd.read_csv(path))
                book.source = path.name+" (file)"
                m.book,m.live_levels,m.live_provider = book,0,None
                lab.changed()
            elif not args and m.book is not None and not m.live_levels:
                book = m.book
            else:
                book = lab.book(n)
            console.metrics(book.summary(n),f"{book.source}  {book.time or ''}")
            for k,v in book.sides.items():
                console.label(k.upper(),v.head(n).to_string(),role="good" if k=="bid" else "warn")
            return
        elif cmd=="tape":
            if not a or a==["auto"]:
                lab.tape()
            elif a[0]=="at":
                lab.tape(at=a[1])
            else:
                m.tape = None if a[0]=="clear" else trades(self.path(a[0]))
                m.live_tape = False
                if m.tape is not None:
                    m.tape.attrs["source"] = self.path(a[0]).name
                lab.changed()
            if m.tape is not None:
                print(m.tape.attrs["source"],"| trades",len(m.tape),"| volume delta",fmt(m.tape.delta.sum()))
            return
        elif cmd=="quote":
            if a and (len(a)!=2 or a[0]!="at"):
                raise ValueError("Use quote or quote at TIMESTAMP")
            console.metrics(lab.quote(at=a[1] if a else None),"Quote")
        else:
            if not m.book:
                lab.book()
            console.metrics(m.book.sweep(a[0],float(a[1])),f"{m.book.source}  {m.book.time or ''}")
            return
        lab.changed()


    def rules(self,cmd,a):
        lab = self.lab
        if cmd in ("strategy","start"):
            if self.draft:
                raise ValueError("Use end or cancel first")
            if cmd=="start" and (len(a)!=2 or a[0]!="strategy"):
                raise ValueError("Use start strategy NAME")
            if not a[-1].isidentifier():
                raise ValueError("Choose a strategy identifier")
            self.rule_sources = {key:[] for key in ("buy","sell","short","cover")}
            self.draft = dict(name=a[-1],**{key:[] for key in self.rule_sources})
        elif cmd=="strategies":
            if not lab.rules:
                print("No saved strategies.")
            for name,rules in lab.rules.items():
                print(console.style(name))
                for side,conditions in rules.items():
                    for expr in conditions:
                        console.label("  "+side+" if",expr,role="good" if side=="buy" else "warn")
        elif cmd=="signals":
            console.frame(lab.signals(a[0]).tail(positive(a[1]) if len(a)>1 else 5).to_string())
        elif cmd=="cancel":
            self.draft = None
            self.rule_sources = {}
        elif not self.draft:
            raise Problem("No strategy is being written","Start with 'strategy trend'. For simulated orders use 'paper buy QTY' or 'paper sell QTY'.")
        elif cmd=="end":
            if a and a[-1] not in ("strategy",self.draft["name"]):
                raise Problem(f"Expected strategy '{self.draft['name']}', got '{a[-1]}'","Use 'end' to finish the current strategy or 'cancel' to discard it.",a[-1])
            lab.strategy(**self.draft)
            console.label("Saved",self.draft["name"],role="good")
            self.draft = None
            self.rule_sources = {}
        else:
            if not a or a[0].lower()!="if":
                raise ValueError(f"Use {cmd} if EXPR, for example {cmd} if close > open")
            self.draft[cmd].append(" ".join(a[1:]))

    def paper(self,a):
        lab = self.lab
        sub = a[0].lower() if a else "status"
        if sub=="status":
            acct = lab.account()
            console.metrics(lab.paper_status(),"Paper account")
            for symbol,pos in acct["positions"].items():
                if pos["shares"]:
                    mark = pos.get("mark",lab.markets[symbol].raw.close.iloc[-1] if symbol in lab.markets else None)
                    print(symbol,"shares",pos["shares"],"basis",fmt(pos["basis"]),"mark",fmt(mark),"open P&L",
                          fmt(mark*pos["shares"]-pos["basis"]) if mark else "--")
        elif sub=="history":
            console.frame(pd.DataFrame(lab.account()["trades"]).tail(positive(a[1]) if len(a)>1 else 10).to_string(index=False))
        elif sub=="mark":
            console.metrics(lab.mark(),"Paper mark")
        elif sub in ("buy","sell","short","cover") and len(a) in (2,3):
            console.metrics(lab.trade(sub,positive(a[1]),float(a[2]) if len(a)>2 else None),"Paper fill")
        elif sub=="step":
            print(lab.step(a[1],positive(a[2]) if len(a)>2 else 1))
        elif sub=="reset" and len(a)==3 and a[2]=="confirm":
            lab.reset(float(a[1]))
            print("Paper account reset")
        else:
            raise Problem("Invalid paper order","Run 'h paper' to see the available actions.")

    def statistic(self,cmd,args):
        lab = self.lab
        a = list(args)
        title = " ".join([cmd,*a])
        window = None
        options = {}
        if cmd=="rolling":
            metric = a.pop(0).lower()
            window = positive(a.pop())
            series = lab.rolling(metric,*a,window=window)
            if series.isna().all():
                raise Problem(f"No defined {metric} windows","Check the window length, missing values and sample variance.")
            frame = series.to_frame()
            metrics = {"window":window,"count":series.count(),"latest":series.iloc[-1]}
            result = Report(title,metrics,[panel(metric,frame)],frame.rename_axis("index").reset_index())
            print(console.style(title))
            console.frame(frame.tail().to_string(na_rep="--"))
        elif cmd=="matrix":
            method = a.pop(0).lower()
            if len(a)>2 and a[-1].lstrip("+-").isdigit() and a[-1] not in lab.markets:
                window = positive(a.pop())
            frame = lab.matrix(*a,method=method,window=window)
            result = Report(title,{"series":len(a)},[panel(method,frame,"bar")],
                            frame.rename_axis("Series" if "Series" not in frame else "Series name").reset_index())
            print(console.style(title))
            console.frame(frame.to_string(float_format=fmt,na_rep="--"))
        else:
            if cmd=="quantile":
                p = a.pop(1)
                try:
                    q = float(p[:-1])/100 if p.endswith("%") else float(p)
                except ValueError:
                    q = np.nan
                if not 0<=q<=1:
                    raise Problem(f"Invalid quantile '{p}'","Use a fraction or percentage such as 0.95 or 95%.",p)
                options["q"] = q
            if cmd=="autocorr" and len(a)>1:
                options["lag"] = positive(a.pop(1))
            size = 2 if cmd in stats.PAIR or cmd=="regress" else 1
            if len(a)>size:
                window = positive(a.pop())
            if not a:
                a = ["returns"]
                title += " returns"
            data = stats._sample(lab._samples(a),window)
            if cmd=="describe":
                metrics = stats._describe(data[0])
            elif cmd=="regress":
                metrics = stats._regress(data)
            else:
                value = stats._calculate(cmd,data,**options)
                metrics = {cmd:value}
                if cmd!="count":
                    metrics["observations"] = len(data)
            console.metrics(metrics,title)
            data.columns = a if len(set(a))==len(a) else ["X","Y"]
            panels = [panel(str(k),data[[k]]) for k in data]
            if cmd=="describe":
                panels.append(panel("Distribution",data,"hist"))
            elif cmd=="regress":
                fitted = metrics["intercept"]+metrics["slope"]*data.iloc[:,1]
                panels = [panel("Observed and fitted",{"Observed":data.iloc[:,0],"Fitted":fitted}),
                          panel("Residuals",{"Residual":data.iloc[:,0]-fitted})]
            result = Report(title,metrics,panels,pd.DataFrame([metrics]))
        self.last,self.last_path = result,None

    def research(self,cmd,a):
        lab = self.lab
        if cmd=="report":
            if self.last is None:
                raise ValueError("Run a test first")
            if a:
                print(self.last.export(self.path(a[0])))
            else:
                if self.last_path is None:
                    folder = lab.home/"reports"
                    folder.mkdir(exist_ok=True)
                    self.last_path = self.last.export(folder/"statistics.html")
                print(self.last_path)
                if not self.batch:
                    webbrowser.open(self.last_path.as_uri())
            return
        if cmd=="montecarlo":
            log_inputs = a and a[0]=="log"
            if log_inputs:
                a = a[1:]
            mean,vol = (fraction(val,key,bare="fraction") for val,key in zip(a[:2],("mean","volatility")))
            options = {k:t(v) for (k,t),v in zip([("paths",int),("steps",int),("start",float),("seed",int)],a[2:])}
            result = monte_carlo(mean,vol,periods=lab.periods,log_inputs=log_inputs,**options)
        elif cmd=="bootstrap":
            result = lab.bootstrap(**dict(zip(("paths","steps","block","seed"),map(int,a))))
        elif cmd=="blockboot":
            method = "moving"
            if a and a[-1].lower() in ("moving","circular"):
                method = a[-1].lower()
                a = a[:-1]
            if len(a)>4 or (a and a[-1].isalpha()):
                raise Problem(f"Invalid block bootstrap argument '{a[-1]}'","Use 'moving' or 'circular' as the method, for example 'bl 5 1000 252 42 moving'.",a[-1])
            options = dict(zip(("block","paths","steps","seed"),map(int,a)))
            result = lab.block_bootstrap(method=method,**options)
        elif cmd=="permutation":
            result = lab.permutation(a[0],**{k:t(v) for (k,t),v in zip(
                [("runs",int),("seed",int),("cash",float),("qty",int)],a[1:])})
        elif cmd=="walk":
            result = lab.walk(a[2:],positive(a[0]),positive(a[1]))
        else:
            result = lab.backtest(a[0],float(a[1]) if len(a)>1 else 10000,positive(a[2]) if len(a)>2 else None)
        self.last = result
        folder = lab.home/"reports"
        folder.mkdir(exist_ok=True)
        self.last_path = result.export(folder/(cmd+".html"))
        if self.view=="browser":
            console.metrics(result.metrics,result.title)
        else:
            print(terminal(result,self.view=="ascii",color=console.colors()))
        console.label("Report",self.last_path)

    def interact(self):
        tty = sys.stdin.isatty() and sys.stdout.isatty()
        if tty:
            from prompt_toolkit import PromptSession, ANSI
            from prompt_toolkit.completion import WordCompleter
            from prompt_toolkit.history import FileHistory
            words = [*COMMANDS,*catalog(self.lab.custom),*LEVELS,"if","crossup","crossdown","lag","level"]
            prompt = PromptSession(history=FileHistory(str(self.lab.home/"history")),
                                   completer=WordCompleter(words,ignore_case=True),complete_while_typing=False)
            if self.startup_check:
                self.startup_check.redraw = prompt.app.invalidate
            from . import __version__
            print(console.style("\nQuantLab "+__version__,"title")+"  "+console.style(data.config(self.lab.home)["provider"].upper(),"bold"))
            print("  m  demo    il  indicators    h  help    n  manual    q  exit\n")
        while not self.done:
            try:
                if tty:
                    tag = self.lab.symbol or ""
                    if self.draft:
                        tag += "  strategy "+self.draft["name"]
                    message = console.style(console.PROMPT,"title")
                    def right():
                        notice = self.startup_check.notice() if self.startup_check else ""
                        return "  ".join(filter(None,(notice,tag)))
                    line = prompt.prompt(ANSI(message),rprompt=right)
                else:
                    line = input()
                self.execute(line)
            except EOFError:
                break
            except KeyboardInterrupt:
                print("Interrupted")
            except Exception as e:
                from .diagnostics import report
                report(e,self.lab)


class StartupParser(argparse.ArgumentParser):
    def error(self,message):
        from .diagnostics import Diagnostic, report, unknown
        if message.startswith("unrecognized arguments:"):
            token = message.split(": ",1)[1].split()[0]
            issue = unknown("option",token,self._option_string_actions,"See 'quantlab --help'.")
        else:
            option = re.search(r"argument ([-\w/]+)",message)
            token = option[1].split("/")[-1] if option else ""
            issue = Problem(message,"Run 'quantlab --help' to see the startup options.",token)
        line = "quantlab "+token
        report(Diagnostic(("startup",1,line,0,line,"",[]),issue,"quantlab [FILE.ql1 | update] [-c COMMAND] [-b] [-e] [-s] [-H DIR]"))
        self.exit(2)


def main(argv=None):
    if hasattr(sys.stdout,"reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = StartupParser(prog="quantlab")
    parser.add_argument("file",nargs="?",metavar="FILE.ql1 | update",help="run a script or install the latest release")
    parser.add_argument("-c","--command",help="run commands after the script")
    parser.add_argument("-b","--batch",action="store_true",help="exit after running, do not launch viewers")
    parser.add_argument("-s","--setup",action="store_true",help="configure market data and exit")
    parser.add_argument("--updates",choices=("off","notify","auto","ask"),help="set the startup update policy and exit")
    parser.add_argument("--no-update",action="store_true",help="skip the startup check once")
    parser.add_argument("-H","--home",type=Path,help="use a different data directory")
    parser.add_argument("-e","--example",action="store_true",help="run the bundled offline lesson")
    args = parser.parse_args(argv)
    if args.updates and (args.file or args.command or args.example):
        parser.error("--updates cannot be combined with a script, --command or --example")
    if args.file=="update":
        if args.command or args.setup or args.example:
            parser.error("update cannot be combined with --command, --setup or --example")
        from .updater import update
        try:
            update()
            return 0
        except (Exception,KeyboardInterrupt) as exc:
            from .diagnostics import report
            report(exc,command="quantlab update")
            return 1
    app = None
    rc = 0
    try:
        app = Shell(Lab(args.home),args.batch)
        if args.setup:
            data.setup(app.lab.home)
        if args.updates:
            from .updater import configure
            configure(app.lab.home,args.updates)
        if args.setup or args.updates:
            return 0
        if (not (args.no_update or args.batch or args.example or args.file) and args.command is None
                and sys.stdin.isatty() and sys.stdout.isatty()):
            from .updater import StartupCheck
            app.startup_check = StartupCheck(app.lab.home)
            if app.startup_check.install():
                import subprocess
                return subprocess.call([sys.executable,"-I","-m","quantlab1","--no-update",
                                        "--home",str(app.lab.home)])
        if args.example:
            app.run(Path(__file__).with_name("lesson.ql1"))
        if args.file:
            app.run(Path(args.file))
        if args.command:
            app.execute(args.command)
    except (Exception,KeyboardInterrupt) as e:
        from .diagnostics import report
        if app is None:
            report(e,command="quantlab --home "+str(args.home or data.home()))
            return 1
        report(e,app.lab,"updates" if args.updates else "setup" if args.setup else "run "+str(args.file or "lesson.ql1"))
        rc = 1
    if not args.batch and not args.setup and not args.updates and not app.done:
        try:
            app.interact()
        except Exception as exc:
            from .diagnostics import report
            report(exc,app.lab,"quantlab")
            return 1
    return rc
