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

from . import data
from core.indicators._engine import engine
from .commands import ALIASES, COMMANDS, reference
from .depth import Book, profile, trades
from .display import LiveChart, chart, fmt, terminal
from .lab import Lab
from .routing import CAPABILITIES
from .research import Costs, monte_carlo, sizing
from .studies import ALIASES as STUDY_NAMES, catalog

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
            part = line[start:i].strip()
            match = re.fullmatch(r"(?:define|let)\s+(\w+)\s*=\s*(.+)",part,re.I)
            if match:
                yield ["define",*match.groups()]
            elif part:
                lexer = shlex.shlex(part,posix=True)
                lexer.whitespace_split = True
                lexer.escape = ""
                yield list(lexer)
            if ch=="#":
                return
            start = i+1
    if quote:
        raise ValueError("Unclosed quote")


def pairs(mapping):
    return "  |  ".join(f"{key} {fmt(value)}" for key,value in mapping.items())


def positive(value):
    n = int(value)
    if n<1:
        raise ValueError("Use a positive number")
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

    def path(self,name):
        base = self.files[-1].parent if self.files else Path.cwd()
        return base / Path(name).expanduser()

    def redraw(self,lab):
        if self.live:
            self.live.update(lab)
        if self.view!="browser":
            print(terminal(chart(lab),self.view=="ascii"))

    def run(self,path):
        path = path.resolve()
        if path in self.files or len(self.files)>20:
            raise ValueError("Recursive script")
        self.files.append(path)
        before = self.draft
        try:
            self.execute(path.read_text(encoding="utf-8-sig"),source=path.name)
            if not self.done and self.draft is not None and before is None:
                raise ValueError(f"{path.name} | Missing end strategy")
        finally:
            self.files.pop()

    def execute(self,text,*,source=None):
        """Run one prompt submission, including bracketed pastes, in order."""
        batch = text.splitlines()
        for number,line in enumerate(batch,1):
            if self.done:
                break
            try:
                self._execute_line(line)
            except Exception as e:
                if source is None and len(batch)==1:
                    raise
                raise ValueError(f"{source or 'input'}:{number} | {e}") from e

    def _execute_line(self,line):
        for words in lines(line):
            if self.done:
                break
            cmd = words[0].lower()
            args = words[1:]
            if re.fullmatch(r"p[0-9]+",cmd):
                args.insert(0,cmd[1:])
                cmd = "print"
            if cmd not in COMMANDS and words[0].startswith("t") and len(cmd)>1:
                args.insert(0,words[0][1:])
                cmd = "ticker"
            cmd = ALIASES.get(cmd,cmd)
            try:
                if cmd not in ("define","vars","undef"):
                    args = [re.sub(r"\$([A-Za-z_]\w*)",self.substitute,arg) for arg in args]
                self.dispatch(cmd,args)
            except (IndexError,TypeError) as e:
                raise ValueError(f"Check arguments to {cmd}. {e}\n{reference(cmd)}") from e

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
            if len(spec)>=3 and re.match(r"\d{4}-",spec[1]):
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
        if cmd in {"backtest","bootstrap","permutation","costs","risk","walk"}:
            bounds = {"backtest":(1,3),"bootstrap":(0,4),"permutation":(1,5),
                      "costs":(0,4),"risk":(3,5),"walk":(3,100)}
            lo,hi = bounds[cmd]
            if not lo<=len(a)<=hi or (cmd=="costs" and len(a) in (1,2)):
                raise ValueError(reference(cmd))
        if cmd=="exit":
            self.done = True
        elif cmd=="help":
            topic = STUDY_NAMES.get(sub,sub)
            if topic in catalog(lab.custom):
                group,factory = catalog(lab.custom)[topic]
                print(group,topic,factory if group=="custom" else inspect.signature(factory))
            else:
                print(reference(sub) or "No help found. Type help for all commands.")
        elif cmd=="define":
            if len(a)!=2:
                raise ValueError("Use define NAME = VALUE")
            lab.define(a[0],a[1])
            self.dispatch("vars",[a[0]])
        elif cmd=="vars":
            for name in ([sub] if sub else lab.variables):
                v = lab.value(name)
                kind = "vector" if isinstance(v,np.ndarray) else type(v).__name__
                print(name,"("+kind+")",v.tail().to_string() if isinstance(v,pd.Series) else repr(v))
        elif cmd=="undef":
            del lab.variables[sub]
        elif cmd=="manual":
            print(MANUAL)
            if not self.batch:
                webbrowser.open(MANUAL.as_uri())
        elif cmd=="setup":
            data.setup(lab.home)
        elif cmd=="paths":
            print(lab.home,lab.custom,lab.home/"reports",MANUAL,sep="\n")
            print("Calculation engine",engine())
        elif cmd=="run":
            self.run(self.path(a[0]))
        elif cmd in ("demo","ticker","load","use","refresh"):
            if cmd=="demo":
                lab.load("DEMO",data.demo(*map(int,a)),"Synthetic")
            elif cmd=="ticker":
                self.ticker(a)
            elif cmd=="load":
                lab.file(a[0],self.path(a[1]))
            elif cmd=="use":
                lab.use(sub)
            else:
                lab.refresh()
            print(lab.symbol,lab.market.source,len(lab.frame),"bars |",lab.frame.index[-1],
                  "| close",fmt(lab.frame.close.iloc[-1]))
        elif cmd in ("sources","request"):
            order = lab.sources()
            print("Search order"," > ".join(order) or "offline")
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
            for k,v in lab.markets.items():
                print("*" if k==lab.symbol else " ",k,len(v.raw),v.source)
        elif cmd=="periods":
            lab.periods = positive(sub)
            print(lab.periods,"bars/year")
        elif cmd=="watch":
            seconds = float(sub or 30)
            if not math.isfinite(seconds) or seconds<1 or self.batch:
                raise ValueError("Interactive watch requires at least one second")
            print("Polling. Ctrl+C stops.")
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
            elif sub in ("ticker","t","indicator","i","book","profile","vp","volumeprofile","orderbook"):
                action = {"vp":"profile","volumeprofile":"profile","orderbook":"book"}.get(sub,ALIASES.get(sub,sub))
                self.dispatch(action,a[1:])
            elif sub in LEVELS or sub=="level":
                if sub=="level":
                    key,value = a[1],a[2]
                else:
                    key,value = a[2] if len(a)>2 else LEVELS[sub],a[1]
                lab.level(key,float(value))
                print(key,value)
            else:
                alias = None
                if len(a)>=3 and a[-2].lower()=="as":
                    alias = a[-1]
                    a = a[:-2]
                print("Added",", ".join(lab.add(a[0],*a[1:],alias=alias)))
        elif cmd=="indicators":
            items = catalog(lab.custom)
            for category in sorted({v[0] for v in items.values()}):
                if not sub or category==sub:
                    print(f"{category:>14}  "," ".join(sorted(k for k,v in items.items() if v[0]==category)))
            print("Aliases",pairs(STUDY_NAMES))
        elif cmd=="show":
            print("Studies",", ".join(lab.market.studies))
            print("Fields",", ".join(lab.frame))
            print("Levels",pairs(lab.market.levels))
        elif cmd=="clear":
            lab.market.studies.clear()
            lab.market.update(lab.market.raw)
            lab.changed()
        elif cmd=="remove":
            if "--all" in a:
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
            print(d.tail(positive(sub or (5 if cmd=="print" else 10))).to_string())
        elif cmd in ("book","profile","quote","tape","sweep"):
            self.liquidity(cmd,a)
        elif cmd=="stats":
            print(pairs(lab.stats(sub,weight=float(a[1]) if len(a)>1 else .5,lag=positive(a[2]) if len(a)>2 else 1)))
        elif cmd=="costs":
            if a:
                lab.costs = Costs(*map(float,a))
            print(lab.costs)
        elif cmd=="risk":
            if sub=="vol":
                target,vol = map(float,a[1:])
                if not (vol>0 and target>0):
                    raise ValueError("Use positive volatility and dollar target")
                print("Position value",fmt(target/vol))
            elif sub=="stress":
                qty,price,gap = map(float,a[1:])
                if not (qty>0 and price>0 and gap>=-1):
                    raise ValueError("Invalid stress inputs")
                value = qty*price
                print("Net gap P&L",fmt(value*gap-lab.costs.charge(value)-lab.costs.charge(value*(1+gap))))
            else:
                print(pairs(sizing(*map(float,a),costs=lab.costs)))
        elif cmd in ("strategy","start","buy","sell","end","cancel","strategies","signals"):
            self.rules(cmd,a)
        elif cmd=="paper":
            self.paper(a)
        elif cmd in ("backtest","bootstrap","blockboot","permutation","montecarlo","walk","report"):
            self.research(cmd,a)
        elif cmd in ("ascii","unicode","browser"):
            self.view = cmd
            if lab.symbol and cmd!="browser":
                print(terminal(chart(lab),cmd=="ascii"))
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
                print(terminal(chart(lab),(sub or self.view)=="ascii"))
            elif a or self.batch:
                print(chart(lab).export(self.path(a[0] if a else "chart.html")))
            else:
                self.live = self.live or LiveChart(lab.home)
                print(self.live.open(lab))
        else:
            raise ValueError(f"Unknown command {cmd}. Try help")

    def liquidity(self,cmd,a):
        lab,m = self.lab,self.lab.market
        if cmd=="profile":
            bins = positive(a[0]) if a else 24
            vp = profile(m.raw,bins,m.tape)
            m.bins = bins
            print("Tape" if m.tape is not None else "Bar estimate","| POC bin",fmt(vp.idxmax()))
            print(vp.to_string())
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
            print(book.source,book.time or "", "|",pairs(book.summary(n)))
            for k,v in book.sides.items():
                print(k,v.head(n).to_string())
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
            print(pairs(lab.quote(at=a[1] if a else None)))
        else:
            if not m.book:
                lab.book()
            print(m.book.source,m.book.time or "",pairs(m.book.sweep(a[0],float(a[1]))))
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
            self.draft = dict(name=a[-1],buy=[],sell=[])
        elif cmd=="strategies":
            for name,rules in lab.rules.items():
                print(name,rules)
        elif cmd=="signals":
            print(lab.signals(a[0]).tail(positive(a[1]) if len(a)>1 else 5).to_string())
        elif cmd=="cancel":
            self.draft = None
        elif not self.draft:
            raise ValueError("Use strategy NAME first")
        elif cmd=="end":
            if a and a[-1] not in ("strategy",self.draft["name"]):
                raise ValueError("Strategy name mismatch")
            lab.strategy(**self.draft)
            print("Saved",self.draft["name"])
            self.draft = None
        else:
            if a[0].lower()!="if":
                raise ValueError("Use buy if EXPR or sell if EXPR")
            self.draft[cmd].append(" ".join(a[1:]))

    def paper(self,a):
        lab = self.lab
        sub = a[0] if a else "status"
        if sub=="status":
            acct = lab.account()
            print("Paper cash",fmt(acct["cash"]))
            for symbol,pos in acct["positions"].items():
                if pos["shares"]:
                    mark = lab.markets[symbol].raw.close.iloc[-1] if symbol in lab.markets else None
                    print(symbol,pairs(pos),"last",fmt(mark),"open P&L",
                          fmt(mark*pos["shares"]-pos["basis"]) if mark else "--")
        elif sub=="history":
            print(pd.DataFrame(lab.account()["trades"]).tail(positive(a[1]) if len(a)>1 else 10).to_string(index=False))
        elif sub in ("buy","sell") and len(a) in (2,3):
            print(pairs(lab.trade(sub,positive(a[1]),float(a[2]) if len(a)>2 else None)))
        elif sub=="step":
            print(lab.step(a[1],positive(a[2]) if len(a)>2 else 1))
        elif sub=="reset" and len(a)==3 and a[2]=="confirm":
            lab.reset(float(a[1]))
            print("Paper account reset")
        else:
            raise ValueError(reference("paper"))

    def research(self,cmd,a):
        lab = self.lab
        if cmd=="report":
            if self.last is None:
                raise ValueError("Run a test first")
            if a:
                print(self.last.export(self.path(a[0])))
            else:
                print(self.last_path)
                if not self.batch:
                    webbrowser.open(self.last_path.as_uri())
            return
        if cmd=="montecarlo":
            log_inputs = a and a[0]=="log"
            if log_inputs:
                a = a[1:]
            if not 2<=len(a)<=6:
                raise ValueError(reference("montecarlo"))
            mean,vol = map(float,a[:2])
            options = {k:t(v) for (k,t),v in zip([("paths",int),("steps",int),("start",float),("seed",int)],a[2:])}
            result = monte_carlo(mean,vol,periods=lab.periods,log_inputs=log_inputs,**options)
        elif cmd=="bootstrap":
            result = lab.bootstrap(**dict(zip(("paths","steps","block","seed"),map(int,a))))
        elif cmd=="blockboot":
            method = "moving"
            if a and a[-1].lower() in ("moving","circular"):
                method = a[-1].lower()
                a = a[:-1]
            if len(a)>4:
                raise ValueError(reference("blockboot"))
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
        print(pairs(result.metrics) if self.view=="browser" else terminal(result,self.view=="ascii"))
        print(self.last_path)

    def interact(self):
        tty = sys.stdin.isatty() and sys.stdout.isatty()
        if tty:
            from prompt_toolkit import PromptSession, HTML
            from prompt_toolkit.completion import WordCompleter
            from prompt_toolkit.history import FileHistory
            words = [*COMMANDS,*catalog(self.lab.custom),*LEVELS,"if","crossup","crossdown","lag","level"]
            prompt = PromptSession(history=FileHistory(str(self.lab.home/"history")),
                                   completer=WordCompleter(words,ignore_case=True),complete_while_typing=False)
            print("\n  QUANTLAB   /   01     "+data.config(self.lab.home)["provider"].upper())
            print("  demo   |   tAAPL   |   help   |   Paste lines + Enter   |   Tab completes   |   q exits\n")
        while not self.done:
            try:
                if tty:
                    tag = self.lab.symbol or "ready"
                    if self.draft:
                        tag += " / "+self.draft["name"]
                    line = prompt.prompt(HTML(f'<b><ansicyan>  QL1</ansicyan></b>  {tag} <ansigreen>&gt;</ansigreen> '))
                else:
                    line = input()
                self.execute(line)
            except EOFError:
                break
            except KeyboardInterrupt:
                print("Interrupted")
            except Exception as e:
                print("  !",e,file=sys.stderr)


def main(argv=None):
    if hasattr(sys.stdout,"reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="quantlab")
    parser.add_argument("file",nargs="?")
    parser.add_argument("-c","--command")
    parser.add_argument("--batch",action="store_true",help="exit after running, do not launch viewers")
    parser.add_argument("--setup",action="store_true",help="configure market data and exit")
    parser.add_argument("--home",type=Path,help="override QuantLab 1 user state root")
    parser.add_argument("--example",action="store_true",help="run the bundled offline lesson")
    args = parser.parse_args(argv)
    app = Shell(Lab(args.home),args.batch)
    rc = 0
    try:
        if args.setup:
            data.setup(app.lab.home)
            return 0
        if args.example:
            app.run(Path(__file__).with_name("lesson.ql1"))
        if args.file:
            app.run(Path(args.file))
        if args.command:
            app.execute(args.command)
    except (Exception,KeyboardInterrupt) as e:
        print("  !",e,file=sys.stderr)
        rc = 1
    if not args.batch and not args.setup and not app.done:
        app.interact()
    return rc
