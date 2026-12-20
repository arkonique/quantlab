"""Shell diagnostics. Only imported after a command fails."""
from difflib import get_close_matches
import inspect
import math
import re
import shutil
import sys
from textwrap import wrap

from .arguments import Problem
from .commands import COMMANDS, GROUPS
from .console import colors, style
from .studies import catalog, ALIASES as STUDIES


def safe(value):
    text = str(value).expandtabs(4)
    text = re.sub(r"(?i)\b([\w-]*(?:api[_-]?key|secret|password|token)[\w-]*\s*[:=]\s*|bearer\s+).*",r"\1[hidden]",text)
    return "".join(c if c.isprintable() else " " for c in text)


def unknown(kind, word, options, hint, suffix=""):
    names = {k.lower():k for k in sorted(options)}
    matches = get_close_matches(word.lower()[:80],names,n=1,cutoff=.58)
    if matches:
        hint = f"Did you mean '{names[matches[0]]}{suffix}'?"
    return Problem(f"Unknown {kind} '{word}{suffix}'",hint,word+suffix)


def usage(topic):
    return next((entry.usage for rows in GROUPS.values() for entry in rows
                 if entry.command==topic or entry.command.startswith(topic+" ")),"")


class Diagnostic(ValueError):
    def __init__(self,location,problem,syntax):
        self.location, self.problem, self.syntax = location,problem,syntax
        super().__init__(self.render(False))

    def render(self,color):
        source,number,line,start,part,cmd,args = self.location
        issue = self.problem
        text = safe(line)
        before = len(safe(line[:start]))
        snippet = safe(part)
        # Translate arguments expanded from shortcuts back to their original spans.
        words = list(re.finditer(r"""(?:[^\s"']+|"[^"]*"|'[^']*')+""",snippet))
        offset,length = 0,len(snippet)
        if issue.index is not None and words:
            pos = len(words)-len(args)+issue.index
            if pos>=len(words):
                offset,length = len(snippet),1
            elif pos>=0:
                offset,length = words[pos].start(),len(words[pos][0])
        elif issue.token:
            token = safe(issue.token)
            match = re.search(r"(?<!\w)"+re.escape(token)+r"(?!\w)",snippet,re.I)
            at = match.start() if match else snippet.lower().find(token.lower())
            if at>=0:
                offset,length = at,len(token)
        col = min(before+offset,len(text))
        gutter = str(number)
        space = " "*len(gutter)
        width = max(32,min(112,shutil.get_terminal_size().columns-8-len(gutter)))
        left = max(0,col-width//2) if len(text)>width else 0
        shown = text[left:left+width]
        if left:
            shown = "..."+shown[3:]
        if left+width<len(text):
            shown = shown[:-3]+"..."
        caret = " "*(col-left)+"^"*max(1,min(length,width-col+left))
        def paint(text,role):
            return style(text,role,color)
        msg = wrap(safe(issue),width-5) or ["Command failed"]
        rows = [paint("error","bad")+"  "+paint(msg[0],"bold")]
        rows.extend("       "+s for s in msg[1:])
        rows += [paint(f"{space} --> {safe(source)}:{number}:{col+1}","label"),
                 paint(gutter+" | ","label")+shown,
                 paint(space+" | ","label")+paint(caret,"bad")]
        for name,value in (("help",issue.hint),("usage",self.syntax)):
            if value:
                chunks = wrap(safe(value),width-4,break_on_hyphens=False)
                if chunks:
                    rows.append(paint(name.ljust(7),"good" if name=="help" else "label")+chunks[0])
                    rows.extend("       "+s for s in chunks[1:])
        return "\n".join(rows)


def explain(exc,lab,cmd,a,part):
    if isinstance(exc,Problem):
        return exc
    msg = str(exc)
    sub = a[0] if a else ""
    market = lab.markets.get(lab.symbol) if lab else None
    if isinstance(exc,FileNotFoundError):
        return Problem(f"File or folder not found: {exc.filename}",'Relative paths in scripts start in the script folder.',a[-1] if a else "")
    if isinstance(exc,PermissionError):
        return Problem(f"Access denied: {exc.filename}", "Close the file if another program has it open, or choose a different folder.")
    if isinstance(exc,UnicodeDecodeError):
        return Problem("Cannot read the file as text","Save the file as UTF-8 and try again.")
    if isinstance(exc,SyntaxError):
        if exc.filename and exc.filename.endswith(".py"):
            return Problem(f"{exc.filename}, line {exc.lineno}: {exc.msg}","Correct the Python syntax in the custom indicator.")
        bad = (exc.text or "").strip()
        token = bad[exc.offset-1:exc.offset] if exc.offset and exc.offset>0 else ""
        return Problem(f"Invalid expression: {exc.msg}", "Check parentheses and both sides of the comparison. Use 'and' or 'or' to join conditions.",token or bad)
    if isinstance(exc,AttributeError) and cmd in ("book","tape"):
        return Problem(f"Invalid {cmd} file","Use CSV columns side, price and size. Side should be "+("bid or ask." if cmd=="book" else "buy or sell."),sub)
    if msg.startswith("Unknown loaded symbol "):
        return Problem(msg,"Load both symbols first. Use 'list' for loaded symbols.")
    if cmd in ("rolling","matrix","regress","describe","stats","corr","cov","spearman","r2","beta") and (
            "observations" in msg or "matching finite" in msg or "constant data" in msg):
        return Problem(msg,"Check overlapping dates, indicator warm-up and the requested window.")
    if msg.startswith("Unknown command "):
        word = part.split()[0]
        return unknown("command",word,[k for k in COMMANDS if len(k)>2],"Use 'h' to list commands.")
    if msg.startswith("Unknown indicator category "):
        groups = {g for g,_ in catalog(lab.custom).values()}
        return unknown("indicator or category"," ".join(a),groups | set(catalog(lab.custom)),
                       "Use il groups for categories or il for all indicators.")
    if msg.startswith("Unknown indicator "):
        key = msg.split()[2].rstrip(".")
        suffix = re.match(re.escape(key)+r"(\d*)",sub,re.I)
        return unknown("indicator",key,[*catalog(lab.custom),*STUDIES],"Use 'il' for the indicator table.",suffix[1] if suffix else "")
    if msg.startswith("Unknown field "):
        field = msg.split()[2].rstrip(".")
        options = list(lab.variables)
        if market:
            options += [*market.frame,*market.levels,*market.aliases]
        base = re.sub(r"\d+$","",field)
        if base in catalog(lab.custom) or base in STUDIES:
            return Problem(f"'{field}' is not on the active chart",f"Run 'add {field}'. Check columns with 'show'.",field)
        return unknown("field",field,options,"Use 'show' for columns and levels, or 'vars' for variables.")
    if msg.startswith("Define strategy "):
        return unknown("strategy",msg.split()[2],lab.rules,"List strategies with 'sr'.")
    if msg=="Unknown ticker" or (isinstance(exc,KeyError) and cmd=="stats"):
        return unknown("loaded symbol",sub,lab.markets,"List symbols with 'l' or load prices with 't SYMBOL'.")
    if isinstance(exc,KeyError):
        name = str(exc.args[0])
        if cmd in ("vars","undef") or "$"+name in part:
            return unknown("variable",name,lab.variables,"Use 'v' to list variables or 'd fast = 5' to define one.")
        if cmd in ("book","tape"):
            return Problem(f"Missing data in {cmd} file: {name}","Check the column names. The CSV needs side, price and size.",sub)
        return Problem(f"Missing field '{name}'","Check column names with 'show' and the indicator parameters with 'h NAME'.",name)
    if msg.startswith("Start with demo"):
        return Problem("No symbol is selected","Load sample prices with 'm', request 't AAPL', or use 'load LAB prices.csv' first.")
    if msg=="Use a provider ticker or file to refresh":
        return Problem(f"{lab.symbol} has no data source to refresh","Use 't SYMBOL' or 'load SYMBOL FILE' before 'refresh' or 'watch'.")
    if msg=="No such study or level" and market:
        return unknown("study or level",sub,[*market.studies,*market.levels],"List studies and levels with 'show'.")
    if "already exists" in msg:
        return Problem(msg,"Use 'show' to check the existing name, or give the new study a different name with 'as NAME'.",sub)
    if msg.startswith(("No bars for ","No book for ","No quote for ","No tape for ")):
        headline,_,detail = msg.partition(". ")
        return Problem(headline,detail or "Run 'sources' to check the provider order.",sub)
    if msg=="Run a test first":
        return Problem("There is no result to export yet","Run a test such as 'mc 8% 20%', then 'rp result.html'.")
    if msg.startswith("Add a ") and msg.endswith(" rule"):
        side = msg.split()[2]
        return Problem(f"Strategy has no {side} condition",f"Add '{side} if close {'>' if side=='buy' else '<'} open' or your own condition, then type 'end'.")
    if isinstance(exc,ImportError):
        return Problem(f"Missing dependency: {exc.name or msg}","Install the package in the QuantLab environment, or choose a supported format such as CSV.")
    if msg.startswith(("invalid literal for int","could not convert string to float")):
        bad = msg.split(": ",1)[-1].strip("'\"")
        kind = "a whole number" if "for int" in msg else "a number"
        return Problem(f"Expected {kind}, got '{bad}'","Use digits without currency symbols or thousands separators. Add % only to rates.",bad)
    if cmd=="risk" and msg.startswith("Long plan requires"):
        cash,budget,entry,stop,target = map(float,a)
        if cash<=0 or budget<=0:
            return Problem("Cash and risk budget must both be positive","Use amounts in the same currency, for example 'ri 3000 30 56 52 64'.",index=0 if cash<=0 else 1)
        if not 0<stop<entry:
            return Problem(f"Stop {stop:g} must be positive and below entry {entry:g}","For a long position use STOP < ENTRY < TARGET.",index=3)
        return Problem(f"Target {target:g} must be above entry {entry:g}","Use a higher target or check the order of the prices.",index=4)
    if cmd=="paper" and msg.startswith(("Cannot sell","Cannot cover","Insufficient paper cash")):
        return Problem(msg,"Check the account with 'pp' before changing the quantity.",index=1,topic="paper "+sub)
    if msg.startswith("Block length must"):
        idx = 0 if cmd=="blockboot" else 2
        return Problem(msg+".", "The block cannot exceed the number of returns or the requested path length.",index=idx)
    if msg.startswith("Use finite annual drift"):
        log = sub=="log"
        return Problem("The mean must be finite and volatility cannot be negative.",
                       "Use 'mc log 0.1% 2%' for per-bar log returns." if log else "Use 'mc 8% 20%' for 8% drift and 20% volatility.",
                       index=int(log)+(0 if not math.isfinite(float(a[int(log)].rstrip("%"))) else 1),topic="montecarlo log" if log else cmd)
    if msg.startswith("Use 2..100000 paths"):
        offset = 2+int(sub=="log") if cmd=="montecarlo" else int(cmd=="blockboot")
        return Problem("Simulation size is out of range", "Use 2 to 100000 paths and 1 to 10000 steps. Their product cannot exceed 5 million. Try 1000 paths and 252 steps.",index=offset)
    if msg.startswith("Use 1..500 bins"):
        return Problem("The volume profile needs 1 to 500 bins.","Try 'vp 24'.",a[-1],topic="profile")
    if msg.startswith("Use an interval"):
        bad = re.split(r"[:\s]"," ".join(a))
        return Problem(msg,"For 250 daily bars, try 't AAPL:1d:250'.",bad[-1] if len(bad)==4 else bad[1] if len(bad)>1 else "")
    if msg.startswith("Use .html") or msg.startswith("Expected CSV"):
        return Problem(f"Cannot export '{a[-1]}'",msg+".",a[-1])
    if cmd in ("add","indicator") and sub:
        study = re.split(r"[\d:,]",sub)[0].lower()
        catalog_entry = catalog(lab.custom).get(STUDIES.get(study,study))
        if catalog_entry and catalog_entry[0]!="custom":
            parameters = inspect.signature(catalog_entry[1]).parameters
            bad = re.search(r"unexpected keyword argument '([^']+)'",msg)
            if bad:
                return unknown(f"parameter for {study}",bad[1],parameters,f"Type 'h {study}' to see all parameters.")
            if "window" in parameters:
                window = re.search(r"^[A-Za-z_]+(?::|,)?(-?\d+)",sub)
                raw = window[1] if window else (a[1] if len(a)>1 else "")
                if re.fullmatch(r"(?:window=)?-?\d+",raw) and int(raw.split("=")[-1])<1:
                    return Problem(f"Invalid {study} window '{raw}'","Use a positive lookback, for example 'a "+study+" 20'.",raw)
        if isinstance(exc,IndexError):
            return Problem("Missing indicator argument",f"Check the parameters with 'h {study}'.",index=len(a))
        return Problem(msg,f"Check the parameters with 'h {study}' or use 'il' to find another indicator.",sub)
    if cmd=="walk" and market and msg.startswith("Need candidates"):
        return Problem(f"Training and testing need {a[0]} + {a[1]} bars. You have {len(market.raw)}.",
                       "Use at least two bars per window. Shorten the windows or load more history.")
    if cmd in ("buy","sell","short","cover","define") and "comparison" in msg:
        return Problem(msg,"Use a condition that compares two values on each bar, for example 'close > open'.")
    if isinstance(exc,IndexError):
        return Problem("Missing argument or insufficient data","Check the required arguments and the number of loaded bars.",index=len(a))
    if isinstance(exc,KeyboardInterrupt):
        return Problem("Interrupted","")
    topic = cmd+" "+sub if usage(cmd+" "+sub) else cmd
    hint = f"See 'h {topic}'." if usage(topic) else "See 'h'."
    return Problem(msg or type(exc).__name__,hint,topic=topic)


def diagnose(exc,lab,location):
    *_,part,cmd,args = location
    try:
        problem = explain(exc,lab,cmd,args,part)
    except Exception:
        # A broken custom study or an unreadable directory must not hide the first failure.
        problem = Problem(str(exc) or type(exc).__name__,"Check the command with 'h' and try again.")
    topic = problem.topic or cmd
    if args and not problem.topic and usage(cmd+" "+args[0]):
        topic += " "+args[0]
    syntax = usage(topic)
    if problem.index==len(args) and "required argument" in str(problem) and syntax:
        fields = syntax.split()[len(args)+1:]
        missing = [name for name in fields if name.isupper() and "[" not in name and "]" not in name]
        if missing:
            problem.args = (f"Missing {', '.join(missing)} for '{topic}'",)
    if cmd in ("buy","sell","short","cover") and getattr(exc,"rule_location",None):
        problem.hint += " Use 'cancel' to discard the draft."
    return Diagnostic(location,problem,syntax)


def report(exc,lab=None,command=""):
    if isinstance(exc,KeyboardInterrupt):
        print("Interrupted",file=sys.stderr)
        return
    if not isinstance(exc,Diagnostic):
        exc = diagnose(exc,lab,("startup",1,command,0,command,"",[]))
    sys.stdout.flush()
    print(exc.render(True) if colors(sys.stderr) else str(exc),file=sys.stderr)
