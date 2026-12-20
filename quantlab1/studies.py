"""Indicator catalog, custom scripts and a small, non-evaluating rule grammar."""
import ast
from functools import lru_cache
import inspect
import operator
from pathlib import Path
import re
import runpy

import numpy as np
import pandas as pd

from core.indicators import discover_all
from core.indicators.base import Indicator, true_range
from core.indicators.trend.rma import RMA

discover_all()

TEMPLATE = """# Copy to myline.py, edit and run 'add myline 15' in QuantLab.
# Define compute on df.open, df.high, df.low, df.close, df.volume or earlier studies.
# Return a numeric Series or DataFrame indexed exactly like df. Keep warm-up NaNs.
PANEL = 0

def compute(df, window=15):
    return df.close.rolling(window).median()
"""


def atr(df, window=14):
    tr = true_range(df.high, df.low, df.close)
    return RMA(window).compute(tr.to_frame("close"))


def momentum(df, window=10):
    return df["close"].pct_change(window)


def rv(df, window=20, periods=252):
    return df["close"].pct_change().rolling(window).std() * np.sqrt(periods)


def breakout(df, window=20):
    return df["high"].shift().rolling(window).max()


def zscore(df, window=20):
    roll = df["close"].rolling(window)
    return (df["close"]-roll.mean())/roll.std()


EXTRA = {
    "atr": ("volatility", atr, "Average True Range"),
    "momentum": ("momentum", momentum, "Simple lookback return"),
    "rv": ("volatility", rv, "Annualized rolling volatility"),
    "priorhigh": ("price", breakout, "Previous window high"),
    "zscore": ("statistics", zscore, "Rolling price z-score"),
}
for _category, _factory, _name in EXTRA.values():
    _factory.name = _name
ALIASES = {"vwap":"vwa", "bb":"bol", "bollinger":"bol", "mom":"momentum",
           "frog":"fitp", "fip":"fitp", "t3":"tillson", "sar":"psr", "stoch":"sto",
           "stochrsi":"srsi", "bbands":"bol", "william":"willr", "ad":"adl",
           "ultosc":"uo", "linearreg":"linreg", "tr":"trange", "cdldoji":"doji",
           "cdlhammer":"hammer", "cdlengulfing":"engulfing", "cdlharami":"harami"}
RESERVED = set("open high low close volume o h l c v and or not true false".split())


def catalog(folder=None):
    result = {k: (v.category, v) for k,v in Indicator._registry.items()}
    result.update({k: (group, factory) for k,(group,factory,_) in EXTRA.items()})
    if folder is None:
        return result
    for path in Path(folder).glob("*.py"):
        name = path.stem.lower()
        if (name.isidentifier() and not name.startswith("_")
                and name not in result and name not in ALIASES and name not in RESERVED):
            result[name] = ("custom", path)
    return result


def parse_value(s):
    if not isinstance(s,str):
        return s
    if s.lower() in ("true","false","none"):
        return {"true":True,"false":False,"none":None}[s.lower()]
    try:
        return ast.literal_eval(s)
    except (SyntaxError, ValueError):
        return s


class Study:
    def __init__(self, folder, spec, *args, **kwargs):
        bits = re.split(r"[:,]", spec.lower())
        name = bits.pop(0)
        items = catalog(folder)
        if name not in items and name not in ALIASES:
            match = re.fullmatch(r"([a-z_]+)(\d+)", name)
            if match:
                name, period = match.groups()
                bits.insert(0, period)
        self.slug = ALIASES.get(name,name)
        if self.slug not in items:
            raise ValueError(f"Unknown indicator {name}. Try il")
        category, factory = items[self.slug]
        params = []
        for token in [*bits, *args]:
            if isinstance(token, str) and "=" in token:
                k,v = token.split("=",1)
                kwargs[k] = parse_value(v)
            else:
                params.append(parse_value(token))
        if category == "custom":
            module = runpy.run_path(str(factory))
            if not callable(module.get("compute")):
                raise ValueError(f"{factory.name} must define a function named compute(df, ...)")
            factory = module["compute"]
            self.panel = int(module.get("PANEL",0))
        elif self.slug in EXTRA:
            self.panel = int(name != "priorhigh")
        else:
            obj = factory(*params, **kwargs)
            if getattr(obj,"displacement",0) < 0:
                raise ValueError("Negative displacement would use future data")
            self.panel = getattr(obj,"plot_row",0) or 0
            self.options = getattr(obj,"options",{})
            self.compute = obj.compute
            self.delay = getattr(obj,"right",0) if self.slug == "phl" else 0
        if category=="custom" or self.slug in EXTRA:
            self.compute = lambda df: factory(df.copy(), *params, **kwargs)
            self.delay = 0
        first = next(iter(inspect.signature(factory).parameters), "")
        value = params[0] if params else kwargs.get(first,kwargs.get("window"))
        self.name = name + (str(value) if isinstance(value,int) else "")

    def apply(self, df):
        raw = self.compute(df)
        if not isinstance(raw,(pd.Series,pd.DataFrame)) or not raw.index.equals(df.index):
            raise ValueError(f"{self.name} must return a Series or DataFrame aligned with input")
        out = raw.to_frame() if isinstance(raw,pd.Series) else raw.copy()
        if self.delay:
            out = out.shift(self.delay)
        out.columns = ([self.name] if len(out.columns)==1 else
                       [self.name+"_"+re.sub(r"\W+","_",str(c).lower()) for c in out])
        if not out.columns.is_unique:
            raise ValueError("Duplicate indicator column")
        out = out.astype(float)
        return out.replace([np.inf,-np.inf], np.nan) if np.isinf(out.to_numpy()).any() else out


OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv,
       ast.Gt:operator.gt, ast.Lt:operator.lt, ast.GtE:operator.ge, ast.LtE:operator.le,
       ast.Eq:operator.eq, ast.NotEq:operator.ne}


@lru_cache(maxsize=256)
def _parse(expr):
    expr = re.sub(r"(?<![<>=!])=(?!=)", "==", expr.lower())
    if len(expr)>1024:
        raise ValueError("Rule too long")
    return ast.parse(expr, mode="eval").body


SHORT_FIELDS = {k[0]:k for k in ("open","high","low","close","volume")}


def expression(expr, frame, levels, aliases=None, variables=None, stack=()):
    """Interpret only named series, constants, comparisons and arithmetic."""
    env = {**dict(true=True,false=False,null=None,none=None), **levels}
    def visit(node):
        if isinstance(node, ast.Name):
            if variables and node.id in variables:
                return variables.resolve(node.id,frame,levels,aliases,stack)
            if node.id in env:
                return env[node.id]
            if frame is not None:
                key = SHORT_FIELDS.get(node.id,node.id)
                if key not in frame and aliases:
                    key = aliases.get(key,key)
                if key in frame:
                    return frame[key]
            raise ValueError(f"Unknown field {node.id}. Use show to see names")
        if isinstance(node,ast.List):
            return vector([visit(v) for v in node.elts])
        if isinstance(node, ast.Constant) and type(node.value) in (int,float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op,ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a,b = visit(node.left),visit(node.right)
            if isinstance(a,(str,list,tuple,dict,set)) or isinstance(b,(str,list,tuple,dict,set)):
                raise ValueError("Arithmetic requires numeric inputs or vectors")
            return OPS[type(node.op)](a,b)
        if isinstance(node, ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in OPS:
            a,b = visit(node.left), visit(node.comparators[0])
            return OPS[type(node.ops[0])](a,b) & pd.notna(a) & pd.notna(b)
        if isinstance(node, ast.BoolOp):
            items = [visit(x) for x in node.values]
            fn = operator.and_ if isinstance(node.op,ast.And) else operator.or_
            out = items[0]
            for item in items[1:]:
                out = fn(out,item)
            return out
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            args = [visit(x) for x in node.args]
            if node.func.id in ("vec","vector"):
                return vector(args)
            if len(args)==1 and isinstance(args[0],np.ndarray) and node.func.id in ("mean","sum","std","min","max"):
                return getattr(np,node.func.id)(args[0]).item()
            if len(args) in (2,3) and isinstance(args[0],pd.Series):
                from .stats import ROLLING, rolling
                if node.func.id in ROLLING:
                    return rolling(node.func.id,*args[:-1],window=args[-1])
            if len(args)==2:
                a,b = args
                if node.func.id=="lag" and isinstance(a,(pd.Series,pd.DataFrame)) and isinstance(b,(int,float)) and float(b).is_integer() and 0<b<=100000:
                    return a.shift(int(b))
                if node.func.id in ("crossup","crossdown"):
                    diff = a-b if node.func.id=="crossup" else b-a
                    if isinstance(diff,(pd.Series,pd.DataFrame)):
                        return (diff>0) & (diff.shift()<=0)
        raise ValueError("Use comparisons, arithmetic, and/or, lag, crossup or crossdown")

    return visit(_parse(expr))


def vector(values):
    arr = np.asarray(values)
    if arr.ndim!=1 or arr.dtype.kind not in "biuf" or not np.isfinite(arr).all():
        raise ValueError("Use a finite one-dimensional numeric or boolean vector")
    return arr


class Formula(str):
    """A computed series is resolved again for each active or resampled data set."""


class Variables(dict):
    def resolve(self, name, frame, levels, aliases, stack=()):
        value = self[name]
        if isinstance(value,Formula):
            if name in stack or len(stack)>32:
                raise ValueError("Circular or excessively nested definition")
            return expression(value,frame,levels,aliases,self,stack+(name,))
        return value

    def define(self,name,text,frame,levels,aliases):
        name = name.lower()
        if (not name.isidentifier() or name in RESERVED or name in ("null","none") or
              name in levels or name in aliases or (frame is not None and name in frame)):
            raise ValueError("Choose an identifier distinct from fields and levels")
        text = text.strip()
        if len(text)>4096:
            raise ValueError("Value too long")
        try:
            value = ast.literal_eval(text)
        except (SyntaxError,ValueError):
            value = expression(text,frame,levels,aliases,self)
            if isinstance(value,pd.Series):
                trial = Variables(self)
                trial[name] = Formula(text)
                trial.resolve(name,frame,levels,aliases)
                self[name] = Formula(text)
                return value
        if isinstance(value,list) and value and all(type(v) in (int,float,bool) for v in value):
            value = vector(value)
        self[name] = value
        return value


def condition(expr, frame, levels, aliases=None, variables=None):
    result = expression(expr,frame,levels,aliases,variables)
    if isinstance(frame,dict) and isinstance(result,pd.DataFrame) and result.to_numpy().dtype == bool:
        return result
    if isinstance(result,np.ndarray) and len(result)==len(frame):
        result = pd.Series(result,index=frame)
    if not isinstance(result,pd.Series) or result.dtype != bool:
        raise ValueError("Expected a comparison involving a column")
    return result


def signals(rules, frame, levels, aliases, variables=None):
    result = {}
    for side in rules:
        if not rules.get(side):
            raise ValueError(f"Add a {side} rule")
        for index,expr in enumerate(rules[side]):
            try:
                item = condition(expr,frame,levels,aliases,variables)
                result[side] = item if index==0 else result[side] | item
            except Exception as exc:
                exc.rule_location = (side,index)
                raise
    return result if isinstance(frame,dict) else pd.DataFrame(result)


# Single-output calculations that operate independently on columns of a price matrix.
BATCH_STUDIES = frozenset("""
sma ema rsi dema tema momentum rv priorhigh zscore fitp formation roc change willr
cmo er apo tsi trix ao ac dpo bop imi psy demarker disparity obv rvol vwma rvwap
force eom pvt nvi pvi vroc updown volz bwfi adv amihud medianprice typprice wclprice
avgprice clv priorlow midprice gap highdist lowdist nr breakout trima zlema tillson
signosc vhf adr bbw percentb chaikinvol mass hv gk rsvol wvf logret drawdown ulcer
downside sharpe sortino gainpain omega hvar tailratio trange chop expansion uo
""".split())


def batchable(studies, rules, variables):
    """Only independent series calculations can share a two-dimensional price matrix."""
    if any(s.slug not in BATCH_STUDIES for s in studies):
        return False
    expressions = [e for side in rules.values() for e in side]
    expressions.extend(v for v in variables.values() if isinstance(v,Formula))
    for expr in expressions:
        for node in ast.walk(_parse(expr)):
            if isinstance(node,ast.List) or (isinstance(node,ast.Call) and
                    getattr(node.func,"id",None) not in ("lag","crossup","crossdown")):
                return False
            if isinstance(node,ast.Name) and isinstance(variables.get(node.id),np.ndarray):
                return False
    return True
