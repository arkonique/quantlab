"""Cheap structural checks before calling the SDK or starting a data request."""


class Problem(ValueError):
    def __init__(self, message, hint="", token="", *, index=None, topic=None):
        super().__init__(message)
        self.hint, self.token, self.index, self.topic = hint, token, index, topic


COST_FIELDS = ("fee","slippage","spread","commission","interest","borrow","leverage","maintenance")

_BOUNDS = {
    **dict.fromkeys(COST_FIELDS,(0,1)), "margin":(0,2),
    **dict.fromkeys("exit manual setup update paths list refresh sources request show clear cancel strategies ascii unicode browser".split(), (0,0)),
    **dict.fromkeys("run undef use periods strategy".split(), (1,1)),
    **dict.fromkeys("vars print returns report updates".split(), (0,1)),
    "indicators":(0,20), "profile":(0,6), "poc":(0,6),
    "demo":(0,2), "ticker":(1,4), "load":(2,2), "watch":(0,3),
    "remove":(1,2), "signals":(1,2), "start":(2,2), "end":(0,2),
    **dict.fromkeys("count sum min max mean median std variance stderr range iqr mad skew kurtosis zscore".split(),(1,2)),
    **dict.fromkeys("corr cov spearman beta r2 regress quantile".split(),(2,3)),
    "describe":(0,2), "autocorr":(1,3), "rolling":(3,4), "matrix":(3,66),
    "stats":(0,3), "costs":(0,8), "sweep":(2,2), "quote":(0,2),
    "tape":(0,2), "book":(0,3), "output":(2,2), "chart":(0,2),
    "backtest":(1,3), "bootstrap":(0,4), "permutation":(1,5), "walk":(3,100),
}
_PAPER = {"status":(1,1),"history":(1,2),"step":(2,3),"buy":(2,3),"sell":(2,3),"short":(2,3),"cover":(2,3),"mark":(1,1),"reset":(3,3)}


def check(cmd,a,sub):
    topic = cmd
    bounds = _BOUNDS.get(cmd)
    if cmd=="paper" and a:
        if sub not in _PAPER:
            raise Problem(f"Unknown paper action '{sub}'", "Choose status, history, buy, sell, short, cover, step, mark or reset.",sub)
        topic = "paper "+sub
        if sub=="reset" and (len(a)!=3 or a[-1]!="confirm"):
            raise Problem("Paper reset requires a cash amount and explicit confirmation",
                          "Adding 'confirm' deletes all positions and trade history.",
                          index=2,topic=topic)
        bounds = _PAPER[sub]
    elif cmd=="output" and sub.lstrip("-") in ("chart","dataframe"):
        topic = "output --"+sub.lstrip("-")
    elif cmd=="risk":
        n = {"stress":4,"vol":3,"short":6}.get(sub,5)
        if n!=5:
            topic += " "+sub
        bounds = n,n
    elif cmd=="costs" and a and sub!="reset" and "=" not in sub and sub not in COST_FIELDS:
        if len(a)<3:
            missing = "slippage and spread" if len(a)==1 else "spread"
            raise Problem(f"Missing {missing} in 'costs'","Try 'costs 1 2 4' for a flat fee of 1, slippage of 2 bps and a full spread of 4 bps.",index=len(a))
        bounds = 3,6
    elif cmd in ("add","indicator"):
        if not a:
            raise Problem("Missing indicator or level", "Try 'a ema20' or list the choices with 'il'.",index=0)
        if a[-1].lower()=="as" and len(a)>1:
            raise Problem("Missing column name after 'as'", "Choose a name, for example 'a ema20 as slow'.",index=len(a))
    elif cmd in ("buy","sell","short","cover") and sub=="if" and len(a)==1:
        raise Problem(f"Missing {cmd} condition",f"Try '{cmd} if close > open'.",index=1)
    elif cmd=="montecarlo":
        bounds = (3,7) if sub=="log" else (2,6)
        if sub=="log":
            topic += " log"
    elif cmd=="sweep" and a and sub not in ("buy","sell"):
        raise Problem(f"Unknown side '{sub}'", "Try 'sweep buy 100' or 'sweep sell 100'.",sub)
    elif cmd=="chart":
        bounds = (2,2) if sub=="--out" else (0,1)
    elif cmd=="tape":
        bounds = (2,2) if sub=="at" else (0,1)
    elif cmd=="book" and sub in ("at","coinbase"):
        bounds = (2,3)
        topic += " "+sub
    elif cmd=="book":
        bounds = (0,2) if a and a[-1].isdigit() else (0,1)
    elif cmd=="remove" and len(a)==2 and a[-1]!="--all":
        bounds = 1,1
    if bounds is None:
        return
    lo,hi = bounds
    if len(a)<lo:
        count = lo-len(a)
        suffix = "" if count==1 else "s"
        raise Problem(f"'{topic}' is missing {count} required argument{suffix}",
                      f"See 'h {topic}' for arguments.",
                      index=len(a),topic=topic)
    if len(a)>hi:
        if cmd in ("run","load","chart","output","report","book","tape"):
            hint = "Quote paths containing spaces."
        elif hi:
            hint = f"Expected at most {hi} argument{'' if hi==1 else 's'}."
        else:
            hint = f"'{topic}' takes no arguments."
        raise Problem(f"Unexpected argument '{a[hi]}' for '{topic}'",hint,index=hi,topic=topic)
