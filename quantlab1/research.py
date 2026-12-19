"""Long-only execution, risk and resampling. Rates are decimal unless marked bps."""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    fee: float = 0
    slippage: float = 0
    spread: float = 0
    commission: float = 0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()) or self.rate >= 1:
            raise ValueError("Use nonnegative costs below 100% per side")

    @property
    def rate(self):
        return (self.slippage + self.spread/2 + self.commission)/10000

    def charge(self, value):
        return self.fee + value*self.rate if value else 0

    def capacity(self, cash, price):
        return max(0,math.floor((cash-self.fee)/(price*(1+self.rate))))


def sizing(cash, budget, entry, stop, target, costs=Costs()):
    if not (all(map(math.isfinite,(cash,budget,entry,stop,target)))
            and cash>0 and budget>0 and 0<stop<entry<target):
        raise ValueError("Long plan requires cash, loss budget and 0 < stop < entry < target")
    per = entry-stop + (entry+stop)*costs.rate
    qty = max(0,min(costs.capacity(cash,entry), math.floor((budget-2*costs.fee)/per)))
    loss = qty*per + (2*costs.fee if qty else 0)
    expense = costs.charge(qty*entry)+costs.charge(qty*target)
    gain = qty*(target-entry)-expense
    return {"shares":qty, "entry debit":entry*qty+costs.charge(entry*qty),
            "planned loss":loss, "target profit":gain, "target costs":expense,
            "gross reward/risk":(target-entry)/(entry-stop), "net reward/risk":gain/loss if loss else None}


def statistics(bars, other=None, periods=252, lag=1, weight=.5):
    r = bars.close.pct_change().dropna()
    if not 0<=weight<=1 or lag<1 or periods<1 or len(r)<2:
        raise ValueError("Need three bars, positive periods/lag and weight in [0,1]")
    if other is not None:
        prices = pd.concat([bars.close,other.close],axis=1,join="inner")
        if len(prices)<3:
            raise ValueError("Need at least three matching timestamps")
        r,b = [prices.iloc[:,i].pct_change().dropna() for i in (0,1)]
    sd = r.std()
    result = {"observations":len(r), "mean":r.mean(), "log mean":np.log1p(r).mean(),
              "variance":r.var(), "volatility":sd, "annual vol":sd*np.sqrt(periods),
              "mean / sd":r.mean()/sd if sd else None,
              "autocorrelation":r.autocorr(lag) if len(r)>lag+1 and sd else None,
              "5% quantile":r.quantile(.05), "lower tail mean":r[r<=r.quantile(.05)].mean()}
    if other is not None:
        result.update(covariance=r.cov(b),correlation=r.corr(b),
                      portfolio_vol=(weight*r+(1-weight)*b).std()*np.sqrt(periods))
    return result


@dataclass
class Report:
    title: str
    metrics: dict
    panels: list
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    note: str = ""

    def export(self, path):
        from .display import export
        return export(self,path)


def panel(title, frame, kind="line"):
    return title, pd.DataFrame(frame), kind


def replay(bars, signal, cash=10000, costs=Costs(), periods=252, qty=None):
    """Signal observed at close i, execution at open i+1, final position marked to close."""
    if not math.isfinite(cash) or cash<=0 or periods<1 or len(bars)<2:
        raise ValueError("Need positive capital, periods and at least two bars")
    if qty is not None and (int(qty)!=qty or qty<=0):
        raise ValueError("Use positive whole shares")
    if not signal.index.equals(bars.index):
        raise ValueError("Align signals with bars")
    opening,close = bars.open.to_numpy(),bars.close.to_numpy()
    buys,sells = signal.buy.to_numpy(),signal.sell.to_numpy()
    balance,held,paid,entry = cash,0,0,0
    equity,charges,exposure = np.zeros((3,len(bars)))
    fills,profits = [],[]
    for i,price in enumerate(opening):
        if i and held and sells[i-1]:
            fee = costs.charge(price*held)
            balance += price*held-fee
            paid += fee
            profits.append(price*held-fee-entry)
            fills.append((bars.index[i],"sell",held,price,fee,profits[-1]))
            held = 0
        elif i and not held and buys[i-1] and not sells[i-1]:
            capacity = costs.capacity(balance,price)
            held = capacity if qty is None else min(capacity,qty)
            if held:
                fee = costs.charge(price*held)
                entry = price*held+fee
                balance -= entry
                paid += fee
                fills.append((bars.index[i],"buy",held,price,fee,None))
        equity[i] = balance + held*close[i]
        charges[i] = paid
        exposure[i] = held>0
    # Both start in cash on the first signal date, with first possible fill on bar two.
    count = costs.capacity(cash,opening[1])
    benchmark = cash + count*(close-opening[1])-costs.charge(count*opening[1])
    benchmark[0] = cash
    net = pd.Series(equity,index=bars.index)
    ret = net.pct_change().dropna()
    dd = net/net.cummax()-1
    volatility = ret.std()
    metrics = {"Capital":cash,"Final equity":net.iloc[-1],"Net return %":100*(net.iloc[-1]/cash-1),
               "Gross % same fills":100*((net.iloc[-1]+paid)/cash-1),
               "Buy & hold %":100*(benchmark[-1]/cash-1),
               "Worst drawdown %":100*dd.min(),"Total costs":paid,
               "Sharpe (rf=0)":ret.mean()/volatility*np.sqrt(periods) if volatility>0 else None,
               "Annual vol %":volatility*np.sqrt(periods)*100, "Round trips":len(profits),
               "Win %":100*np.mean(np.array(profits)>0) if profits else None,
               "Expectancy / trade":np.mean(profits) if profits else None,
               "Exposure %":exposure.mean()*100,"Open shares":held}
    panels = [panel("Equity",{"Net":net,"Buy & hold":benchmark,"Gross":equity+charges}),
              panel("Drawdown (%)",{"Loss":100*dd}),panel("Closed trade P&L",{"Net":profits},"bar"),
              panel("Cumulative costs",{"Costs":pd.Series(charges,index=bars.index)})]
    table = pd.DataFrame(fills,columns=["time","side","shares","price","cost","net_pnl"])
    return Report("Backtest",metrics,panels,table,
                  f"{bars.index[0]} to {bars.index[-1]} | Next open, long only, marked at final close. "
                  f"Hold enters on bar 2. {periods} bars/year. {costs}")


def dimensions(paths, steps):
    if not (2<=paths<=100000 and 1<=steps<=10000 and paths*steps<=5_000_000):
        raise ValueError("Use 2..100000 paths, 1..10000 steps, up to five million path steps")


def summarize(title, growth, start, note):
    if not math.isfinite(start) or start<=0:
        raise ValueError("Start must be positive")
    values = start*np.c_[np.ones(len(growth)),growth.cumprod(axis=1)]
    if not np.isfinite(values).all() or (values<=0).any():
        raise ValueError("Simulation overflow. Reduce inputs.")
    lo,med,hi = np.percentile(values,[5,50,95],axis=0)
    final = values[:,-1]
    worst = 100*(values/np.maximum.accumulate(values,axis=1)-1).min(axis=1)
    metrics = {"Paths":len(final),"Steps":growth.shape[1],"Start":start,
               "Mean final":final.mean(),"Median final":med[-1],"P05 final":lo[-1],
               "P95 final":hi[-1],"Loss frequency %":100*np.mean(final<start),
               "Median drawdown %":np.median(worst),"P05 drawdown %":np.percentile(worst,5)}
    panels = [panel("Path percentiles",{"P05":lo,"Median":med,"P95":hi}),
              panel("Ending values",{"Final":final},"hist"),
              panel("Maximum drawdown (%)",{"Drawdown":worst},"hist"),
              panel("Sample paths",pd.DataFrame(values[:5].T).add_prefix("Path "))]
    return Report(title,metrics,panels,pd.DataFrame({"final":final,"drawdown_pct":worst}),note)


def monte_carlo(mean, vol, paths=1000, steps=252, start=100, seed=42, periods=252, log_inputs=False):
    dimensions(paths,steps)
    if vol<0 or periods<=0 or not np.isfinite([mean,vol]).all():
        raise ValueError("Use finite annual drift, nonnegative volatility and positive periods")
    rng = np.random.default_rng(seed)
    if log_inputs:
        growth = np.exp(rng.normal(mean,vol,(paths,steps)))
        return summarize("Monte Carlo",growth,start,
                         f"Hypothetical log returns | per-bar mean {mean:g}, SD {vol:g}, seed {seed}")
    growth = np.exp(rng.normal((mean-vol**2/2)/periods,vol/np.sqrt(periods),(paths,steps)))
    return summarize("Monte Carlo",growth,start,
                     f"Hypothetical GBM | annual drift {mean:g}, volatility {vol:g}, {periods} steps/year, seed {seed}")


def block_bootstrap(bars, block=5, paths=1000, steps=None, seed=42, method="moving"):
    """Draw runs of consecutive returns, truncating the final run at the horizon."""
    return bootstrap(bars,paths,steps,block,seed,method=method)


def bootstrap(bars,paths=1000,steps=None,block=1,seed=42,*,method="circular"):
    """Resample single returns or overlapping blocks with replacement."""
    if method not in ("moving","circular"):
        raise ValueError("Use moving or circular blocks")
    r = bars.close.pct_change().dropna().values
    steps = len(r) if steps is None else steps
    dimensions(paths,steps)
    if not isinstance(block,(int,np.integer)) or not 1<=block<=min(len(r),steps):
        raise ValueError(f"Block length must be an integer from 1 to {min(len(r),steps)}")
    rng = np.random.default_rng(seed)
    starts = len(r) if method=="circular" else len(r)-block+1
    draw = rng.integers(starts,size=(paths,math.ceil(steps/block)))
    idx = (draw[:,:,None] + np.arange(block)).reshape(paths,-1)[:,:steps]
    if method=="circular":
        idx %= len(r)
    sample = r[idx]
    title = "Block bootstrap" if block>1 else "Bootstrap"
    kind = method if block>1 else "independent"
    result = summarize(title,1+sample,bars.close.iloc[-1],
                       f"Simple returns sampled with replacement | {kind}, block {block}, seed {seed}")
    result.metrics.update({"Sampling":kind,"Block length":block,"Seed":seed})
    lo,hi = np.percentile(sample.mean(axis=1),[2.5,97.5])*100
    result.metrics.update({"Mean return P2.5 %":lo,"Mean return P97.5 %":hi})
    return result


def shuffled(bars, rng):
    """Permute return innovations and carry the associated relative OHLC and volume."""
    bars = bars[["open","high","low","close","volume"]].astype(float)
    order = rng.permutation(np.arange(1,len(bars)))
    d = bars.copy()
    columns = ["open","high","low","close"]
    rel = bars[columns].div(bars.close.shift(),axis=0).to_numpy()[order]
    prev = bars.close.iloc[0]*np.r_[1.,rel[:-1,3].cumprod()]
    d.iloc[1:,:4] = rel*prev[:,None]
    d.iloc[1:,4] = bars.volume.values[order]
    return d


def permutation(bars, score, runs=200, seed=42):
    if not 2<=runs<=10000:
        raise ValueError("Use 2..10000 shuffles")
    observed = score(bars)
    rng = np.random.default_rng(seed)
    scores = np.array([score(shuffled(bars,rng)) for _ in range(runs)])
    p = (1+np.sum(scores>=observed))/(runs+1)
    return Report("Permutation test",{"Observed net %":observed,"Shuffles":runs,
                  "Null mean %":scores.mean(),"Null P95 %":np.percentile(scores,95),
                  "One-sided p":p,"Seed":seed},
                  [panel("Null returns (%)",{"Shuffled":scores},"hist"),
                   panel("Sorted scores (%)",{"Shuffled":np.sort(scores),"Observed":np.full(runs,observed)})],
                  pd.DataFrame({"shuffled_return_pct":scores}),
                  "Null assumes exchangeable bars. Shuffle returns without replacement, rebuild OHLC and rerun rules.")
