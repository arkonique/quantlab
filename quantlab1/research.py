"""Long-only execution, risk and resampling. Rates are decimal unless marked bps."""
from bisect import bisect_left
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

from core.indicators import _engine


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
    side_profile: tuple | None = None
    poc: float | None = None

    def export(self, path):
        from .display import export
        return export(self,path)


def panel(title, frame, kind="line"):
    return title, pd.DataFrame(frame), kind


def _validate(cash, periods, length, qty):
    if not math.isfinite(cash) or cash<=0 or periods<1 or length<2:
        raise ValueError("Need positive capital, periods and at least two bars")
    if qty is not None and (int(qty)!=qty or qty<=0):
        raise ValueError("Use positive whole shares")


def orders(buy, sell):
    """Decision indices. Exits take priority and fill on the following bar."""
    sell = np.asarray(sell, dtype=bool)
    return np.flatnonzero(np.asarray(buy, dtype=bool) & ~sell).tolist(), np.flatnonzero(sell).tolist()


def execute(opening, close, decisions, cash, costs, qty=None, *, lo=0, hi=None, ledger=None):
    """Start flat and skip redundant decisions. Only full reports need the ledger."""
    buys, sells = decisions
    last = (len(close) if hi is None else hi) - 1
    balance, held = cash, 0
    j = bisect_left(buys, lo)
    while j < len(buys) and buys[j] < last:
        i = buys[j] + 1
        price = opening[i]
        held = costs.capacity(balance, price)
        if qty is not None:
            held = min(held, qty)
        if not held:
            j += 1
            continue
        fee = costs.charge(price*held)
        entry = price*held + fee
        balance -= entry
        if ledger is not None:
            ledger.append((i, "buy", held, price, fee, None, balance))
        k = bisect_left(sells, i)
        if k == len(sells) or sells[k] >= last:
            break
        i = sells[k] + 1
        price = opening[i]
        fee = costs.charge(price*held)
        proceeds = price*held - fee
        balance += proceeds
        if ledger is not None:
            ledger.append((i, "sell", held, price, fee, proceeds-entry, balance))
        held = 0
        j = bisect_left(buys, i, j+1)
    return 100*((balance + held*close[last])/cash-1)


def replay(bars, signal, cash=10000, costs=Costs(), periods=252, qty=None):
    """Signal observed at close i, execution at open i+1, final position marked to close."""
    _validate(cash, periods, len(bars), qty)
    if not signal.index.equals(bars.index):
        raise ValueError("Align signals with bars")
    opening,close = bars.open.to_numpy(),bars.close.to_numpy()
    ledger, fills, profits = [], [], []
    execute(opening,close,orders(signal.buy,signal.sell),cash,costs,qty,ledger=ledger)
    equity, charges, exposure = np.zeros((3,len(bars)))
    equity.fill(cash)
    paid, held = 0, 0
    for j, (i, side, shares, price, fee, profit, balance) in enumerate(ledger):
        stop = ledger[j+1][0] if j+1 < len(ledger) else len(close)
        held = shares if side=="buy" else 0
        paid += fee
        equity[i:stop] = balance + held*close[i:stop]
        charges[i:stop] = paid
        exposure[i:stop] = held>0
        if profit is not None:
            profits.append(profit)
        fills.append((bars.index[i],side,shares,price,fee,profit))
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


def _paths(growth, start):
    native = _engine.paths(growth, start)
    if native is not None:
        return native
    values = np.empty((len(growth),growth.shape[1]+1))
    values[:,0] = 1
    np.cumprod(growth,axis=1,out=values[:,1:])
    values *= start
    if not np.isfinite(values).all() or (values<=0).any():
        raise ValueError("Simulation overflow. Reduce inputs.")
    peaks = np.maximum.accumulate(values,axis=1)
    np.divide(values,peaks,out=peaks)
    return values, 100*(peaks.min(axis=1)-1)


def summarize(title, growth, start, note):
    if not math.isfinite(start) or start<=0:
        raise ValueError("Start must be positive")
    values, worst = _paths(growth, start)
    lo,med,hi = np.percentile(values,[5,50,95],axis=0)
    final = values[:,-1]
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
    if block == 1:
        sample = r[draw]
    else:
        if method=="circular":
            r = np.concatenate((r,r[:block-1]))
        windows = np.lib.stride_tricks.sliding_window_view(r,block)
        sample = windows[draw].reshape(paths,-1)[:,:steps]
    title = "Block bootstrap" if block>1 else "Bootstrap"
    kind = method if block>1 else "independent"
    result = summarize(title,1+sample,bars.close.iloc[-1],
                       f"Simple returns sampled with replacement | {kind}, block {block}, seed {seed}")
    result.metrics.update({"Sampling":kind,"Block length":block,"Seed":seed})
    lo,hi = np.percentile(sample.mean(axis=1),[2.5,97.5])*100
    result.metrics.update({"Mean return P2.5 %":lo,"Mean return P97.5 %":hi})
    return result


def _shuffles(bars, rng, runs, batch, include_original=False):
    """Permute relative bars in bounded batches. Each row is one independent path."""
    prices = bars[["open","high","low","close","volume"]].to_numpy(dtype=float)
    relative = prices[1:,:4] / prices[:-1,3,None]
    for offset in range(0,runs,batch):
        size = min(batch, runs-offset)
        if size == 1:
            order = rng.permutation(len(relative))[None,:]
        else:
            order = rng.permuted(np.broadcast_to(np.arange(len(relative)), (size,len(relative))), axis=1)
        first = int(include_original and offset == 0)
        paths = np.empty((5,size+first,len(prices))).transpose(1,2,0)
        if first:
            paths[0] = prices
        block = paths[first:]
        block[:,0] = prices[0]
        for i in range(4):
            block[:,1:,i] = relative[:,i][order]
        block[:,1:,4] = prices[1:,4][order]
        previous = np.ones(order.shape)
        np.cumprod(block[:,1:-1,3],axis=1,out=previous[:,1:])
        previous *= prices[0,3]
        for i in range(4):
            block[:,1:,i] *= previous
        yield paths


def _frame(values, bars):
    return pd.DataFrame(values, index=bars.index, columns=["open","high","low","close","volume"])


def shuffled(bars, rng):
    """Permute return innovations and carry the associated relative OHLC and volume."""
    return _frame(next(_shuffles(bars,rng,1,1))[0], bars)


def permutation(bars, score, runs=200, seed=42, *, _batch_score=None):
    if not 2<=runs<=10000:
        raise ValueError("Use 2..10000 shuffles")
    rng = np.random.default_rng(seed)
    batch = max(1, min(512, 100000//len(bars)))
    if _batch_score is None:
        observed = score(bars)
        blocks = _shuffles(bars,rng,runs,batch)
        scores = np.array([score(_frame(path,bars)) for block in blocks for path in block])
    else:
        blocks = _shuffles(bars,rng,runs,batch,include_original=True)
        values = np.concatenate([_batch_score(block) for block in blocks])
        observed, scores = values[0], values[1:]
    p = (1+np.sum(scores>=observed))/(runs+1)
    return Report("Permutation test",{"Observed net %":observed,"Shuffles":runs,
                  "Null mean %":scores.mean(),"Null P95 %":np.percentile(scores,95),
                  "One-sided p":p,"Seed":seed},
                  [panel("Null returns (%)",{"Shuffled":scores},"hist"),
                   panel("Sorted scores (%)",{"Shuffled":np.sort(scores),"Observed":np.full(runs,observed)})],
                  pd.DataFrame({"shuffled_return_pct":scores}),
                  "Null assumes exchangeable bars. Shuffle returns without replacement, rebuild OHLC and rerun rules.")
