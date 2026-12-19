"""Price transforms, rolling levels and trailing trend filters."""
import numpy as np
import pandas as pd

from ._study import bounds, ema, ratio, study, tr, typical, wilder


@study("price", "Median price", "hl", overlay=True)
def medianprice(d):
    return (d.high+d.low)/2


@study("price", "Typical price", "hlc", overlay=True)
def typprice(d):
    return typical(d)


@study("price", "Weighted close", "hlc", overlay=True)
def wclprice(d):
    return (d.high+d.low+2*d.close)/4


@study("price", "OHLC average", "ohlc", overlay=True)
def avgprice(d):
    return (d.open+d.high+d.low+d.close)/4


@study("price", "Close location value", "hlc")
def clv(d):
    return ratio(2*d.close-d.high-d.low, d.high-d.low)


@study("price", "Heikin-Ashi", "ohlc", overlay=True, outputs="open high low close")
def heikin(d):
    """Synthetic OHLC values. Strategy fills still use the original prices."""
    close = avgprice(d)
    seed = close.shift()
    seed.iloc[0] = (d.open.iloc[0]+d.close.iloc[0])/2
    opening = seed.ewm(alpha=.5,adjust=False).mean()
    return opening, np.maximum(opening,d.high), np.minimum(opening,d.low), close


@study("price", "Previous window low", "l", overlay=True)
def priorlow(d, window=20):
    return d.low.shift().rolling(window).min()


@study("price", "Range midpoint", "hl", overlay=True)
def midprice(d, window=14):
    hi,lo = bounds(d,window)
    return (hi+lo)/2


@study("price", "Rolling Fibonacci retracements", "hl", overlay=True, outputs="r236 r382 r500 r618 r786")
def fib(d, window=50):
    """Levels measured down from the highest high of the trailing range."""
    hi,lo = bounds(d,window)
    return tuple(hi-f*(hi-lo) for f in (.236,.382,.5,.618,.786))


@study("price", "Gap from previous close (%)", "oc")
def gap(d):
    return 100*(d.open/d.close.shift()-1)


@study("price", "Distance from high (%)", "hc")
def highdist(d, window=252):
    return 100*(d.close/d.high.rolling(window).max()-1)


@study("price", "Distance from low (%)", "lc")
def lowdist(d, window=252):
    return 100*(d.close/d.low.rolling(window).min()-1)


@study("price", "Narrowest range", "hl", signal=True)
def nr(d, window=7):
    """One when the latest range is strictly smaller than each of the preceding window-1 ranges."""
    if window<2:
        raise ValueError("Use at least two bars, for example nr7")
    width = d.high-d.low
    previous = width.shift().rolling(window-1).min()
    return (width<previous).astype(float).where(previous.notna())


@study("price", "Range breakout", "hlc", signal=True)
def breakout(d, window=20):
    """1 above the previous range, -1 below, otherwise zero."""
    hi,lo = bounds(d,window)
    return ((d.close>hi.shift()).astype(float)-(d.close<lo.shift()).astype(float)).where(hi.shift().notna())


@study("trend", "Triangular moving average", overlay=True)
def trima(d, window=20):
    return d.close.rolling((window+1)//2).mean().rolling(window//2+1).mean()


@study("trend", "Zero-lag exponential average", overlay=True)
def zlema(d, window=21):
    return ema(2*d.close-d.close.shift((window-1)//2),window)


@study("trend", "Tillson T3", overlay=True)
def tillson(d, window=5, factor=.7):
    avg = d.close
    for _ in range(3):
        first = ema(avg,window)
        avg = first+factor*(first-ema(first,window))
    return avg


@study("trend", "Variable index dynamic average", overlay=True)
def vidya(d, window=14):
    from .oscillators import cmo
    alpha = (2/(window+1))*cmo(d,window).abs().fillna(0)/100
    result = d.close.to_numpy(float,copy=True)
    for i, rate in enumerate(alpha.to_numpy()[1:], 1):
        result[i] = result[i-1]+rate*(result[i]-result[i-1])
    result[:window] = np.nan
    return pd.Series(result,index=d.index)


@study("trend", "Ehlers two-pole Super Smoother", overlay=True)
def supersmooth(d, window=10):
    a = np.sqrt(2)*np.pi/window
    b,c = 2*np.exp(-a)*np.cos(a), -np.exp(-2*a)
    x = d.close.to_numpy()
    y = x.astype(float,copy=True)
    for i in range(2,len(x)):
        y[i] = (1-b-c)*(x[i]+x[i-1])/2 + b*y[i-1] + c*y[i-2]
    return pd.Series(y,index=d.index)


@study("trend", "Ichimoku cloud", "hl", overlay=True, outputs="tenkan kijun a b")
def ichimoku(d, fast=9, slow=26, span=52, shift=26):
    """Tenkan, Kijun and the two cloud spans visible at each bar. No future closes."""
    fastline, slowline = midprice(d,fast), midprice(d,slow)
    return fastline, slowline, ((fastline+slowline)/2).shift(shift), midprice(d,span).shift(shift)


@study("trend", "Williams Alligator", "hl", overlay=True, outputs="jaw teeth lips")
def alligator(d):
    mid = medianprice(d)
    return wilder(mid,13).shift(8), wilder(mid,8).shift(5), wilder(mid,5).shift(3)


@study("trend", "Supertrend", "hlc", overlay=True)
def supertrend(d, window=10, mult=3.):
    """ATR trailing band. A close through the active band switches the trend."""
    mid = medianprice(d)
    width = mult*wilder(tr(d),window)
    upper,lower = (mid+width).to_numpy(copy=True), (mid-width).to_numpy(copy=True)
    close = d.close.to_numpy()
    out = np.full(len(d),np.nan)
    rising = False
    for i in range(window-1,len(d)):
        if i >= window:
            if close[i-1]<=upper[i-1]:
                upper[i] = min(upper[i],upper[i-1])
            if close[i-1]>=lower[i-1]:
                lower[i] = max(lower[i],lower[i-1])
        rising = close[i]>=lower[i] if rising else close[i]>upper[i]
        out[i] = lower[i] if rising else upper[i]
    return pd.Series(out,index=d.index)


@study("trend", "Signed close-change oscillator", "c")
def signosc(d, fast=19, slow=39):
    """Fast minus slow EMA of signed price changes (+1, 0, -1) for this symbol."""
    x = np.sign(d.close.diff())
    return ema(x,fast)-ema(x,slow)


@study("trend", "Vertical horizontal filter")
def vhf(d, window=28):
    roll = d.close.rolling(window)
    return ratio(roll.max()-roll.min(),d.close.diff().abs().rolling(window).sum())


@study("trend", "Schaff Trend Cycle")
def stc(d, window=10, fast=23, slow=50):
    def stochastic(x):
        r = x.rolling(window)
        k = 100*ratio(x-r.min(),r.max()-r.min())
        return k.ffill().ewm(alpha=.5,adjust=False).mean()
    return stochastic(stochastic(ema(d.close,fast)-ema(d.close,slow)))
