"""Range measures, volatility estimators and channels."""
import numpy as np

from ._study import bounds, ema, ratio, ret, study, tr, wilder


@study("volatility", "True range", "hlc")
def trange(d):
    return tr(d)


@study("volatility", "Normalized ATR (%)", "hlc")
def natr(d, window=14):
    return 100*wilder(tr(d),window)/d.close


@study("volatility", "Average daily range", "hl")
def adr(d, window=14):
    """Mean high minus low per bar. Use daily bars for daily range."""
    return (d.high-d.low).rolling(window).mean()


@study("volatility", "Bollinger bandwidth (%)")
def bbw(d, window=20, mult=2.):
    roll = d.close.rolling(window)
    return 200*mult*roll.std(ddof=0)/roll.mean()


@study("volatility", "Bollinger %B")
def percentb(d, window=20, mult=2.):
    roll = d.close.rolling(window)
    return .5+ratio(d.close-roll.mean(), 2*mult*roll.std(ddof=0))


@study("volatility", "Squeeze", "hlc", signal=True)
def squeeze(d, window=20, mult=1.5):
    """One when the two-sigma Bollinger envelope fits inside EMA +/- mult Wilder ATR."""
    roll = d.close.rolling(window)
    clearance = mult*wilder(tr(d),window)-2*roll.std(ddof=0)-(roll.mean()-ema(d.close,window)).abs()
    return (clearance>0).astype(float).where(clearance.notna())


@study("volatility", "Chaikin volatility (%)", "hl")
def chaikinvol(d, window=10, lag=10):
    x = ema(d.high-d.low,window)
    return 100*ratio(x.diff(lag),x.shift(lag))


@study("volatility", "Mass Index", "hl")
def mass(d, window=25, smooth=9):
    x = ema(d.high-d.low,smooth)
    return ratio(x,ema(x,smooth)).rolling(window).sum()


@study("volatility", "Choppiness Index", "hlc")
def chop(d, window=14):
    if window < 2:
        raise ValueError("Choppiness needs at least two bars")
    hi,lo = bounds(d,window)
    return 100*np.log(ratio(tr(d).rolling(window).sum(), hi-lo))/np.log(window)


@study("volatility", "Annualized log volatility")
def hv(d, window=20, periods=252):
    return np.log(d.close).diff().rolling(window).std()*np.sqrt(periods)


@study("volatility", "Parkinson volatility", "hl")
def parkinson(d, window=20, periods=252):
    return np.sqrt(np.log(d.high/d.low).pow(2).rolling(window).mean()*periods/(4*np.log(2)))


@study("volatility", "Garman-Klass volatility", "ohlc")
def gk(d, window=20, periods=252):
    v = .5*np.log(d.high/d.low)**2 - (2*np.log(2)-1)*np.log(d.close/d.open)**2
    return np.sqrt(v.rolling(window).mean().clip(lower=0)*periods)


def _rs(d):
    return (np.log(d.high/d.open)*np.log(d.high/d.close)
            + np.log(d.low/d.open)*np.log(d.low/d.close))


@study("volatility", "Rogers-Satchell volatility", "ohlc")
def rsvol(d, window=20, periods=252):
    return np.sqrt(_rs(d).rolling(window).mean().clip(lower=0)*periods)


@study("volatility", "Yang-Zhang volatility", "ohlc")
def yz(d, window=20, periods=252):
    if window < 2:
        raise ValueError("Yang-Zhang needs at least two bars")
    k = .34/(1.34+(window+1)/(window-1))
    v = (np.log(d.open/d.close.shift()).rolling(window).var()
         + k*np.log(d.close/d.open).rolling(window).var() + (1-k)*_rs(d).rolling(window).mean())
    return np.sqrt(v.clip(lower=0)*periods)


@study("volatility", "EWMA volatility")
def ewmvol(d, decay=.94, periods=252):
    if decay >= 1:
        raise ValueError("Use a decay below one, for example 0.94")
    return np.sqrt(ret(d.close).pow(2).ewm(alpha=1-decay,adjust=False).mean()*periods)


@study("volatility", "Relative Volatility Index")
def rvi(d, window=10, smooth=14):
    sigma = d.close.rolling(window).std()
    up = sigma.where(d.close.diff()>0,0).where(sigma.notna())
    return 100*ratio(ema(up,smooth),ema(sigma,smooth))


@study("volatility", "Williams VIX Fix", "lc")
def wvf(d, window=22):
    peak = d.close.rolling(window).max()
    return 100*(peak-d.low)/peak


@study("volatility", "Chandelier Exit", "hlc", overlay=True, outputs="long short")
def chandelier(d, window=22, mult=3.):
    hi,lo = bounds(d,window)
    spread = mult*wilder(tr(d),window)
    return hi-spread,lo+spread


@study("volatility", "Starc bands", "hlc", overlay=True, outputs="upper lower")
def starc(d, window=6, length=15, mult=2.):
    mid = d.close.rolling(window).mean()
    width = mult*wilder(tr(d),length)
    return mid+width,mid-width


@study("volatility", "Acceleration bands", "hlc", overlay=True, outputs="upper mid lower")
def accbands(d, window=20):
    factor = 4*(d.high-d.low)/(d.high+d.low)
    return tuple(s.rolling(window).mean() for s in (d.high*(1+factor),d.close,d.low*(1-factor)))


@study("volatility", "Range expansion ratio", "hlc")
def expansion(d, window=14):
    width = tr(d)
    return ratio(width,width.shift().rolling(window).mean())
