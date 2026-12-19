"""Volume, money flow and liquidity measures derived from bars."""
import numpy as np

from ._study import ema, ratio, ret, study, typical


@study("volume", "On-balance volume", "cv")
def obv(d):
    """Starts at zero. Add volume on up closes and subtract it on down closes."""
    return (np.sign(d.close.diff()).fillna(0)*d.volume).cumsum()


@study("volume", "Chaikin accumulation/distribution", "hlcv")
def adl(d):
    return _flow(d).cumsum()


def _flow(d):
    location = ratio(2*d.close-d.low-d.high, d.high-d.low)
    return location.fillna(0)*d.volume


@study("volume", "Chaikin money flow", "hlcv")
def cmf(d, window=20):
    return ratio(_flow(d).rolling(window).sum(), d.volume.rolling(window).sum())


@study("volume", "Chaikin oscillator", "hlcv")
def adosc(d, fast=3, slow=10):
    x = adl(d)
    return ema(x, fast)-ema(x, slow)


@study("volume", "Money Flow Index", "hlcv")
def mfi(d, window=14):
    x = typical(d)
    flow = x*d.volume*np.sign(x.diff())
    return 100*ratio(flow.clip(lower=0).rolling(window).sum(), flow.abs().rolling(window).sum())


@study("volume", "Relative volume", "v")
def rvol(d, window=20):
    """Current volume divided by the previous window's mean. A value of 2 means twice normal."""
    return ratio(d.volume, d.volume.shift().rolling(window).mean())


@study("volume", "Volume-weighted moving average", "cv", overlay=True)
def vwma(d, window=20):
    return ratio((d.close*d.volume).rolling(window).sum(), d.volume.rolling(window).sum())


@study("volume", "Rolling VWAP", "hlcv", overlay=True)
def rvwap(d, window=20):
    return ratio((typical(d)*d.volume).rolling(window).sum(), d.volume.rolling(window).sum())


@study("volume", "Rolling VWAP bands", "hlcv", overlay=True, outputs="mid upper lower")
def vwapbands(d, window=20, mult=2.):
    """Typical price plus and minus mult volume-weighted standard deviations."""
    mid = rvwap(d, window)
    second = ratio((typical(d)**2*d.volume).rolling(window).sum(), d.volume.rolling(window).sum())
    width = mult*np.sqrt((second-mid**2).clip(lower=0))
    return mid, mid+width, mid-width


@study("volume", "Elder force index", "cv")
def force(d, window=13):
    return ema(d.close.diff()*d.volume, window)


@study("volume", "Ease of movement", "hlv")
def eom(d, window=14):
    delta = ((d.high+d.low)/2).diff()
    return ratio(delta*(d.high-d.low)*1e8, d.volume).rolling(window).mean()


@study("volume", "Price volume trend", "cv")
def pvt(d):
    return (ret(d.close)*d.volume).fillna(0).cumsum()


@study("volume", "Negative volume index", "cv")
def nvi(d):
    return 1000*(1+ret(d.close).where(d.volume.diff() < 0, 0)).cumprod()


@study("volume", "Positive volume index", "cv")
def pvi(d):
    return 1000*(1+ret(d.close).where(d.volume.diff() > 0, 0)).cumprod()


@study("volume", "Percentage volume oscillator", "v", outputs="line signal hist")
def pvo(d, fast=12, slow=26, signal=9):
    base = ema(d.volume, slow)
    line = 100*ratio(ema(d.volume, fast)-base, base)
    avg = ema(line, signal)
    return line, avg, line-avg


@study("volume", "Volume rate of change (%)", "v")
def vroc(d, window=14):
    return 100*ratio(d.volume.diff(window), d.volume.shift(window))


@study("volume", "Up/down volume ratio", "cv")
def updown(d, window=20):
    x = np.sign(d.close.diff())*d.volume
    return ratio(x.clip(lower=0).rolling(window).sum(), (-x).clip(lower=0).rolling(window).sum())


@study("volume", "Volume RSI", "v")
def vrsi(d, window=14):
    from ._study import wilder
    delta = d.volume.diff()
    return 100*ratio(wilder(delta.clip(lower=0), window), wilder(delta.abs(), window))


@study("volume", "Volume z-score", "v")
def volz(d, window=20):
    v = d.volume.rolling(window)
    return ratio(d.volume-v.mean(), v.std())


@study("volume", "Williams accumulation/distribution", "hlc")
def wad(d):
    prev = d.close.shift()
    base = np.minimum(d.low, prev).where(d.close > prev, np.maximum(d.high, prev))
    return (d.close-base).where(d.close != prev, 0).fillna(0).cumsum()


@study("volume", "Market facilitation index", "hlv")
def bwfi(d):
    return ratio(d.high-d.low, d.volume)


@study("volume", "Katsanos volume flow index", "hlcv")
def vfi(d, window=130, coef=.2, cap=2.5):
    p = typical(d)
    threshold = coef*np.log(p).diff().rolling(30).std()*d.close
    avg = d.volume.rolling(window).mean().shift()
    volume = np.minimum(d.volume, cap*avg)
    flow = volume*np.sign(p.diff()).where(p.diff().abs() > threshold, 0)
    return ratio(flow.where(threshold.notna()).rolling(window).sum(), avg)


@study("liquidity", "Average dollar volume", "cv")
def adv(d, window=20):
    """Mean close times volume in quote currency per bar."""
    return (d.close*d.volume).rolling(window).mean()


@study("liquidity", "Amihud illiquidity", "cv")
def amihud(d, window=20):
    """Mean absolute fractional return per million units of traded value."""
    return ratio(ret(d.close).abs()*1e6, d.close*d.volume).rolling(window).mean()


@study("liquidity", "Roll spread estimate", "c")
def rollspread(d, window=20):
    """Twice the square root of negative lag-one price-change covariance. Undefined if positive."""
    delta = d.close.diff()
    cov = delta.rolling(window).cov(delta.shift())
    return 2*np.sqrt((-cov).where(cov <= 0))


@study("liquidity", "Corwin-Schultz spread estimate", "hl")
def csspread(d, window=1):
    """Two-bar high-low spread proxy, floored at zero, in fractional units."""
    beta = np.log(d.high/d.low).pow(2).rolling(2).sum()
    gamma = np.log(d.high.rolling(2).max()/d.low.rolling(2).min())**2
    alpha = (np.sqrt(2*beta)-np.sqrt(beta))/(3-2*np.sqrt(2))-np.sqrt(gamma/(3-2*np.sqrt(2)))
    return (2*np.tanh(alpha.clip(lower=0)/2)).rolling(window).mean()


@study("liquidity", "Zero-return frequency")
def zerorate(d, window=20):
    x = d.close.diff()
    return (x == 0).where(x.notna()).rolling(window).mean()
