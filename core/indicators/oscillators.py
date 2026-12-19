"""Price momentum, directional movement and return persistence."""
import numpy as np
import pandas as pd

from ._study import bounds, ema, ratio, ret, rolling, study, tr, typical, wilder


@study("momentum", "Frog in the Pan (information discreteness)")
def fitp(d, window=231, skip=21):
    """Sign of formation return times the fraction of down bars minus the fraction of up bars.
    Flat bars count in the denominator. More negative values mean a steadier move in
    either direction. Pair with formation for direction. Requires window + skip + 1 closes."""
    direction = np.sign(formation(d, window, skip))
    balance = np.sign(d.close.diff()).rolling(window).mean().shift(skip)
    return -direction * balance


@study("momentum", "Formation return")
def formation(d, window=231, skip=21):
    """Cumulative fractional return over window bars ending skip bars ago. Use with fitp."""
    return ret(d.close, window).shift(skip)


@study("momentum", "Rate of change (%)")
def roc(d, window=10):
    return 100 * ret(d.close, window)


@study("momentum", "Price change")
def change(d, window=10):
    return d.close.diff(window)


@study("momentum", "Williams %R", "hlc")
def willr(d, window=14):
    hi, lo = bounds(d, window)
    return -100 * ratio(hi-d.close, hi-lo)


@study("momentum", "Commodity Channel Index", "hlc")
def cci(d, window=20):
    p = typical(d)
    roll = p.rolling(window)
    mad = rolling(p, window, lambda x: np.abs(x-x.mean(axis=1, keepdims=True)).mean(axis=1))
    return ratio(p-roll.mean(), .015*mad)


@study("momentum", "Chande Momentum Oscillator")
def cmo(d, window=14):
    x = d.close.diff()
    return 100 * ratio(x.rolling(window).sum(), x.abs().rolling(window).sum())


@study("momentum", "Kaufman efficiency ratio")
def er(d, window=10):
    return ratio(d.close.diff(window).abs(), d.close.diff().abs().rolling(window).sum())


@study("momentum", "Absolute Price Oscillator")
def apo(d, fast=12, slow=26):
    return ema(d.close, fast) - ema(d.close, slow)


@study("momentum", "Percentage Price Oscillator", outputs="line signal hist")
def ppo(d, fast=12, slow=26, signal=9):
    slowline = ema(d.close, slow)
    line = 100 * ratio(ema(d.close, fast)-slowline, slowline)
    smooth = ema(line, signal)
    return line, smooth, line-smooth


@study("momentum", "True Strength Index")
def tsi(d, slow=25, fast=13):
    x = d.close.diff()
    return 100 * ratio(ema(ema(x, slow), fast), ema(ema(x.abs(), slow), fast))


@study("momentum", "Triple exponential rate of change (%)")
def trix(d, window=15):
    return 100 * ret(ema(ema(ema(d.close, window), window), window))


@study("momentum", "Awesome Oscillator", "hl")
def ao(d, fast=5, slow=34):
    mid = (d.high+d.low)/2
    return mid.rolling(fast).mean() - mid.rolling(slow).mean()


@study("momentum", "Accelerator Oscillator", "hl")
def ac(d, window=5):
    x = ao(d)
    return x-x.rolling(window).mean()


@study("momentum", "Ultimate Oscillator", "hlc")
def uo(d, short=7, medium=14, long=28):
    if not short < medium < long:
        raise ValueError("Use short < medium < long")
    pressure = d.close - np.minimum(d.low, d.close.shift())
    width = tr(d)
    def avg(n):
        return ratio(pressure.rolling(n).sum(), width.rolling(n).sum())
    return 100 * (4*avg(short)+2*avg(medium)+avg(long))/7


@study("momentum", "Detrended Price Oscillator")
def dpo(d, window=20):
    """Trailing form. Compare the close floor(window/2)+1 bars ago with today's SMA."""
    return d.close.shift(window//2+1)-d.close.rolling(window).mean()


@study("momentum", "Elder Ray power", "hlc", outputs="bull bear")
def elder(d, window=13):
    mid = ema(d.close, window)
    return d.high-mid, d.low-mid


@study("momentum", "Balance of Power", "ohlc")
def bop(d, window=1):
    return ratio(d.close-d.open, d.high-d.low).rolling(window).mean()


@study("momentum", "Relative Vigor Index", "ohlc", outputs="line signal")
def vigor(d, window=10):
    def weighted(x):
        return (x+2*x.shift()+2*x.shift(2)+x.shift(3))/6
    line = ratio(weighted(d.close-d.open).rolling(window).sum(),
                 weighted(d.high-d.low).rolling(window).sum())
    return line, weighted(line)


@study("momentum", "Stochastic Momentum Index", "hlc", outputs="line signal")
def smi(d, window=14, smooth=3, signal=3):
    hi, lo = bounds(d, window)
    def twice(x):
        return ema(ema(x, smooth), smooth)
    line = 200*ratio(twice(d.close-(hi+lo)/2), twice(hi-lo))
    return line, ema(line, signal)


@study("momentum", "Fisher transform", "hl", outputs="line trigger")
def fisher(d, window=10):
    mid = (d.high+d.low)/2
    roll = mid.rolling(window)
    raw = 2*ratio(mid-roll.min(), roll.max()-roll.min())-1
    out = np.full(len(d), np.nan)
    v = f = 0.
    for i, x in enumerate(raw.to_numpy()):
        if np.isfinite(x):
            v = min(.999, max(-.999, .33*x+.67*v))
            f = np.arctanh(v) + .5*f
            out[i] = f
    line = pd.Series(out, index=d.index)
    return line, line.shift()


@study("momentum", "Coppock curve")
def coppock(d, window=10, fast=11, slow=14):
    weights = np.arange(1, window+1)
    from .trend.wma import weighted
    return weighted(roc(d, fast)+roc(d, slow), weights, weights.sum())


@study("momentum", "Know Sure Thing", outputs="line signal")
def kst(d, signal=9):
    line = sum(i*roc(d, n).rolling(s).mean()
               for i, (n, s) in enumerate([(10,10),(15,10),(20,10),(30,15)], 1))
    return line, line.rolling(signal).mean()


@study("momentum", "Signed winning or losing streak")
def streak(d):
    sign = np.sign(d.close.diff())
    return sign * (sign.groupby(sign.ne(sign.shift()).cumsum()).cumcount()+1)


@study("momentum", "Connors RSI")
def crsi(d, price=3, run=2, window=100):
    def rsi(x, n):
        z = x.diff()
        return 100 * ratio(wilder(z.clip(lower=0), n), wilder(z.abs(), n))
    rank = (ret(d.close).rolling(window+1).rank(method="min")-1)/window
    return (rsi(d.close, price)+rsi(streak(d), run)+100*rank)/3


@study("momentum", "Intraday Momentum Index", "oc")
def imi(d, window=14):
    delta = d.close-d.open
    return 100*ratio(delta.clip(lower=0).rolling(window).sum(), delta.abs().rolling(window).sum())


@study("momentum", "Psychological line (%)")
def psy(d, window=12):
    delta = d.close.diff()
    return 100*(delta > 0).where(delta.notna()).rolling(window).mean()


@study("momentum", "Center of Gravity Oscillator")
def cog(d, window=10):
    from .trend.wma import weighted
    return -ratio(weighted(d.close, np.arange(window, 0, -1)), d.close.rolling(window).sum())


@study("momentum", "Relative Momentum Index")
def rmi(d, window=20, lag=5):
    x = d.close.diff(lag)
    return 100*ratio(wilder(x.clip(lower=0), window), wilder(x.abs(), window))


@study("momentum", "Chande Forecast Oscillator (%)")
def cfo(d, window=14):
    from .regression import linreg
    return 100*ratio(d.close-linreg(d, window), d.close)


@study("momentum", "DeMarker", "hl")
def demarker(d, window=14):
    plus = d.high.diff().clip(lower=0).rolling(window).sum()
    minus = (-d.low.diff()).clip(lower=0).rolling(window).sum()
    return ratio(plus, plus+minus)


@study("momentum", "Bull and bear pressure (BRAR)", "ohlc", outputs="br ar")
def brar(d, window=26):
    def compare(a, b):
        return 100*ratio(a.rolling(window).sum(), b.rolling(window).sum())
    prev = d.close.shift()
    return (compare((d.high-prev).clip(lower=0), (prev-d.low).clip(lower=0)),
            compare(d.high-d.open, d.open-d.low))


@study("momentum", "Price disparity index (%)")
def disparity(d, window=14):
    avg = d.close.rolling(window).mean()
    return 100*ratio(d.close-avg, avg)


@study("trend", "Directional movement", "hl", outputs="plus minus")
def dm(d, window=14):
    up, down = d.high.diff(), -d.low.diff()
    p = up.where((up > down) & (up > 0), 0.).where(up.notna())
    m = down.where((down > up) & (down > 0), 0.).where(down.notna())
    return wilder(p, window)*window, wilder(m, window)*window


@study("trend", "Directional indicators", "hlc", outputs="plus minus")
def di(d, window=14):
    width = wilder(tr(d).where(d.close.shift().notna()), window)*window
    return tuple(100*ratio(x, width) for x in dm(d, window))


@study("trend", "Directional movement index", "hlc")
def dx(d, window=14):
    plus, minus = di(d, window)
    return 100*ratio((plus-minus).abs(), plus+minus)


@study("trend", "Average Directional Index", "hlc")
def adx(d, window=14):
    """Wilder-smoothed DX on a 0 to 100 scale. Use di_plus and di_minus for direction."""
    return wilder(dx(d, window), window)


@study("trend", "Average Directional Index rating", "hlc")
def adxr(d, window=14):
    x = adx(d, window)
    return (x+x.shift(window))/2


@study("trend", "Aroon", "hl", outputs="up down osc")
def aroon(d, window=25):
    def position(x):
        return 100*(window-np.argmax(x[:,::-1],axis=1))/window
    up = rolling(d.high,window+1,position)
    down = rolling(-d.low,window+1,position)
    return up, down, up-down


@study("trend", "Vortex", "hlc", outputs="plus minus")
def vortex(d, window=14):
    width = tr(d).rolling(window).sum()
    return tuple(ratio(x.abs().rolling(window).sum(), width)
                 for x in (d.high-d.low.shift(), d.low-d.high.shift()))
