"""Rolling regression, descriptive statistics and downside risk."""
import numpy as np

from ._study import ratio, ret, rolling, study


def _slope(x, n):
    if n < 2:
        raise ValueError("Regression needs a window of at least 2")
    weights = np.arange(n)-(n-1)/2
    weights /= weights @ weights
    return rolling(x,n,lambda y: ((y-y[:,:1])[:,None,:] @ weights)[:,0])


@study("statistics", "Regression slope per bar")
def slope(d, window=20):
    return _slope(d.close, window)


@study("statistics", "Regression intercept", overlay=True)
def intercept(d, window=20):
    return d.close.rolling(window).mean() - slope(d, window)*(window-1)/2


@study("statistics", "Regression angle (degrees)")
def angle(d, window=20):
    return np.degrees(np.arctan(slope(d, window)))


@study("trend", "Linear regression endpoint", overlay=True)
def linreg(d, window=20):
    return d.close.rolling(window).mean() + slope(d, window)*(window-1)/2


@study("trend", "Time series forecast", overlay=True)
def tsf(d, window=20):
    """Next bar's fitted value, recorded at the time the forecast is made."""
    return d.close.rolling(window).mean() + slope(d, window)*(window+1)/2


@study("statistics", "Regression R squared")
def rsquared(d, window=20):
    return ratio(slope(d, window)**2*((window**2-1)/12),
                 d.close.rolling(window).var(ddof=0)).clip(0,1)


@study("statistics", "Regression standard error")
def stderr(d, window=20):
    if window < 3:
        raise ValueError("Standard error needs at least three bars")
    residual = d.close.rolling(window).var(ddof=0)-slope(d, window)**2*(window**2-1)/12
    return np.sqrt(residual.clip(lower=0)*window/(window-2))


@study("statistics", "Price percentile rank")
def rank(d, window=60):
    return d.close.rolling(window).rank(pct=True)


@study("statistics", "Return autocorrelation")
def autocorr(d, window=60, lag=1):
    x = ret(d.close)
    return x.rolling(window).corr(x.shift(lag))


@study("statistics", "Price-volume correlation", "cv")
def pvcorr(d, window=20):
    return d.close.rolling(window).corr(d.volume)


@study("statistics", "Return skewness")
def skew(d, window=60):
    return ret(d.close).rolling(window).skew()


@study("statistics", "Return excess kurtosis")
def kurtosis(d, window=60):
    return ret(d.close).rolling(window).kurt()


@study("statistics", "Median absolute deviation")
def mad(d, window=20):
    return rolling(d.close,window,lambda x: np.median(abs(x-np.median(x,axis=1,keepdims=True)),axis=1))


@study("statistics", "Robust median z-score")
def robustz(d, window=20):
    return ratio(d.close-d.close.rolling(window).median(), 1.4826*mad(d, window))


@study("statistics", "Price quartiles", overlay=True, outputs="q1 median q3")
def quartiles(d, window=20):
    return tuple(d.close.rolling(window).quantile(q) for q in (.25,.5,.75))


@study("statistics", "Log return")
def logret(d, window=1):
    return np.log(d.close).diff(window)


@study("statistics", "Return sign entropy (bits)")
def entropy(d, window=30):
    delta = d.close.diff()
    result = 0
    for sign in (-1, 0, 1):
        p = (np.sign(delta)==sign).where(delta.notna()).rolling(window).mean()
        result -= p*np.log2(p.where(p!=0, 1))
    return result


@study("risk", "Trailing drawdown")
def drawdown(d, window=63):
    """Fractional decline from the highest close in the trailing window."""
    return d.close/d.close.rolling(window).max()-1


@study("risk", "Maximum drawdown")
def maxdd(d, window=63):
    """Worst peak-to-subsequent-trough fractional return entirely within the window."""
    return rolling(d.close,window,lambda x: (x/np.maximum.accumulate(x,axis=1)-1).min(axis=1))


@study("risk", "Bars below the running high")
def underwater(d):
    highs = d.close.eq(d.close.cummax())
    return (~highs).groupby(highs.cumsum()).cumsum()


@study("risk", "Ulcer Index (%)")
def ulcer(d, window=14):
    return 100*np.sqrt(drawdown(d,window).pow(2).rolling(window).mean())


@study("risk", "Annualized downside deviation")
def downside(d, window=63, periods=252):
    return np.sqrt(ret(d.close).clip(upper=0).pow(2).rolling(window).mean()*periods)


@study("risk", "Rolling Sharpe ratio")
def sharpe(d, window=63, periods=252):
    """Annualized mean over sample standard deviation. Assumes a zero cash rate."""
    r = ret(d.close).rolling(window)
    return ratio(r.mean(), r.std()) * np.sqrt(periods)


@study("risk", "Rolling Sortino ratio")
def sortino(d, window=63, periods=252):
    """Annualized arithmetic return over downside deviation, with target zero."""
    return ratio(ret(d.close).rolling(window).mean()*periods, downside(d,window,periods))


@study("risk", "Gain-to-pain ratio")
def gainpain(d, window=63):
    r = ret(d.close)
    return ratio(r.rolling(window).sum(), -r.clip(upper=0).rolling(window).sum())


@study("risk", "Omega ratio")
def omega(d, window=63):
    r = ret(d.close)
    return ratio(r.clip(lower=0).rolling(window).sum(), -r.clip(upper=0).rolling(window).sum())


@study("risk", "Historical value at risk")
def hvar(d, window=100, confidence=.95):
    """Negative lower quantile of one-bar fractional returns. Use confidence between 0 and 1."""
    if confidence >= 1:
        raise ValueError("Use a confidence between zero and one, such as 0.95")
    return -ret(d.close).rolling(window).quantile(1-confidence)


@study("risk", "Historical expected shortfall")
def es(d, window=100, confidence=.95):
    """Mean one-bar loss at or beyond the empirical loss quantile."""
    if confidence >= 1:
        raise ValueError("Use a confidence between zero and one, such as 0.95")
    def tail(x):
        selected = x <= np.quantile(x,1-confidence,axis=1,keepdims=True)
        # Preserve the original summation order, including ties at the cutoff.
        counts = selected.sum(axis=1)
        if counts.min()==counts.max():
            return x[selected].reshape(len(x),-1).mean(axis=1)
        return [row[mask].mean() for row,mask in zip(x,selected)]
    return -rolling(ret(d.close),window,tail)


@study("risk", "Return tail ratio")
def tailratio(d, window=100):
    r = ret(d.close).rolling(window)
    return ratio(r.quantile(.95).abs(), r.quantile(.05).abs())
