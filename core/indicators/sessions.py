"""Intraday studies use the calendar dates of the normalized bar index."""
import numpy as np

from ._study import ratio, study, typical


def _day(d):
    return d.index.normalize()


@study("intraday", "Daily VWAP", "hlcv", overlay=True)
def dvwap(d):
    """Cumulative typical price weighted by volume. Reset each calendar date in the data."""
    day = _day(d)
    return ratio((typical(d)*d.volume).groupby(day).cumsum(), d.volume.groupby(day).cumsum())


@study("intraday", "Daily VWAP deviation (%)", "hlcv")
def vwapdist(d):
    avg = dvwap(d)
    return 100*ratio(d.close-avg, avg)


@study("intraday", "Opening range", "hl", overlay=True, outputs="high low")
def orb(d, window=3):
    """High and low of the first window bars of each date. Hidden until that range is complete."""
    day = _day(d)
    count = d.groupby(day).cumcount()+1
    return tuple(x.where(count == window).groupby(day).ffill() for x in (
        d.high.groupby(day).cummax(), d.low.groupby(day).cummin()))


@study("intraday", "Day to date levels", "ohl", overlay=True, outputs="open high low")
def daylevels(d):
    day = _day(d)
    return (d.open.groupby(day).transform("first"), d.high.groupby(day).cummax(),
            d.low.groupby(day).cummin())


@study("intraday", "Previous day levels", "ohlc", overlay=True, outputs="open high low close")
def prevday(d):
    return _previous(d, _day(d))


@study("intraday", "Previous week levels", "ohlc", overlay=True, outputs="open high low close")
def prevweek(d):
    return _previous(d, d.index.to_period("W"))


@study("intraday", "Previous month levels", "ohlc", overlay=True, outputs="open high low close")
def prevmonth(d):
    return _previous(d, d.index.to_period("M"))


def _previous(d, key):
    groups = d.groupby(key).agg({"open":"first","high":"max","low":"min","close":"last"})
    bars = groups.shift().reindex(key)
    bars.index = d.index
    return (bars.open, bars.high, bars.low, bars.close)


@study("intraday", "Day opening gap (%)", "oc")
def daygap(d):
    day = _day(d)
    prior = d.close.groupby(day).last().shift().reindex(day)
    prior.index = d.index
    return 100*(d.open.groupby(day).transform("first")/prior-1)


@study("intraday", "Return from daily open (%)", "oc")
def fromopen(d):
    return 100*(d.close/d.open.groupby(_day(d)).transform("first")-1)


@study("intraday", "Cumulative daily volume", "v")
def dayvol(d):
    return d.volume.groupby(_day(d)).cumsum()


@study("intraday", "Same-time relative volume", "v")
def todvol(d, window=10):
    """Bar volume divided by the mean of the previous window observations at this clock time."""
    clock = d.index - _day(d)
    avg = d.volume.groupby(clock).transform(lambda x: x.shift().rolling(window).mean())
    return ratio(d.volume, avg)


@study("intraday", "Position in today's range", "hlc")
def daypos(d):
    day = _day(d)
    hi, lo = d.high.groupby(day).cummax(), d.low.groupby(day).cummin()
    return ratio(d.close-lo, hi-lo)


@study("intraday", "Signed daily volume proxy", "ocv")
def dayflow(d):
    """Cumulative volume signed by candle body. This does not measure aggressor-side trades."""
    return (np.sign(d.close-d.open)*d.volume).groupby(_day(d)).cumsum()
