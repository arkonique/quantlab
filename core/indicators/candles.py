"""Geometric candle screens. Confirm the surrounding trend separately."""
import numpy as np

from ._study import study


def _pattern(title):
    return study("candles", title, "ohlc", signal=True)


def _signal(positive, negative=None, bars=1):
    x = positive.astype(float)
    if negative is not None:
        x -= negative.astype(float)
    x.iloc[:bars-1] = np.nan
    return x


def _body(d):
    return (d.close-d.open).abs()


def _top(d):
    return np.maximum(d.close,d.open)


def _bottom(d):
    return np.minimum(d.close,d.open)


def _width(d):
    return d.high-d.low


@_pattern("Doji")
def doji(d, fraction=.1):
    """Body at most fraction of the high-low range."""
    return _signal(_body(d)<=fraction*_width(d))


@_pattern("Dragonfly doji")
def dragonfly(d):
    return _signal((_bottom(d)>=d.high-.1*_width(d)) & (_width(d)>0))


@_pattern("Gravestone doji")
def gravestone(d):
    return _signal((_top(d)<=d.low+.1*_width(d)) & (_width(d)>0))


@_pattern("Long-legged doji")
def longdoji(d):
    w = _width(d)
    return _signal((_body(d)<=.1*w) & (d.high-_top(d)>.3*w) & (_bottom(d)-d.low>.3*w))


@_pattern("Spinning top")
def spinning(d):
    body = _body(d)
    return _signal((body>.1*_width(d)) & (d.high-_top(d)>body) & (_bottom(d)-d.low>body))


@_pattern("Marubozu")
def marubozu(d, fraction=.95):
    """Signed candle with a body covering at least fraction of its range."""
    big = _body(d)>=fraction*_width(d)
    return _signal(big & (d.close>d.open), big & (d.close<d.open))


@_pattern("Hammer shape")
def hammer(d):
    """Lower wick at least twice the body, upper wick at most 10% of range. No trend filter."""
    body = _body(d)
    return _signal((body>.1*_width(d)) & (_bottom(d)-d.low>=2*body) & (d.high-_top(d)<=.1*_width(d)))


@_pattern("Inverted hammer shape")
def invhammer(d):
    body = _body(d)
    return _signal((body>.1*_width(d)) & (d.high-_top(d)>=2*body) & (_bottom(d)-d.low<=.1*_width(d)))


@_pattern("Shooting star")
def shootingstar(d):
    """Inverted hammer after three rising closes."""
    up = (d.close.diff()>0).shift().rolling(3).sum()
    return _signal((invhammer(d)==1) & (up==3),bars=5).mul(-1)


@_pattern("Hanging man")
def hangingman(d):
    """Hammer shape after three rising closes."""
    up = (d.close.diff()>0).shift().rolling(3).sum()
    return _signal((hammer(d)==1) & (up==3),bars=5).mul(-1)


@_pattern("Engulfing")
def engulfing(d):
    """Opposite colors. Today's larger body covers the entire previous body."""
    covers = ((_top(d)>=_top(d).shift()) & (_bottom(d)<=_bottom(d).shift())
              & (_body(d)>_body(d).shift()))
    body = d.close-d.open
    return _signal(covers & (body>0) & (body.shift()<0), covers & (body<0) & (body.shift()>0),2)


@_pattern("Harami")
def harami(d):
    inside = (_top(d)<_top(d).shift()) & (_bottom(d)>_bottom(d).shift())
    body = d.close-d.open
    return _signal(inside & (body>0) & (body.shift()<0), inside & (body<0) & (body.shift()>0),2)


@_pattern("Harami cross")
def haramicross(d):
    inside = (_top(d)<_top(d).shift()) & (_bottom(d)>_bottom(d).shift()) & (doji(d)==1)
    prev = (d.close-d.open).shift()
    return _signal(inside & (prev<0),inside & (prev>0),2)


@_pattern("Inside bar")
def inside(d):
    return _signal((d.high<d.high.shift()) & (d.low>d.low.shift()),bars=2)


@_pattern("Outside bar")
def outside(d):
    return _signal((d.high>d.high.shift()) & (d.low<d.low.shift()),bars=2)


@_pattern("Rising or falling window")
def windowgap(d):
    return _signal(d.low>d.high.shift(),d.high<d.low.shift(),2)


@_pattern("Piercing line")
def piercing(d):
    mid = ((d.open+d.close)/2).shift()
    return _signal((d.close.shift()<d.open.shift()) & (d.open<d.low.shift())
                   & (d.close>mid) & (d.close<d.open.shift()),bars=2)


@_pattern("Dark cloud cover")
def darkcloud(d):
    mid = ((d.open+d.close)/2).shift()
    return -_signal((d.close.shift()>d.open.shift()) & (d.open>d.high.shift())
                    & (d.close<mid) & (d.close>d.open.shift()),bars=2)


@_pattern("Morning or evening star")
def star(d):
    """Small middle body gaps beyond the first body. Third close recovers its midpoint."""
    body = d.close-d.open
    mid = ((d.open+d.close)/2).shift(2)
    small = body.shift().abs()<.5*body.shift(2).abs()
    bull = (body.shift(2)<0) & (_top(d).shift()<d.close.shift(2)) & (body>0) & (d.close>mid)
    bear = (body.shift(2)>0) & (_bottom(d).shift()>d.close.shift(2)) & (body<0) & (d.close<mid)
    return _signal(small & bull,small & bear,3)


@_pattern("Three white soldiers")
def soldiers(d):
    bull = (d.close>d.open) & (d.high-d.close<=.25*_width(d))
    step = (d.close>d.close.shift()) & (d.open>=d.open.shift()) & (d.open<=d.close.shift())
    return _signal((bull.rolling(3).sum()==3) & (step.rolling(2).sum()==2),bars=3)


@_pattern("Three black crows")
def crows(d):
    bear = (d.close<d.open) & (d.close-d.low<=.25*_width(d))
    step = (d.close<d.close.shift()) & (d.open<=d.open.shift()) & (d.open>=d.close.shift())
    return -_signal((bear.rolling(3).sum()==3) & (step.rolling(2).sum()==2),bars=3)


@_pattern("Three inside up or down")
def threeinside(d):
    last = harami(d).shift()
    return _signal((last==1) & (d.close>d.open.shift(2)), (last==-1) & (d.close<d.open.shift(2)),3)


@_pattern("Three outside up or down")
def threeoutside(d):
    last = engulfing(d).shift()
    return _signal((last==1) & (d.close>d.close.shift()),(last==-1) & (d.close<d.close.shift()),3)


@_pattern("Abandoned baby")
def abandoned(d):
    small = doji(d).shift()==1
    bottom = (d.high.shift()<d.low.shift(2)) & (d.high.shift()<d.low)
    top = (d.low.shift()>d.high.shift(2)) & (d.low.shift()>d.high)
    x = d.close-d.open
    return _signal(small & bottom & (x.shift(2)<0) & (x>0), small & top & (x.shift(2)>0) & (x<0),3)


@_pattern("Tweezer top or bottom")
def tweezer(d, tolerance=.02):
    """Opposite bodies with lows or highs matching within a fraction of the prior range."""
    margin = tolerance*_width(d).shift()
    body = d.close-d.open
    return _signal((d.low.diff().abs()<=margin) & (body>0) & (body.shift()<0),
                   (d.high.diff().abs()<=margin) & (body<0) & (body.shift()>0),2)
