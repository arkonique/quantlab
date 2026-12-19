"""Depth snapshots, sweep estimates, trade tape and bar volume profiles."""
import re
import numpy as np
import pandas as pd
from .data import get_json


def profile(bars, bins=24, tape=None, *, low=None, high=None, window=None, book=None):
    """Volume at price from prints, estimated bar overlap, or explicitly requested depth."""
    if type(bins) is not int or not 1 <= bins <= 500:
        raise ValueError("Use 1..500 bins")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("window must be a positive number of bars or trades")
    if any(x is not None and (type(x) not in (int,float) or not np.isfinite(x) or x < 0)
           for x in (low, high)):
        raise ValueError("Use numeric prices, for example low=95 high=105")
    if book is not None:
        if window is not None or tape is not None:
            raise ValueError("A book is a single snapshot. Omit window and tape")
        depth = pd.concat(book.sides.values())
        lower = upper = depth.index.to_numpy(float)
        weight = depth.to_numpy(float)
        source = "Resting depth | "+book.source
    elif tape is not None:
        data = tape.tail(window) if window else tape
        lower = upper = data.price.to_numpy(float)
        weight = data.size_shares.to_numpy(float)
        source = "Trade tape | "+tape.attrs.get("source","file")
    else:
        data = bars.tail(window) if window else bars
        lower, upper = data.low.to_numpy(float), data.high.to_numpy(float)
        weight = data.volume.to_numpy(float)
        source = "Bar estimate"
    if not len(weight) or weight.sum() <= 0:
        raise ValueError("Volume data required")
    lo = float(lower.min()) if low is None else low
    hi = float(upper.max()) if high is None else high
    if lo == hi and low is None and high is None:
        # All observations at one price. Keep the exact POC.
        edges = np.array([lo, hi])
        counts = np.array([weight.sum()])
    else:
        if hi <= lo:
            raise ValueError("Use low < high and a range overlapping the data")
        edges = np.linspace(lo, hi, bins+1)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("Price range too narrow for that many bins")
        point = upper == lower
        counts = np.histogram(lower[point], bins=edges, weights=weight[point])[0]
        # Allocate by overlap, leaving volume outside the requested range out.
        # Difference array for full interior rows keeps work independent of bar span.
        mask = ~point & (upper > lo) & (lower < hi)
        if mask.any():
            a, b = lower[mask], upper[mask]
            density = weight[mask]/(b-a)
            a, b = np.maximum(a,lo), np.minimum(b,hi)
            first = edges.searchsorted(a,side="right")-1
            last = edges.searchsorted(b,side="left")-1
            np.add.at(counts, first, density*(np.minimum(b,edges[first+1])-a))
            split = last > first
            np.add.at(counts, last[split], (density*(b-edges[last]))[split])
            full = last > first+1
            diff = np.zeros(bins)
            np.add.at(diff, first[full]+1, density[full])
            np.add.at(diff, last[full], -density[full])
            counts += np.maximum(diff.cumsum(),0)*np.diff(edges)
    if counts.sum() <= 0:
        raise ValueError("No volume in that price range. Widen the range or change source")
    result = pd.Series(counts, index=(edges[1:]+edges[:-1])/2,
                       name="depth" if book is not None else "volume")
    result.attrs.update(source=source, low=lo, high=hi, observations=len(weight))
    if book is None:
        # Prefer the middle of the range on ties, then the lower row.
        tied = np.flatnonzero(np.isclose(counts, counts.max(), rtol=1e-12, atol=0))
        best = min(tied, key=lambda i: abs(2*i+1-len(counts)))
        result.attrs["poc"] = float(result.index[best])
    return result


def profile_args(args, options):
    """One positional value means bins. Two prices mean low/high, optionally followed by bins."""
    from .studies import parse_value
    params = {}
    values = []
    for arg in args:
        if isinstance(arg,str) and "=" in arg:
            k,v = arg.split("=",1)
            if k in options:
                raise ValueError(f"Repeated option {k}")
            options[k] = parse_value(v)
        elif isinstance(arg,str) and arg.lower() in ("vl","vr"):
            if "panel" in options:
                raise ValueError("Repeated panel option")
            options["panel"] = arg.lower()
        else:
            values.append(parse_value(arg))
    if len(values)>3:
        raise ValueError("Use [bins] or LOW HIGH [bins] and panel=vl or panel=vr")
    if len(values)==1:
        params["bins"] = values[0]
    elif values:
        params.update(zip(("low","high","bins"),values))
    for k,v in options.items():
        key = k.lower()
        if key not in ("bins","low","high","window","panel","source") or key in params:
            raise ValueError(f"Unknown or repeated option '{k}'. Use bins, low, high, window, panel or source")
        params[key] = v.lower() if isinstance(v,str) else v
    return params


def trades(path):
    return classified_trades(pd.read_csv(path))


def classified_trades(frame):
    df = frame.rename(columns={"size":"size_shares"}).copy()
    df.side = df.side.str.lower()
    values = df[["price","size_shares"]].astype(float)
    if (df.empty or not df.side.isin(["buy","sell"]).all() or
            not np.isfinite(values).all().all() or (values<=0).any().any()):
        raise ValueError("Expected price,size,side with buy/sell aggressor")
    df["price"],df["size_shares"] = values.price,values.size_shares
    df["delta"] = np.where(df.side=="buy",df.size_shares,-df.size_shares)
    return df


class Book:
    def __init__(self, data):
        self.source = "snapshot"
        self.time = None
        self.sides = {}
        for side in ("bid","ask"):
            d = data.loc[data.side.str.lower()==side,["price","size"]].astype(float)
            if d.empty or not np.isfinite(d).all().all() or (d<=0).any().any():
                raise ValueError("Need positive prices and sizes on both sides")
            self.sides[side] = d.groupby("price")["size"].sum().sort_index(ascending=side=="ask")
        self.bid, self.ask = [v.index[0] for v in self.sides.values()]
        if self.bid > self.ask:
            raise ValueError("Crossed snapshot")

    @classmethod
    def coinbase(cls, product):
        if not re.fullmatch("[A-Z0-9]+-[A-Z0-9]+",product):
            raise ValueError("Use a product such as BTC-USD")
        raw = get_json(f"https://api.exchange.coinbase.com/products/{product}/book", {"level":2})
        book = cls(pd.DataFrame([(s,p,q) for s in ("bid","ask") for p,q,*_ in raw[s+"s"]],
                                columns=["side","price","size"]))

        book.source = "coinbase"
        book.time = raw.get("time") or str(pd.Timestamp.now(tz="UTC"))
        return book

    def quote(self):
        return dict(bid=self.bid,ask=self.ask,bid_size=self.sides["bid"].iloc[0],
                    ask_size=self.sides["ask"].iloc[0],time=str(self.time))

    def summary(self, levels=5):
        if levels<1:
            raise ValueError("Depth must be positive")
        b,a = [v.iloc[:levels].sum() for v in self.sides.values()]
        return dict(bid=self.bid,ask=self.ask,spread=self.ask-self.bid,mid=(self.ask+self.bid)/2,
                    bid_depth=b,ask_depth=a,imbalance=(b-a)/(b+a))

    def sweep(self,side,qty):
        if side not in ("buy","sell") or qty<=0 or not np.isfinite(qty):
            raise ValueError("Expected buy/sell and positive size")
        book = self.sides["ask" if side=="buy" else "bid"]
        fills = np.minimum(book,(qty-book.cumsum().shift(fill_value=0)).clip(lower=0))
        filled = float(fills.sum())
        avg = float(book.index.to_numpy()@fills.values)/filled
        return dict(filled=filled,unfilled=max(0,qty-filled),vwap=avg,
                    impact_per_unit=abs(avg-book.index[0]),levels=int((fills>0).sum()))
