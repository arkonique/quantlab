"""Depth snapshots, sweep estimates, trade tape and bar volume profiles."""
import re
import numpy as np
import pandas as pd
from .data import get_json


def profile(bars, bins=24, tape=None):
    if not 1 <= bins <= 500:
        raise ValueError("Use 1..500 bins")
    if tape is None:
        price = (bars.high + bars.low + bars.close) / 3
        volume = bars.volume
    else:
        price,volume = tape.price,tape.size_shares
    if volume.sum() <= 0:
        raise ValueError("Volume data required")
    counts, edges = np.histogram(price,bins=bins,weights=volume)
    return pd.Series(counts,index=(edges[:-1]+edges[1:])/2,name="volume")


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
