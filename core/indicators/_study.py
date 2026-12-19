"""Register a pure bar calculation with the same API as a class-based Indicator."""
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .base import Indicator, IndicatorType, true_range, smooth


class PriceTrend(Indicator):
    """A trend overlay calculated from one price series."""
    category = "trend"
    plot_row = 0

    def __init__(self, window: int = 20, column: str = "close"):
        self.window = int(window)
        self.column = column

    def required_columns(self):
        return [self.column]


def study(category, title, fields="c", *, overlay=False, outputs="", signal=False):
    """The function's first argument is the frame. All other arguments are public."""
    def decorate(func):
        sig = inspect.signature(func)
        public = sig.replace(parameters=list(sig.parameters.values())[1:])
        columns = dict(o="open", h="high", l="low", c="close", v="volume")
        required = tuple(columns[k] for k in fields)

        class Calculation(Indicator):
            slug = func.__name__
            name = title
            plot_row = 0 if overlay else 1
            indicator_type = (IndicatorType.SIGNAL if signal else
                              IndicatorType.BANDS if overlay and outputs else IndicatorType.LINE)
            __signature__ = public
            description = inspect.getdoc(func) or title
            suffixes = tuple(outputs.split())

            def __init__(self, *args, **kwargs):
                bound = public.bind(*args, **kwargs)
                bound.apply_defaults()
                self.options = bound.arguments
                for key, value in self.options.items():
                    default = public.parameters[key].default
                    if type(default) is int:
                        minimum = 0 if key in ("skip", "shift") else 1
                        if type(value) is not int or not minimum <= value <= 100000:
                            raise ValueError(f"{key} must be a whole number from {minimum} to 100000")
                    elif type(default) is float:
                        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                            raise ValueError(f"{key} must be a positive finite number")
                if "fast" in self.options and self.options["fast"] >= self.options["slow"]:
                    raise ValueError("fast must be shorter than slow")

            def required_columns(self):
                return required

            def compute(self, df):
                if isinstance(df, dict):  # permutation batch, one column per path
                    return func(SimpleNamespace(**df), **self.options)
                values = func(df, **self.options)
                if self.suffixes:
                    return pd.DataFrame(dict(zip(self.suffixes, values, strict=True)), index=df.index)
                return values.rename(self.slug)

        Calculation.category = category
        Calculation.__name__ = func.__name__.upper()
        return func
    return decorate


class ATROverlay(Indicator):
    """Share the same true range and smoothing for channels and stops."""
    category = "volatility"
    plot_row = 0

    def required_columns(self):
        cols = [self.high_col, self.low_col, self.close_col]
        if self.source not in cols:
            cols.append(self.source)
        return cols

    def inputs(self, df):
        high, low, close = (df[k].astype(float) for k in (self.high_col, self.low_col, self.close_col))
        src = close if self.source == self.close_col else df[self.source].astype(float)
        return close, src, smooth(true_range(high, low, close), self.atr_window, "rma")


def rolling(series, n, reduce):
    """Reduce complete trailing windows in bounded blocks, leaving gaps as NaN."""
    x = series.to_numpy(dtype=float, na_value=np.nan)
    out = np.full(len(x), np.nan)
    if 0 < n <= len(x):
        windows = np.lib.stride_tricks.sliding_window_view(x, n)
        complete = np.isfinite(x).all()
        step = max(1, 262144 // n)
        for start in range(0, len(windows), step):
            rows = windows[start:start+step]
            dst = out[start+n-1:start+n-1+len(rows)]
            if complete or (valid := np.isfinite(rows).all(axis=1)).all():
                dst[:] = reduce(rows)
            elif valid.any():
                dst[valid] = reduce(rows[valid])
    return pd.Series(out, index=series.index)


def ratio(a, b):
    return a / b.where(b != 0)


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x, n):
    """Start the recurrence at the arithmetic mean of the first n valid values."""
    start = x.first_valid_index()
    if start is None:
        return x * np.nan
    i = x.index.get_loc(start) + n - 1
    seed = x.astype(float).copy()
    seed.iloc[:i] = np.nan
    if i < len(x):
        seed.iloc[i] = x.iloc[i-n+1:i+1].mean()
    return seed.ewm(alpha=1/n, adjust=False).mean()


def tr(d):
    return true_range(d.high, d.low, d.close)


def typical(d):
    return (d.high + d.low + d.close) / 3


def bounds(d, n):
    return d.high.rolling(n).max(), d.low.rolling(n).min()


def ret(x, n=1):
    return x.pct_change(n, fill_method=None)
