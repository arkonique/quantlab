from .._study import PriceTrend
import pandas as pd
import numpy as np
from math import isnan


class KAMA(PriceTrend):
    """Perry Kaufman's adaptive average.
    Divide absolute net movement by total absolute movement over er_window.
    Use that ratio to interpolate between slow and fast EMA rates, then
    square the rate. Seed with the first usable window's mean."""
    slug = "kama"
    name = "Kaufman Adaptive Moving Average"

    def __init__(
        self,
        er_window: int = 10,
        fast_window: int = 2,
        slow_window: int = 30,
        column: str = "close",
        min_periods: int | None = None,
    ):
        if er_window <= 0:
            raise ValueError("er_window must be > 0")
        if fast_window <= 0 or slow_window <= 0:
            raise ValueError("fast_window and slow_window must be > 0")

        self.er_window = int(er_window)
        self.fast_window = int(fast_window)
        self.slow_window = int(slow_window)
        self.column = column
        self.min_periods = er_window if min_periods is None else int(min_periods)

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n = self.er_window
        s = df[self.column].astype(float)

        # Efficiency Ratio (ER)
        change = (s - s.shift(n)).abs()
        volatility = s.diff().abs().rolling(window=n, min_periods=n).sum()
        er = change / volatility
        er = er.clip(lower=0, upper=1)

        # Smoothing constant SC_t
        fast_sc = 2 / (self.fast_window + 1)
        slow_sc = 2 / (self.slow_window + 1)
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

        # Carry the last valid average across gaps without rescanning the gap.
        values = np.full(len(s), np.nan)
        first = sc.first_valid_index()
        if first is not None:
            i = s.index.get_loc(first)
            prev = values[i] = float(s.iloc[i-n+1:i+1].mean())
            for j, (price, rate) in enumerate(zip(s.to_numpy()[i+1:].tolist(), sc.to_numpy()[i+1:].tolist()), i+1):
                if not (isnan(rate) or isnan(price)):
                    prev += rate * (price - prev)
                    values[j] = prev
            if self.min_periods > 0:
                values[s.notna().to_numpy().cumsum() < self.min_periods] = np.nan
        return pd.Series(values, index=s.index, name=f"KAMA({n},{self.fast_window},{self.slow_window})")
