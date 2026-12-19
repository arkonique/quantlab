from .._study import PriceTrend
import pandas as pd
import numpy as np
from math import isfinite, isnan


class MGD(PriceTrend):
    """John McGinley's dynamic average.
    Seed the first complete window with its mean or last price.
    Each update divides the price gap by window * (price / average) ** 4."""
    slug = "mgd"
    name = "McGinley Dynamic"

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        min_periods: int | None = None,
        seed: str = "sma",  # 'sma' or 'price'
    ):
        if window <= 0:
            raise ValueError("window must be > 0")
        if seed not in {"sma", "price"}:
            raise ValueError("seed must be 'sma' or 'price'")

        super().__init__(window, column)
        self.min_periods = window if min_periods is None else int(min_periods)
        self.seed = seed

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n = self.window
        s = df[self.column].astype(float)

        # Seed value at first full window
        sma_n = s.rolling(window=n, min_periods=n).mean()
        seed_idx = sma_n.first_valid_index()
        values = np.full(len(s), np.nan)
        if seed_idx is not None:
            start = s.index.get_loc(seed_idx)
            prices = s.tolist()
            prev = values[start] = float(sma_n.loc[seed_idx]) if self.seed == "sma" else prices[start]
            for i in range(start+1, len(s)):
                price = prices[i]
                if isnan(price) or isnan(prev):
                    break
                ratio = price / prev if prev else 1.0
                try:
                    denom = n * ratio**4
                except OverflowError:
                    denom = n
                if denom == 0 or not isfinite(denom):
                    denom = n
                prev += (price-prev) / denom
                values[i] = prev
            if self.min_periods > n:
                values[s.notna().to_numpy().cumsum() < self.min_periods] = np.nan
        return pd.Series(values, index=s.index, name=f"MGD({n})")
