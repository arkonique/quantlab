from .._study import PriceTrend
import pandas as pd
import numpy as np
from typing import Literal


class RMA(PriceTrend):
    """Wilder smoothing with alpha = 1/window. Seed with the first
    window's mean (sma) or the first observation (first)."""
    slug = "rma"
    name = "Wilder's Moving Average"

    def __init__(
        self,
        window: int = 14,
        column: str = "close",
        seed: Literal["sma", "first"] = "sma",
    ):
        super().__init__(window, column)
        self.seed = seed

    def _rma_sma_seed(self, s: pd.Series, n: int) -> pd.Series:
        """RMA with SMA(n) seed at index n-1, then recursive Wilder updates."""
        arr = s.to_numpy(dtype=float)
        out = np.full(arr.shape, np.nan, dtype=float)

        if len(arr) < n:
            return pd.Series(out, index=s.index)

        # A missing observation propagates through later recursive values.
        prev = out[n-1] = float(np.nanmean(arr[:n]))
        alpha = 1.0 / n
        for i, price in enumerate(arr[n:].tolist(), n):
            prev += alpha * (price - prev)
            out[i] = prev
        return pd.Series(out, index=s.index)

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n = self.window
        s = df[self.column].astype(float)
        rma = (s.ewm(alpha=1/n, adjust=False).mean() if self.seed == "first"
               else self._rma_sma_seed(s, n))
        rma.name = f"RMA({n})"
        return rma
