from .._study import PriceTrend, rolling
import pandas as pd
import numpy as np


def weighted(series, weights, divisor=None):
    """Full trailing windows. Keep missing observations in the window as gaps."""
    result = rolling(series, len(weights), lambda x: (x[:,None,:] @ weights)[:,0])
    return result if divisor is None else result / divisor


class WMA(PriceTrend):
    slug = "wma"
    name = "Weighted Moving Average"

    @staticmethod
    def _wma(series, window):
        if window < 0:
            raise ValueError("window must be nonnegative")
        weights = np.arange(1, window + 1, dtype=float)
        return weighted(series, weights, weights.sum())

    def compute(self, df: pd.DataFrame) -> pd.Series:
        out = self._wma(df[self.column], self.window)
        out.name = f"WMA({self.window})"
        return out
