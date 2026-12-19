from ..base import Indicator
import pandas as pd
import numpy as np


def weighted(series, weights, divisor=None):
    """Full trailing windows. Keep missing observations in the window as gaps."""
    x = series.to_numpy(dtype=float, na_value=np.nan)
    size = len(weights)
    out = np.full(len(x), np.nan)
    if size and size <= len(x):
        if np.isinf(x).any():
            x = np.where(np.isfinite(x), x, np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(x, size)
        # A batch of one-row matrix products follows the same order as np.dot.
        out[size-1:] = (windows[:,None,:] @ weights)[:,0]
        if divisor is not None:
            out[size-1:] /= divisor
    return pd.Series(out, index=series.index)


class WMA(Indicator):
    category = "trend"
    slug = "wma"
    name = "Weighted Moving Average"
    plot_row = 0

    def __init__(self, window: int = 20, column: str = "close"):
        self.window = int(window)
        self.column = column

    def required_columns(self):
        return [self.column]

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
