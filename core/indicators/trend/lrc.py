from .._study import PriceTrend
from ..base import IndicatorType
import pandas as pd
import numpy as np


class LRC(PriceTrend):
    """Ordinary least squares over bar positions 0 through window - 1.
    Bands extend mult residual standard deviations on either side of the
    fitted endpoint. Use ddof=1 for the sample standard deviation."""
    slug = "lrc"
    name = "Linear Regression Channel"
    indicator_type = IndicatorType.BANDS

    def __init__(
        self,
        window: int = 100,
        column: str = "close",
        mult: float = 2.0,
        ddof: int = 0,
        min_periods: int | None = None,
    ):
        if window <= 1:
            raise ValueError("window must be >= 2")
        super().__init__(window, column)
        self.mult = float(mult)
        self.ddof = int(ddof)
        self.min_periods = window if min_periods is None else int(min_periods)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        prices = df[self.column].to_numpy(dtype=float, na_value=np.nan)
        w = self.window
        mid, width = np.full((2, len(prices)), np.nan)
        if w <= len(prices):
            windows = np.lib.stride_tricks.sliding_window_view(prices, w)
            x = np.arange(w, dtype=float)
            sx = w * (w-1) / 2
            denom = w * (w * (w-1) * (2*w-1) / 6) - sx**2
            # Bound scratch memory and compute residuals directly for nearly flat channels.
            chunk = max(1, 65536 // w)
            for i in range(0, len(windows), chunk):
                y = windows[i:i+chunk]
                total = y.sum(axis=1)
                slope = (w * (y[:,None,:] @ x)[:,0] - sx * total) / denom
                intercept = (total - slope * sx) / w
                rows = slice(i+w-1, i+w-1+len(y))
                mid[rows] = intercept + slope * (w-1)
                residual = y - (intercept[:, None] + slope[:, None] * x)
                width[rows] = self.mult * residual.std(axis=1, ddof=self.ddof)
        if self.min_periods > w:
            mid[df[self.column].notna().to_numpy().cumsum() < self.min_periods] = np.nan
        return pd.DataFrame({"mid":mid,"upper":mid+width,"lower":mid-width}, index=df.index)
