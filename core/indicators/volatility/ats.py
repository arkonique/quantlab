from .._study import ATROverlay
import pandas as pd
import numpy as np


class ATS(ATROverlay):
    """Trail the source at a multiple of Wilder ATR. Long stops rise until
    crossed, short stops fall until crossed. The active line switches when
    the close reaches the opposite stop from the previous bar."""
    slug = "ats"
    name = "ATR Trailing Stops"

    def __init__(
        self,
        atr_window: int = 14,
        mult: float = 3.0,
        source: str = "close",
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        min_periods: int | None = None,
    ):
        if atr_window <= 0:
            raise ValueError("atr_window must be > 0")
        if mult <= 0:
            raise ValueError("mult must be > 0")

        self.atr_window = int(atr_window)
        self.mult = float(mult)
        self.source = source
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.min_periods = atr_window if min_periods is None else int(min_periods)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        c, src, atr = self.inputs(df)
        width = self.mult * atr
        base_long = (src - width).to_numpy()
        base_short = (src + width).to_numpy()
        price = c.to_numpy()
        long_ts, short_ts, active = np.full((3,len(df)), np.nan)
        first = atr.first_valid_index()
        if first is not None:
            start = df.index.get_loc(first)
            long_ts[start], short_ts[start] = base_long[start], base_short[start]
            active[start] = long_ts[start] if price[start] >= short_ts[start] else short_ts[start]
            for i in range(start+1, len(df)):
                p, low, high = price[i], long_ts[i-1], short_ts[i-1]
                long_ts[i] = max(base_long[i], low) if p > low else base_long[i]
                short_ts[i] = min(base_short[i], high) if p < high else base_short[i]
                if p >= high:
                    is_long = True
                elif p <= low:
                    is_long = False
                elif np.isfinite(active[i-1]):
                    is_long = abs(active[i-1]-low) < abs(active[i-1]-high)
                else:
                    is_long = p-long_ts[i] < short_ts[i]-p
                active[i] = long_ts[i] if is_long else short_ts[i]
        out = pd.DataFrame({"long":long_ts,"short":short_ts,"active":active}, index=df.index)
        if self.min_periods and self.min_periods > 0:
            out = out.where(c.notna().cumsum() >= self.min_periods)
        return out
