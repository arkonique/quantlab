from ..base import Indicator, IndicatorType, smooth, true_range
import pandas as pd
import numpy as np


class ATS(Indicator):
    """
    ATR Trailing Stops (ATS)

    Idea:
        Build trailing stop lines using ATR:
          base_long  = src - mult * ATR
          base_short = src + mult * ATR

        Then "trail" them:
          long[i]  = max(base_long[i],  long[i-1])  if close[i] >  long[i-1]  else base_long[i]
          short[i] = min(base_short[i], short[i-1]) if close[i] < short[i-1] else base_short[i]

        'active' is the stop currently in effect:
          - if close >= short[i-1] -> use long[i]  (long regime)
          - if close <= long[i-1]  -> use short[i] (short regime)
          - else keep previous regime

    Params:
        atr_window (int): ATR lookback (default 14)
        mult (float): ATR multiplier (default 3.0)
        source (str): price column for offset ('close' by default)
        high_col/low_col/close_col: OHLC column names
        min_periods (int|None): bars required before emitting values (default = atr_window)
    """
    category = "volatility"
    slug = "ats"
    name = "ATR Trailing Stops"
    indicator_type = IndicatorType.LINE
    plot_row = 0  # typically plotted on price chart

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

    def required_columns(self):
        need = [self.high_col, self.low_col, self.close_col]
        if self.source not in need:
            need.append(self.source)
        return need

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        h = df[self.high_col].astype(float)
        l = df[self.low_col].astype(float)
        c = df[self.close_col].astype(float)
        src = df[self.source].astype(float)

        atr = smooth(true_range(h,l,c), self.atr_window, "rma")

        base_long = (src - self.mult * atr).to_numpy()
        base_short = (src + self.mult * atr).to_numpy()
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
