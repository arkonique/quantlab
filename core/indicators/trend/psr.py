from ..base import Indicator, IndicatorType
import pandas as pd
import numpy as np


class PSR(Indicator):
    """
    Parabolic SAR (Stop and Reverse) — Welles Wilder.

    Parameters:
        step (float): AF (acceleration factor) increment per new extreme point. Default 0.02
        max_af (float): AF cap. Default 0.2
        start (str): 'auto' | 'long' | 'short'  (initial trend detection)
        high_col, low_col: columns for highs/lows
        min_periods (int|None): bars required before emitting SAR (default 2)

    Notes:
        - Uptrend update:  SAR_{t} = SAR_{t-1} + AF * (EP - SAR_{t-1}),  EP = highest high
          Bound: SAR_t <= min(low_{t-1}, low_{t-2})
          Reverse to downtrend if low_t < SAR_t; on reversal SAR_t := prior EP
        - Downtrend update: SAR_{t} = SAR_{t-1} + AF * (EP - SAR_{t-1}),  EP = lowest low
          Bound: SAR_t >= max(high_{t-1}, high_{t-2})
          Reverse to uptrend if high_t > SAR_t; on reversal SAR_t := prior EP
    """
    category = "trend"
    slug = "psr"
    name = "Parabolic SAR"
    indicator_type = IndicatorType.LINE
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        step: float = 0.02,
        max_af: float = 0.2,
        start: str = "auto",      # 'auto' | 'long' | 'short'
        high_col: str = "high",
        low_col: str = "low",
        min_periods: int | None = 2,
    ):
        if step <= 0 or max_af <= 0:
            raise ValueError("step and max_af must be positive.")
        if start not in {"auto", "long", "short"}:
            raise ValueError("start must be one of {'auto','long','short'}.")

        self.step = float(step)
        self.max_af = float(max_af)
        self.start = start
        self.high_col = high_col
        self.low_col = low_col
        self.min_periods = int(min_periods) if min_periods is not None else None

    def required_columns(self):
        return [self.high_col, self.low_col]

    def _detect_initial_trend(self, h: pd.Series, l: pd.Series) -> tuple[int, bool]:
        """
        Returns:
            start_idx (int): index position to start SAR updates
            uptrend (bool): True if initial trend is up
        """
        n = len(h)
        if self.start == "long":
            return 1, True
        if self.start == "short":
            return 1, False

        high, low = h.to_numpy(), l.to_numpy()
        up = (high[1:] > high[:-1]) & (low[1:] >= low[:-1])
        down = (low[1:] < low[:-1]) & (high[1:] <= high[:-1])
        positions = np.flatnonzero(up | down)
        return (int(positions[0])+1, bool(up[positions[0]])) if len(positions) else (n, True)

    def compute(self, df: pd.DataFrame) -> pd.Series:
        h, l = (df[c].astype(float) for c in self.required_columns())
        n = len(df)
        sar = np.full(n, np.nan)
        start, up = self._detect_initial_trend(h, l) if n >= 2 else (n, True)
        if start < n:
            high, low = h.tolist(), l.tolist()
            ep = float(h.iloc[:start+1].max() if up else l.iloc[:start+1].min())
            value = sar[start] = low[start-1] if up else high[start-1]
            af = self.step
            for i in range(start+1, n):
                candidate = value + af * (ep - value)
                # Bound the stop by the last two bars before checking for reversal.
                if up:
                    candidate = min(candidate, low[i-1], low[i-2])
                else:
                    candidate = max(candidate, high[i-1], high[i-2])
                if (low[i] < candidate if up else high[i] > candidate):
                    up = not up
                    value, ep, af = ep, high[i] if up else low[i], self.step
                else:
                    value = candidate
                    if (high[i] > ep if up else low[i] < ep):
                        ep = high[i] if up else low[i]
                        af = min(af + self.step, self.max_af)
                sar[i] = value
        if self.min_periods and self.min_periods > 1:
            sar[:self.min_periods-1] = np.nan
        return pd.Series(sar, index=df.index, name="Parabolic SAR")
