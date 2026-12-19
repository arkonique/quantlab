from ..base import Indicator, IndicatorType, smooth
import pandas as pd


class STO(Indicator):
    """
    Stochastic Oscillator (fast/slow)

    Raw %K_t = 100 * (C_t - LL_n) / (HH_n - LL_n)
      where HH_n = rolling max(High, n), LL_n = rolling min(Low, n)

    Smoothed:
      K  = smooth(%K, k_smooth, method)
      D  = smooth(K,   d_window, method)

    Parameters:
        k_window  (int): lookback for HH/LL (default 14)
        k_smooth  (int): smoothing for %K (1 => fast %K; 3 => slow %K) (default 3)
        d_window  (int): smoothing for %D (default 3)
        method    (str): 'sma' | 'ema' | 'rma' for smoothing (default 'sma')
        high_col  (str): column name for high (default 'high')
        low_col   (str): column name for low  (default 'low')
        close_col (str): column name for close (default 'close')
        min_periods (int|None): bars required before emitting (default: max(k_window, k_smooth, d_window))

    Returns:
        pd.DataFrame with columns:
            'k' : smoothed %K (0..100)
            'd' : %D = smoothed K (0..100)
    """
    category = "momentum"
    slug = "sto"
    name = "Stochastic Oscillator"
    indicator_type = IndicatorType.LINE
    plot_row = 1  # typically plotted below price

    def __init__(
        self,
        k_window: int = 14,
        k_smooth: int = 3,
        d_window: int = 3,
        method: str = "sma",
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        min_periods: int | None = None,
        adjust: bool = False,  # for EMA only
    ):
        if k_window <= 0 or k_smooth <= 0 or d_window <= 0:
            raise ValueError("k_window, k_smooth, and d_window must be > 0")
        if method.lower() not in {"sma", "ema", "rma"}:
            raise ValueError("method must be one of {'sma','ema','rma'}")

        self.k_window = int(k_window)
        self.k_smooth = int(k_smooth)
        self.d_window = int(d_window)
        self.method = method.lower()
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.adjust = bool(adjust)

        default_mp = max(self.k_window, self.k_smooth, self.d_window)
        self.min_periods = default_mp if min_periods is None else int(min_periods)

    def required_columns(self):
        return [self.high_col, self.low_col, self.close_col]

    def _oscillator(self, high, low, price, source):
        bottom = low.rolling(self.k_window).min()
        span = high.rolling(self.k_window).max() - bottom
        raw = (100.0 * (price-bottom)/span).where(span != 0, 0.0).clip(0.0, 100.0)
        k = smooth(raw, self.k_smooth, self.method, self.adjust)
        d = smooth(k, self.d_window, self.method, self.adjust)
        out = pd.DataFrame({"k":k,"d":d}, index=source.index)
        return out.where(source.notna().cumsum() >= self.min_periods) if self.min_periods > 0 else out

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        h, l, c = (df[col].astype(float) for col in self.required_columns())
        return self._oscillator(h, l, c, c)
