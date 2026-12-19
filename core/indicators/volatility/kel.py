from .._study import ATROverlay
from ..base import IndicatorType, smooth, bands
import pandas as pd


class KEL(ATROverlay):
    """Keltner channels centered on an EMA, SMA or the raw close.
    Each band is mult times the Wilder ATR from the center."""
    slug = "kel"
    name = "Keltner Channels"
    indicator_type = IndicatorType.BANDS

    def __init__(
        self,
        window: int = 20,            # middle MA window
        atr_window: int = 14,        # ATR lookback
        mult: float = 2.0,           # ATR multiplier
        column: str = "close",       # source for mid when using SMA/EMA
        method: str = "ema",         # 'ema' | 'sma' | 'close'
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        min_periods: int | None = None,
        adjust: bool = False,        # EMA adjust
    ):
        self.window = int(window)
        self.atr_window = int(atr_window)
        self.mult = float(mult)
        self.column = column
        self.method = method.lower()
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.adjust = bool(adjust)

        if self.method not in {"ema", "sma", "close"}:
            raise ValueError(self.slug.upper()+": method must be one of {'ema','sma','close'}.")

        # Emit after both mid and ATR windows are satisfied
        default_mp = max(self.window if self.method in {"sma", "ema"} else 1, self.atr_window)
        self.min_periods = default_mp if min_periods is None else int(min_periods)

    @property
    def source(self):
        return self.close_col if self.method == "close" else self.column

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        c, price, atr = self.inputs(df)
        mid = smooth(price, self.window, self.method, self.adjust)
        out = bands(mid, self.mult*atr)
        return out.where(c.notna().cumsum() >= self.min_periods) if self.min_periods > 0 else out
