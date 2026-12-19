from ..base import Indicator, IndicatorType, smooth, true_range, bands
import pandas as pd


class KEL(Indicator):
    """
    Keltner Channels (KEL)

    Classic form:
        mid   = EMA(column, window)          # optionally SMA or raw close
        TR_t  = max(high-low, |high-prev_close|, |low-prev_close|)
        ATR_t = Wilder RMA(TR, atr_window)
        upper = mid + mult * ATR_t
        lower = mid - mult * ATR_t

    Defaults: window=20, atr_window=14, mult=2.0, method='ema'
    """
    category = "volatility"
    slug = "kel"
    name = "Keltner Channels"
    indicator_type = IndicatorType.BANDS
    plot_row = 0  # typically plotted on price chart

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

    def required_columns(self):
        cols = [self.high_col, self.low_col, self.close_col]
        if self.method in {"sma", "ema"} and self.column not in cols:
            cols.append(self.column)
        return cols

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        h, l, c = (df[col].astype(float) for col in (self.high_col,self.low_col,self.close_col))
        atr = smooth(true_range(h,l,c), self.atr_window, "rma")
        price = c if self.method == "close" else df[self.column].astype(float)
        mid = smooth(price, self.window, self.method, self.adjust)
        out = bands(mid, self.mult*atr)
        return out.where(c.notna().cumsum() >= self.min_periods) if self.min_periods > 0 else out
