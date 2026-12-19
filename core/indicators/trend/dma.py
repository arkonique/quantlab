from ..base import Indicator, IndicatorType, smooth
import pandas as pd


class DMA(Indicator):
    """
    Displaced Moving Average (DMA).

    Computes a moving average (SMA/EMA/RMA) and shifts it by `displacement` bars.

    Parameters:
        window (int): Lookback for the base moving average.
        column (str): Price column to use (e.g., 'close').
        method (str): 'sma' | 'ema' | 'rma'  (default: 'sma').
        displacement (int): Bars to shift the MA.
            - Positive -> moves the curve forward in time (future bars) which
              introduces lookahead if used for trading rules.
            - Negative -> moves the curve backward (earlier bars).
        adjust (bool): Passed to EMA only (pandas ewm adjust parameter).
        min_periods (int | None): Minimum observations to produce a value.
                                  Defaults to `window` for SMA/RMA consistency.

    Notes:
        - Uses pandas rolling/ewm. RMA uses Wilder's smoothing (alpha=1/window).
        - Name: DMA-{METHOD}(window, displacement)
    """
    category = "trend"
    slug = "dma"
    name = "Displaced Moving Average"
    indicator_type = IndicatorType.LINE
    plot_row = 0  # typically plotted on price chart

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        method: str = "sma",
        displacement: int = 0,
        adjust: bool = False,
        min_periods: int | None = None,
    ):
        self.window = int(window)
        self.column = column
        self.method = str(method).lower()
        self.displacement = int(displacement)
        self.adjust = bool(adjust)
        self.min_periods = min_periods

        if self.method not in {"sma", "ema", "rma"}:
            raise ValueError("DMA: method must be one of {'sma','ema','rma'}.")

    def required_columns(self):
        return [self.column]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column].astype(float)
        ma = smooth(s, self.window, self.method, self.adjust, self.min_periods or self.window)
        dma = ma.shift(self.displacement)
        dma.name = f"DMA-{self.method.upper()}({self.window}, {self.displacement})"
        return dma
