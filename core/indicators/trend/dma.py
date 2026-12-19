from .._study import PriceTrend
from ..base import smooth
import pandas as pd


class DMA(PriceTrend):
    """Shift an SMA, EMA or Wilder average by displacement bars.
    A positive shift delays the result. Negative shifts look ahead
    and are rejected in the shell. Only EMA uses adjust."""
    slug = "dma"
    name = "Displaced Moving Average"

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        method: str = "sma",
        displacement: int = 0,
        adjust: bool = False,
        min_periods: int | None = None,
    ):
        super().__init__(window, column)
        self.method = str(method).lower()
        self.displacement = int(displacement)
        self.adjust = bool(adjust)
        self.min_periods = min_periods

        if self.method not in {"sma", "ema", "rma"}:
            raise ValueError("DMA: method must be one of {'sma','ema','rma'}.")

    def compute(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column].astype(float)
        ma = smooth(s, self.window, self.method, self.adjust, self.min_periods or self.window)
        dma = ma.shift(self.displacement)
        dma.name = f"DMA-{self.method.upper()}({self.window}, {self.displacement})"
        return dma
