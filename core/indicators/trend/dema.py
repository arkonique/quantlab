from .._study import PriceTrend
import pandas as pd


class DEMA(PriceTrend):
    """Patrick Mulloy's double exponential average (1994).
    Each pass requires min_periods observations, defaulting to window.
    On complete data the first result is at index 2 * (min_periods - 1)."""
    slug = "dema"
    name = "Double Exponential Moving Average"

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        adjust: bool = False,
        min_periods: int | None = None,
    ):
        super().__init__(window, column)
        self.adjust = bool(adjust)
        self.min_periods = min_periods

    def _ema(self, s: pd.Series, n: int, mp: int | None, adjust: bool) -> pd.Series:
        return s.ewm(span=n, adjust=adjust, min_periods=mp).mean()

    def _passes(self, df):
        n = self.window
        mp = n if self.min_periods is None else self.min_periods
        first = self._ema(df[self.column].astype(float), n, mp, self.adjust)
        return first, self._ema(first, n, mp, self.adjust), mp

    def compute(self, df: pd.DataFrame) -> pd.Series:
        first, second, _ = self._passes(df)
        result = 2 * first - second
        result.name = f"DEMA({self.window})"
        return result
