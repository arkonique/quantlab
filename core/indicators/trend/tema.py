from .dema import DEMA
import pandas as pd


class TEMA(DEMA):
    """Triple EMA with the same smoothing and warmup conventions as DEMA."""
    slug = "tema"
    name = "Triple Exponential Moving Average"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n = self.window
        mp = n if self.min_periods is None else self.min_periods
        first = self._ema(df[self.column].astype(float), n, mp, self.adjust)
        second = self._ema(first, n, mp, self.adjust)
        third = self._ema(second, n, mp, self.adjust)
        result = 3 * first - 3 * second + third
        result.name = f"TEMA({n})"
        return result
