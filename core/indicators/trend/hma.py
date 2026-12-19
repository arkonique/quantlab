import numpy as np
import pandas as pd
from .wma import WMA


class HMA(WMA):
    """Hull moving average, using the same trailing weights as WMA."""
    slug = "hma"
    name = "Hull Moving Average"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n, price = self.window, df[self.column]
        diff = 2 * self._wma(price, n // 2) - self._wma(price, n)
        hma = self._wma(diff, int(np.sqrt(n)))
        hma.name = f"HMA({n})"
        return hma
