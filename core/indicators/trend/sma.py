# core/indicators/trend/sma.py
from .._study import PriceTrend
import pandas as pd

class SMA(PriceTrend):
    slug = "sma"
    name = "Simple Moving Average"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column].rolling(window=self.window, min_periods=self.window).mean()
        s.name = f"SMA({self.window})"
        return s
