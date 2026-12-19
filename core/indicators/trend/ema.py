from .._study import PriceTrend
from .._engine import moving
import pandas as pd


class EMA(PriceTrend):
    """Use recursive weighting unless pandas adjusted weights are requested."""
    slug = "ema"
    name = "Exponential Moving Average"

    def __init__(self, window: int = 20, column: str = "close", adjust: bool = False):
        super().__init__(window, column)
        self.adjust = adjust

    def compute(self, df: pd.DataFrame) -> pd.Series:
        ema = None if self.adjust else moving(df[self.column],self.window)
        if ema is None:
            ema = df[self.column].ewm(span=self.window, adjust=self.adjust).mean()
        ema.name = f"EMA({self.window})"
        return ema
