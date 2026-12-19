from ..base import Indicator
import pandas as pd


class VWA(Indicator):
    """Cumulative volume-weighted typical price. Split by session first
    for daily resets. The warm-up counts nonmissing closes."""
    category = "volume"
    slug = "vwa"
    name = "Volume Weighted Average Price"
    plot_row = 0

    def __init__(
        self,
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        volume_col: str = "volume",
        min_periods: int | None = 1,
    ):
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.volume_col = volume_col
        self.min_periods = min_periods

    def required_columns(self):
        return [self.high_col, self.low_col, self.close_col, self.volume_col]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        high, low, close, volume = (df[col].astype(float) for col in self.required_columns())
        price = (high + low + close) / 3
        vwap = (price * volume).cumsum() / volume.cumsum()
        if self.min_periods:
            vwap = vwap.where(df[self.close_col].notna().cumsum() >= self.min_periods)
        return vwap.rename("VWA")
