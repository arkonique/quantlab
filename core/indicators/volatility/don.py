from ..base import Indicator, IndicatorType
import pandas as pd


class DON(Indicator):
    """Donchian midline and trailing high and low with independent lookbacks.
    Set include_current=False to end both windows on the previous bar."""
    category = "volatility"
    slug = "don"
    name = "Donchian Channels"
    indicator_type = IndicatorType.BANDS
    plot_row = 0

    def __init__(
        self,
        window: int = 20,
        upper_window: int | None = None,
        lower_window: int | None = None,
        high_col: str = "high",
        low_col: str = "low",
        include_current: bool = True,     # False -> use previous bar only (shifted by 1)
        min_periods: int | None = None,
    ):
        if window <= 0:
            raise ValueError("window must be > 0")
        if upper_window is not None and upper_window <= 0:
            raise ValueError("upper_window must be > 0 when provided")
        if lower_window is not None and lower_window <= 0:
            raise ValueError("lower_window must be > 0 when provided")

        self.window = int(window)
        self.upper_window = int(upper_window) if upper_window is not None else None
        self.lower_window = int(lower_window) if lower_window is not None else None
        self.high_col = high_col
        self.low_col = low_col
        self.include_current = bool(include_current)

        longest = max(self.upper_window or self.window, self.lower_window or self.window)
        self.min_periods = longest if min_periods is None else int(min_periods)

    def required_columns(self):
        return [self.high_col, self.low_col]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        h = df[self.high_col].astype(float)
        l = df[self.low_col].astype(float)

        mp = self.min_periods
        upper = h.rolling(self.upper_window or self.window, min_periods=mp).max()
        lower = l.rolling(self.lower_window or self.window, min_periods=mp).min()
        out = pd.DataFrame({"mid": (upper + lower) / 2, "upper": upper, "lower": lower})
        if not self.include_current:
            out = out.shift()
        return out.where(h.notna().cumsum() >= mp + int(not self.include_current)) if mp > 0 else out
