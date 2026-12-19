from ..base import Indicator, IndicatorType, smooth, bands
import pandas as pd


class BOL(Indicator):
    """Bollinger bands around a simple or exponential average. The half-width
    is mult times the rolling price standard deviation (ddof=0 for population,
    ddof=1 for sample). The result contains mid, upper and lower."""
    category = "volatility"
    slug = "bol"
    name = "Bollinger Bands"
    indicator_type = IndicatorType.BANDS
    plot_row = 0

    def __init__(
        self,
        window: int = 20,
        column: str = "close",
        mult: float = 2.0,
        method: str = "sma",
        ddof: int = 0,
        min_periods: int | None = None,
        adjust: bool = False,
    ):
        self.window = int(window)
        self.column = column
        self.mult = float(mult)
        self.method = method.lower()
        self.ddof = int(ddof)
        self.min_periods = self.window if min_periods is None else int(min_periods)
        self.adjust = bool(adjust)

        if self.method not in {"sma", "ema"}:
            raise ValueError("BOL: method must be one of {'sma', 'ema'}.")

    def required_columns(self):
        return [self.column]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        s = df[self.column].astype(float)
        mid = smooth(s, self.window, self.method, self.adjust, self.min_periods)
        std = s.rolling(self.window, min_periods=self.min_periods).std(ddof=self.ddof)
        return bands(mid, self.mult*std)
