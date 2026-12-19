from ..base import smooth, bands
from ..trend.lrc import LRC
import pandas as pd


class SDC(LRC):
    """Regression, SMA or EMA channels with configurable standard deviation."""
    category = "volatility"
    slug = "sdc"
    name = "Standard Deviation Channels"

    def __init__(self, window: int = 20, column: str = "close", mult: float = 2.0,
                 method: str = "reg", ddof: int = 0, adjust: bool = False,
                 min_periods: int | None = None):
        super().__init__(window, column, mult, ddof, min_periods)
        if method not in {"reg", "sma", "ema"}:
            raise ValueError("SDC: method must be one of {'reg','sma','ema'}.")
        self.method = method
        self.adjust = bool(adjust)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.method == "reg":
            return super().compute(df)
        s = df[self.column].astype(float)
        w, mp = self.window, self.min_periods
        mid = smooth(s, w, self.method, self.adjust, mp or w)
        return bands(mid, self.mult*s.rolling(w, min_periods=mp).std(ddof=self.ddof))
